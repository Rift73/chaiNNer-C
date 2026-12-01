"""mpv-format GLSL shaders (user shaders: //!HOOK, //!BIND, ...) applied to images by
the libplacebo filter of the integrated FFmpeg, on a Vulkan device.

One FFmpeg runs per ShaderSession: images go to its stdin as raw 16-bit frames and come
back from its stdout the same way, one frame out for each frame in (one frame late), so
a video's frames can be processed one by one. The shader runs on the source form fed
to the filter, which decides the hook stages that exist: RGB only on an RGB source,
LUMA and CHROMA only on a YUV one (MAIN, NATIVE, LINEAR, SIGMOID, PREKERNEL, POSTKERNEL,
SCALED and OUTPUT on every one). The conversion of the image to that form happens in
FFmpeg (libswscale), and libplacebo converts the result back to RGB.

There is no XYZ source form, so XYZ hooks never run. libswscale's RGB to xyz12 (BT.709
matrix, D65 white, gamma 2.2 in and 2.6 out) is not the inverse of libplacebo's decode
(DCI-P3's matrix, DCI white adapted to D65 by CAT16, the 52.37/48 scale): a shader that
changes nothing moved colours by up to 0.28. Converting to XYZ by libplacebo's
definition instead matched its decode to 0.0013 in linear light, but libplacebo also
lifts the black of an XYZ source (about 0.001 linear, 0.004 to 0.017 encoded), which no
input can undo: still above the RGB form's error of about 1/2048.

FFmpeg runs as a child of the worker (owned_job.worker_child), so it ends with the
worker even when the worker is killed; a session ends it on close and on Stop."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from sanic.log import logger

from api import NodeContext

from ..utils.utils import get_h_w_c
from .colour_info import Matrix, Range, size_guesses, swscale_matrix
from .image_utils import normalize, to_uint16
from .mpv_shaders import (
    ALPHA_STAGES,
    COMMON_STAGES,
    RGB_STAGES,
    YUV_STAGES,
    Pass,
    check_passes,
)
from .owned_job import worker_child

if sys.platform == "win32":
    import _winapi
    import msvcrt
elif sys.platform == "linux":
    import fcntl

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# How many of FFmpeg's last stderr lines an error message keeps.
STDERR_TAIL_LINES = 20
# How often a frame's wait checks for Stop.
STOP_POLL_SECONDS = 0.05
# Seconds FFmpeg gets to finish after its input ends, before it is killed.
EXIT_SECONDS = 10
# The file name of the shader in the session's folder, FFmpeg's working directory: a
# relative name needs no escaping in the filter graph, where a Windows path would.
SHADER_FILE = "shader.glsl"
# The pipes' pixel format: 16-bit BGR, the channel order of the program's images, so
# no channel is moved on either side. Every source form is made from it in FFmpeg.
PIPE_FORMAT = "bgr48le"
# The pipes' format when the alpha goes through the shader (ShaderSession's `alpha`).
ALPHA_PIPE_FORMAT = "bgra64le"
# The buffer of the pipes to and from FFmpeg, in bytes.
PIPE_BUFFER = 1 << 20


class SourceForm(Enum):
    """The form of the image the shader's hooks see."""

    RGB = "rgb"
    YUV444 = "yuv444"
    YUV420 = "yuv420"


# The 16-bit format the filter gets for each source form: 16 bits keep 1/65535 steps,
# finer than any shader's output needs.
SOURCE_FORMATS = {
    SourceForm.RGB: PIPE_FORMAT,
    SourceForm.YUV444: "yuv444p16le",
    SourceForm.YUV420: "yuv420p16le",
}
# The same with the alpha as a plane of its own, which libplacebo's ALPHA stage needs
# (a packed BGRA picture has none).
ALPHA_SOURCE_FORMATS = {
    SourceForm.RGB: "gbrap16le",
    SourceForm.YUV444: "yuva444p16le",
    SourceForm.YUV420: "yuva420p16le",
}


@dataclass(frozen=True)
class YuvColour:
    """How RGB becomes YUV for a YUV source form. AUTO matrix: the guess the program
    makes for untagged video of the image's size (BT.709 for HD, else BT.601); AUTO
    range: limited, the range of video, whose values shaders written for video
    expect."""

    matrix: Matrix = Matrix.AUTO
    range: Range = Range.AUTO

    def resolve(self, width: int, height: int) -> tuple[str, str]:
        """FFmpeg's names of the matrix and the range (as -colorspace and
        -color_range take them) for an image of this size."""
        matrix = self.matrix
        if matrix is Matrix.AUTO:
            matrix, _ = size_guesses(width, height)
        if swscale_matrix(matrix.value) is None:
            raise ValueError(
                f"A YUV source cannot use the {matrix.value} matrix: FFmpeg converts"
                " RGB to YUV with BT.709, BT.601, BT.2020, SMPTE 240M or FCC."
            )
        range_ = Range.LIMITED if self.range is Range.AUTO else self.range
        return matrix.value, range_.value


def filter_graph(
    source: SourceForm,
    colour: YuvColour,
    in_size: tuple[int, int],
    out_size: tuple[int, int],
    alpha: bool = False,
) -> str:
    """The -vf of a session: the PIPE_FORMAT frames made the source form, then the
    shader (SHADER_FILE) at the output size, back to PIPE_FORMAT; with `alpha`, the
    ALPHA_PIPE_FORMAT frames made the form with an alpha plane, and back. Dithering is
    off: at 16 bits it adds only noise."""
    steps: list[str] = []
    formats = ALPHA_SOURCE_FORMATS if alpha else SOURCE_FORMATS
    if source is SourceForm.RGB and alpha:
        steps.append(f"format={formats[source]}")
    if source in (SourceForm.YUV444, SourceForm.YUV420):
        matrix, range_ = colour.resolve(*in_size)
        steps += [
            (
                f"scale=out_color_matrix={swscale_matrix(matrix)}:out_range={range_}"
                ":flags=accurate_rnd+full_chroma_int"
            ),
            f"format={formats[source]}",
            # The tags libplacebo reads to convert the result back to RGB.
            f"setparams=colorspace={matrix}:range={range_}",
        ]
    steps.append(
        f"libplacebo=custom_shader_path={SHADER_FILE}:w={out_size[0]}:h={out_size[1]}"
        f":format={ALPHA_PIPE_FORMAT if alpha else PIPE_FORMAT}:dithering=-1"
    )
    return ",".join(steps)


def ffmpeg_command(
    ffmpeg: str,
    device_args: list[str],
    source: SourceForm,
    colour: YuvColour,
    in_size: tuple[int, int],
    out_size: tuple[int, int],
    alpha: bool = False,
) -> list[str]:
    """FFmpeg's command for a session: raw frames from stdin, raw frames to stdout,
    each passed on as soon as the filters give it. Measured with FFmpeg n9.0.2 through
    pipes, a null filter in place of libplacebo: -threads 1 on the raw frames' decoder
    and encoder (which need no threads) stops FFmpeg holding frame N until N+1 is in;
    -probesize and -analyzeduration (the rate and size are given) stop it holding every
    frame until the input ends; -fps_mode passthrough keeps each frame as it is, none
    dropped or repeated; -flush_packets 1 writes each frame to the pipe at once. The
    libplacebo filter itself still keeps one frame (ShaderSession). `device_args`:
    device_arguments' options that pick the graphics card, or none."""
    pipe_format = ALPHA_PIPE_FORMAT if alpha else PIPE_FORMAT
    return [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "error",
        *device_args,
        "-probesize",
        "32",
        "-analyzeduration",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pipe_format,
        "-s",
        f"{in_size[0]}x{in_size[1]}",
        "-framerate",
        "1",
        "-threads",
        "1",
        "-i",
        "pipe:0",
        "-vf",
        filter_graph(source, colour, in_size, out_size, alpha),
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pipe_format,
        "-flush_packets",
        "1",
        "pipe:1",
    ]


# stderr lines that mean the shader did not run on a frame although FFmpeg goes on:
# libplacebo disables a hook that fails (a compile error) and renders without it.
_SHADER_FAILURES = re.compile(r"Failed executing hook|Failed creating render pass")


def stderr_failure(text: str) -> str | None:
    """The lines of FFmpeg's stderr that say the shader did not run, or None."""
    lines = [line for line in text.splitlines() if _SHADER_FAILURES.search(line)]
    return "\n".join(lines) if lines else None


# libplacebo's stack trace lines ("[libplacebo @ 0...]     #3  0x7ff7... (ffmpeg.exe+...)"
# under "  Backtrace:") and its listing of the shader ("[libplacebo @ 0...] [ 12] code"),
# which come with its errors and would push the error out of a message's tail.
_TRACE_LINE = re.compile(
    r"\]\s+(#\d+\s+0x[0-9a-f]+|\[\s*\d+\]|Backtrace:)", re.IGNORECASE
)


def tail(text: str) -> str:
    """The last lines of FFmpeg's stderr, without libplacebo's stack traces and its
    listing of the shader."""
    lines = [line for line in text.strip().splitlines() if not _TRACE_LINE.search(line)]
    return "\n".join(lines[-STDERR_TAIL_LINES:])


# The stages that only some source forms have (mpv_shaders.COMMON_STAGES exist on
# every one); ALPHA and ALPHA_SCALED exist only when the alpha goes in as a plane of its
# own (ShaderSession's `alpha`), and XYZ never.
_FORM_STAGES = {
    SourceForm.RGB: RGB_STAGES,
    SourceForm.YUV444: YUV_STAGES,
    SourceForm.YUV420: YUV_STAGES,
}
_FORM_NAMES = {
    SourceForm.RGB: "RGB",
    SourceForm.YUV444: "YUV 4:4:4",
    SourceForm.YUV420: "YUV 4:2:0",
}


def created_stages(source: SourceForm, alpha: bool) -> frozenset[str]:
    """The stages the filter creates for the source form, with or without the alpha
    plane (measured with FFmpeg n9.0.2: mpv_shaders.COMMON_STAGES)."""
    stages = COMMON_STAGES | _FORM_STAGES[source]
    return stages | ALPHA_STAGES if alpha else stages


def check_source_form(
    passes: list[Pass], source: SourceForm, alpha: bool = False
) -> list[Pass]:
    """The passes that never run on `source` (with the alpha plane or without);
    raises ValueError when none runs or a running one would fail
    (mpv_shaders.check_passes)."""
    return check_passes(passes, created_stages(source, alpha))


def automatic_source_form(passes: list[Pass], alpha: bool = False) -> SourceForm:
    """The source form on which the most passes run, none of them failing: RGB when
    the forms tie (the image's own form: shaders that hook LUMA and RGB as
    alternatives), else a YUV form, 4:2:0 when CHROMA is the only YUV plane hooked (so
    that a chroma upscaler has smaller chroma to work on) and 4:4:4 otherwise. Raises
    ValueError (check_source_form's, for RGB or the YUV form) when no form serves."""
    hooked = set[str]().union(*(one.hooked for one in passes))
    yuv = (
        SourceForm.YUV420
        if hooked & {"LUMA", "CHROMA"} == {"CHROMA"}
        else SourceForm.YUV444
    )
    runs: dict[SourceForm, int] = {}
    errors: dict[SourceForm, str] = {}
    for form in (SourceForm.RGB, yuv):
        try:
            runs[form] = len(passes) - len(check_source_form(passes, form, alpha))
        except ValueError as error:
            errors[form] = str(error)
    if not runs:
        if errors[SourceForm.RGB] == errors[yuv]:
            # A cause that is not the form's: no pass at all, a stage no form has
            raise ValueError(errors[yuv])
        raise ValueError(
            " ".join(f"On {_FORM_NAMES[form]}: {text}" for form, text in errors.items())
        )
    # max keeps the first of equals: RGB
    return max(runs, key=lambda form: runs[form])


class ShaderError(RuntimeError):
    """FFmpeg or its libplacebo filter failed; the message ends with its stderr."""


# A stderr line of the libplacebo filter ("[libplacebo @ ...]", "[Parsed_libplacebo_0
# @ ...]").
_LIBPLACEBO_LINE = re.compile(r"\[(Parsed_)?libplacebo")
# Seconds a probe of the filter (device_arguments) may take before it is ended.
PROBE_SECONDS = 30
# stderr lines of an FFmpeg built without the libplacebo filter.
_NO_FILTER = re.compile(r"No such filter: '?libplacebo|Filter not found")
# The device arguments that worked, by FFmpeg executable (path, size, modification
# time) and device index. Failures are not kept: a driver may be installed meanwhile.
_probed: dict[tuple[str, int, int, int], list[str]] = {}


def run_probe(
    command: list[str], context: NodeContext | None
) -> tuple[int | None, str]:
    """A probe's exit code (None when it did not finish within PROBE_SECONDS, and was
    ended) and stderr. FFmpeg runs as a session's does; Stop ends it and raises
    Aborted, and no FFmpeg is left running in any case. Raises ShaderError when FFmpeg
    cannot start."""
    with tempfile.TemporaryFile() as stderr:
        try:
            process = worker_child(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                creationflags=_NO_WINDOW,
            )
        except OSError as error:
            raise ShaderError(
                f"FFmpeg could not start ({command[0]}): {error}"
            ) from error
        returncode: int | None = None
        deadline = time.monotonic() + PROBE_SECONDS
        try:
            while returncode is None and time.monotonic() < deadline:
                if context is not None:
                    context.check_aborted()
                try:
                    returncode = process.wait(STOP_POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
        stderr.seek(0)
        text = stderr.read().decode("utf-8", "replace")
    if returncode is None:
        text += f"\nThe check did not finish within {PROBE_SECONDS} s."
    return returncode, text


def _probe_command(ffmpeg: str, device_args: list[str]) -> list[str]:
    return [
        ffmpeg,
        *("-hide_banner", "-nostats", "-loglevel", "error", *device_args),
        *("-f", "lavfi", "-i", "color=c=gray:s=32x24:d=1"),
        *("-vf", "libplacebo", "-frames:v", "1", "-f", "null", "-"),
    ]


def device_arguments(
    ffmpeg: str, device: int, context: NodeContext | None = None
) -> list[str]:
    """FFmpeg's options that give its libplacebo filter Vulkan device `device`, found by
    a probe (one colour frame through the filter), once per executable and index: the
    options when the filter runs with them; none on device 0 when it runs only without
    them (an FFmpeg whose filter fails when handed a device: the filter then picks the
    card itself, logged). Raises ShaderError when the filter cannot run on that card,
    and ValueError for a negative index."""
    if device < 0:
        raise ValueError(f"The Vulkan device index must be 0 or more, not {device}.")
    try:
        stat = os.stat(ffmpeg)
    except OSError as error:
        raise ShaderError(f"FFmpeg could not start ({ffmpeg}): {error}") from error
    key = (os.path.abspath(ffmpeg), stat.st_size, stat.st_mtime_ns, device)
    if key in _probed:
        return list(_probed[key])
    chosen = ["-init_hw_device", f"vulkan=vk:{device}", "-filter_hw_device", "vk"]
    code, text = run_probe(_probe_command(ffmpeg, chosen), context)
    if code != 0:
        bare_code, bare_text = run_probe(_probe_command(ffmpeg, []), context)
        if bare_code != 0:
            missing = (
                "this FFmpeg has no libplacebo filter"
                if _NO_FILTER.search(text) or _NO_FILTER.search(bare_text)
                else "no Vulkan graphics card that the filter can use was found"
            )
            raise ShaderError(
                f"FFmpeg's libplacebo filter cannot run ({ffmpeg}): {missing}.\n"
                f"{tail(text) or tail(bare_text)}"
            )
        if device != 0:
            raise ShaderError(
                f"This FFmpeg ({ffmpeg}) cannot give the shader filter graphics card"
                f" {device}: set Shader GPU to 0 and the filter picks the card itself."
            )
        logger.info(
            "GLSL Shader: the libplacebo filter of this FFmpeg (%s) cannot be handed a"
            " graphics card, so it picks one itself; the Shader GPU setting has no"
            " effect with it.",
            ffmpeg,
        )
        chosen = []
    _probed[key] = chosen
    return list(chosen)


def _pipe() -> tuple[io.FileIO, io.FileIO]:
    """A pipe's read and write ends, unbuffered (no data left to flush when FFmpeg
    has ended), with a PIPE_BUFFER buffer. Measured on Windows: FFmpeg writes a frame
    in 32 KiB pieces, and through subprocess.PIPE's pipe (the system's default size)
    each waited for the reader, 105 ms per 3840x2160 16-bit frame; with a 1 MiB
    buffer 11 ms."""
    if sys.platform == "win32":
        read, write = _winapi.CreatePipe(None, PIPE_BUFFER)
        read_fd, write_fd = (
            msvcrt.open_osfhandle(read, 0),
            msvcrt.open_osfhandle(write, 0),
        )
    else:
        read_fd, write_fd = os.pipe()
        if sys.platform == "linux":
            fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, PIPE_BUFFER)
    return io.FileIO(read_fd, "r"), io.FileIO(write_fd, "w")


class ShaderSession:
    """One FFmpeg running `shader` on images of one size (in_size: width, height) and
    channel count, one by one. The libplacebo filter gives a frame's result only once
    the next frame is in or the input has ended (its frame queue waits for the frame
    after; none of its options changes that), so results come one image late: send
    gives the result of the image sent before, finish the last one. The program's
    images go in (float32 BGR or gray, 0-1, with or
    without alpha); a gray image is processed as RGB and comes out gray. Alpha does
    not go through the shader (mpv's shaders treat their 4th component as anything but
    coverage, and libplacebo would blend it into the colour): it is resized to out_size
    and put back. With `alpha` (for shaders that hook or read ALPHA or ALPHA_SCALED),
    the images must have alpha, and it goes in as a plane of its own, through the
    shader's alpha passes and libplacebo's scaling; libplacebo gives the colour back
    multiplied by the alpha (measured), which is undone, so colour where the result's
    alpha is 0 is lost (black).

    The `frame` uniform counts the session's frames, from 1. Errors (no Vulkan device,
    a shader that fails, FFmpeg missing or ending) raise ShaderError with FFmpeg's own
    message; with a `context`, Stop ends FFmpeg and raises Aborted. The run's end, and
    leaving a `with` block, end FFmpeg (kill)."""

    def __init__(
        self,
        ffmpeg: str,
        shader: str | bytes,
        in_size: tuple[int, int],
        out_size: tuple[int, int],
        source: SourceForm = SourceForm.RGB,
        colour: YuvColour | None = None,
        device: int = 0,
        context: NodeContext | None = None,
        alpha: bool = False,
    ):
        for name, (w, h) in (("input", in_size), ("output", out_size)):
            if w < 1 or h < 1:
                raise ValueError(f"The {name} size must be at least 1x1, not {w}x{h}.")
        self.in_size = in_size
        self.out_size = out_size
        # The results read, and the alpha (None without one) of each image sent whose
        # result is still to come.
        self.frames = 0
        self._pending: deque[np.ndarray | None] = deque()
        self._context = context
        self._channels: int | None = None
        self._alpha_through = alpha
        self._ffmpeg = ffmpeg
        command = ffmpeg_command(
            ffmpeg,
            device_arguments(ffmpeg, device, context),
            source,
            colour or YuvColour(),
            in_size,
            out_size,
            alpha,
        )
        self._folder = tempfile.TemporaryDirectory(prefix="chainner-shader-")
        text = shader.encode("utf-8") if isinstance(shader, str) else shader
        (Path(self._folder.name) / SHADER_FILE).write_bytes(text)
        self._stderr = tempfile.TemporaryFile()
        self._stderr_seen = 0
        frames_in, self._stdin = _pipe()
        self._stdout, frames_out = _pipe()
        try:
            self._process = worker_child(
                command,
                cwd=self._folder.name,
                stdin=frames_in,
                stdout=frames_out,
                stderr=self._stderr,
                creationflags=_NO_WINDOW,
            )
        except OSError as error:
            self._stdin.close()
            self._stdout.close()
            self._stderr.close()
            self._folder.cleanup()
            raise ShaderError(f"FFmpeg could not start ({ffmpeg}): {error}") from error
        finally:
            # FFmpeg's ends: the child has its own copies
            frames_in.close()
            frames_out.close()
        if context is not None:
            context.add_cleanup(self.kill)

    def _stderr_text(self, start: int = 0) -> tuple[str, int]:
        """FFmpeg's stderr from `start`, and where it ends."""
        self._stderr.seek(start)
        data = self._stderr.read()
        return data.decode("utf-8", "replace"), start + len(data)

    def _ended(self) -> ShaderError:
        """The error of an FFmpeg that stopped answering: its exit code and stderr; one
        that ended before any result without a line from libplacebo did not get the
        filter set up."""
        try:
            returncode = self._process.wait(EXIT_SECONDS)
        except subprocess.TimeoutExpired:
            self._process.kill()
            returncode = self._process.wait()
        stderr = self._stderr_text()[0]
        message = tail(stderr)
        if self.frames == 0 and not _LIBPLACEBO_LINE.search(stderr):
            text = (
                f"FFmpeg's libplacebo filter could not be set up ({self._ffmpeg}, exit"
                f" code {returncode})"
            )
        else:
            text = f"FFmpeg's libplacebo filter stopped (exit code {returncode})"
        return ShaderError(f"{text}: {message}" if message else f"{text}.")

    def _watch_stop(self, done: threading.Event) -> None:
        # A frame's read waits as long as the shader runs: Stop ends FFmpeg instead.
        context = self._context
        assert context is not None
        while not context.aborted:
            if done.wait(STOP_POLL_SECONDS):
                return
        self._process.kill()

    def _frame_codes(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The image's PIPE_FORMAT codes and its alpha (None without one)."""
        h, w, c = get_h_w_c(image)
        if (w, h) != self.in_size:
            raise ValueError(
                f"The shader session takes {self.in_size[0]}x{self.in_size[1]} images,"
                f" not {w}x{h}."
            )
        if self._channels is None:
            self._channels = c
        elif c != self._channels:
            raise ValueError(
                f"The shader session takes images of {self._channels} channels, not {c}."
            )
        if self._alpha_through:
            if c != 4:
                raise ValueError(
                    "The shader works on alpha (ALPHA or ALPHA_SCALED), which this"
                    f" image of {c} channels does not have."
                )
            return to_uint16(image), None
        if c == 1:
            gray = to_uint16(image.reshape(h, w, 1))
            return np.repeat(gray, 3, axis=2), None
        if c == 3:
            return to_uint16(image), None
        if c == 4:
            return to_uint16(image[:, :, :3]), image[:, :, 3]
        raise ValueError(f"Shaders take gray, BGR or BGRA images, not {c} channels.")

    def _alpha(self, alpha: np.ndarray) -> np.ndarray:
        w, h = self.out_size
        if (w, h) == self.in_size:
            return alpha
        shrink = w < self.in_size[0] and h < self.in_size[1]
        interpolation = cv2.INTER_AREA if shrink else cv2.INTER_CUBIC
        resized = cv2.resize(alpha, (w, h), interpolation=interpolation)
        return np.clip(resized, 0, 1)

    @contextmanager
    def _stoppable(self) -> Iterator[None]:
        """Stop ends FFmpeg while the block waits for it, and the block then raises
        Aborted instead of the error of FFmpeg's end."""
        context = self._context
        if context is None:
            yield
            return
        done = threading.Event()
        threading.Thread(
            target=self._watch_stop, args=(done,), name="shader stop", daemon=True
        ).start()
        try:
            yield
        except ShaderError:
            context.check_aborted()
            raise
        finally:
            done.set()

    def _read_result(self) -> np.ndarray:
        """The next result: float32 BGR of out_size, with its image's alpha (resized)
        when it had one."""
        stdout = self._stdout
        w, h = self.out_size
        result = np.empty((h, w, 4 if self._alpha_through else 3), "<u2")
        buffer = memoryview(result).cast("B")
        read = 0
        while read < len(buffer):
            count = stdout.readinto(buffer[read:])
            if not count:
                raise self._ended()
            read += count
        alpha = self._pending.popleft()
        self.frames += 1
        # The filter writes what it reports about a frame before the frame.
        text, self._stderr_seen = self._stderr_text(self._stderr_seen)
        if text:
            failure = stderr_failure(text)
            if failure is not None:
                raise ShaderError(
                    f"The shader did not run on frame {self.frames - 1}: libplacebo"
                    f" reported\n{failure}\n{tail(text)}"
                )
        out = normalize(result)
        if self._alpha_through:
            coverage = out[:, :, 3:]
            colour = np.divide(
                out[:, :, :3],
                coverage,
                out=np.zeros_like(out[:, :, :3]),
                where=coverage > 0,
            )
            return np.dstack((np.clip(colour, 0, 1), coverage))
        if self._channels == 1:
            # Rec. 601 weights: a result the shader kept neutral comes back exactly
            return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        if alpha is not None:
            return np.dstack((out, self._alpha(alpha)))
        return out

    def send(self, image: np.ndarray) -> np.ndarray | None:
        """Writes the image to FFmpeg; returns the result of the image sent before it
        (None for the first)."""
        codes, alpha = self._frame_codes(image)
        with self._stoppable():
            self._pending.append(alpha)
            self._write(codes)
            if len(self._pending) > 1:
                return self._read_result()
        return None

    def _write(self, codes: np.ndarray) -> None:
        stdin = self._stdin
        try:
            # The pipe takes C-order bytes: an image in another memory layout (a
            # transposed or Fortran-ordered one keeps its layout through to_uint16)
            # is copied into that order here, a C-ordered one is not copied.
            data = memoryview(np.ascontiguousarray(codes)).cast("B")
            while data:
                data = data[stdin.write(data) :]
        except OSError as error:
            raise self._ended() from error

    def finish(self) -> list[np.ndarray]:
        """Ends the input and returns the results still to come (the last image's);
        raises when FFmpeg failed. FFmpeg has ended afterwards."""
        stdin = self._stdin
        results: list[np.ndarray] = []
        with self._stoppable():
            try:
                stdin.close()
            except OSError as error:
                raise self._ended() from error
            while self._pending:
                results.append(self._read_result())
            try:
                returncode = self._process.wait(EXIT_SECONDS)
            except subprocess.TimeoutExpired:
                returncode = None
            if returncode != 0:
                raise self._ended()
        self.kill()
        return results

    def kill(self) -> None:
        """Stops FFmpeg if it still runs and removes the session's files."""
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._stdin.close()
        self._stdout.close()
        self._stderr.close()
        self._folder.cleanup()

    @property
    def returncode(self) -> int | None:
        """FFmpeg's exit code; None while it runs."""
        return self._process.poll()

    def __enter__(self) -> ShaderSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.kill()


def apply_shader(
    ffmpeg: str,
    image: np.ndarray,
    shader: str | bytes,
    out_size: tuple[int, int],
    source: SourceForm = SourceForm.RGB,
    colour: YuvColour | None = None,
    device: int = 0,
    context: NodeContext | None = None,
    alpha: bool = False,
) -> np.ndarray:
    """The shader's result for one image (as ShaderSession gives it)."""
    h, w, _ = get_h_w_c(image)
    with ShaderSession(
        ffmpeg, shader, (w, h), out_size, source, colour, device, context, alpha
    ) as session:
        session.send(image)
        (result,) = session.finish()
        return result


class ShaderSequence:
    """The frames of a sequence, each call giving its own frame's result, from a session
    that answers one frame late (ShaderSession): the call for frame N sends frame N+1,
    read ahead, and so receives N's result; without a next frame it finishes the
    session, which gives N's. A call for another frame than the one the session holds
    (the first, or after a gap) starts a new session with `start` and sends its frame
    first."""

    def __init__(self, start: Callable[[], ShaderSession]):
        self._start = start
        self._session: ShaderSession | None = None
        # The index of the frame the session holds, whose result is still to come.
        self._holds: int | None = None

    def result(
        self, index: int, image: np.ndarray, ahead: np.ndarray | None
    ) -> np.ndarray:
        """Frame `index`'s result; `ahead`: frame index + 1, or None when it is the
        last (or cannot be read ahead)."""
        session = self._session
        if session is None or self._holds != index:
            self.kill()
            session = self._session = self._start()
            session.send(image)
        if ahead is not None:
            out = session.send(ahead)
            assert out is not None
            self._holds = index + 1
            return out
        self._session = self._holds = None
        (out,) = session.finish()
        return out

    def kill(self) -> None:
        """Ends the session, if one runs."""
        session, self._session, self._holds = self._session, None, None
        if session is not None:
            session.kill()
