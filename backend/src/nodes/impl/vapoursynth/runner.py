"""Runs compiled VapourSynth scripts in child processes: clip info and frames in vspipe,
images in one frame process per chain run (frame_worker.py), previews in vsview. The
worker never imports VapourSynth; a plugin crash or a script error costs only the child,
and its traceback names the node whose statement failed. vspipe and the frame process end
with the worker, also a worker that is killed (owned_job.worker_child); vsview's window
stays open after it."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generator, Iterator, Sequence, TypeVar

import numpy as np
import psutil

from api import NodeAttributedError, NodeContext

from ..colour_info import high_definition, pixel_layout
from ..native_framework_images import planes_to_interleaved
from ..owned_job import worker_child
from . import vs_paths
from .colour_props import PROPS, vs_pix_fmt
from .script import BRIDGE_IMPORT, node_for_line
from .vs_paths import (
    _API3_NOTICE,
    _NO_WINDOW,
    STDERR_TAIL_LINES,
    VSPathsError,
    _inherited_env,
    extra_plugin_env,
    vs_python,
)

T = TypeVar("T")

# How often a wait for vspipe checks for Stop.
STOP_POLL_SECONDS = 0.05
# Upper bound for a newly launched viewer to acknowledge its command endpoint.
VIEWER_START_SECONDS = 60
# vsview's log beside its script, and how many of its last lines an error keeps.
VIEWER_LOG = "vsview.log"
VIEWER_LOG_LINES = 10
# The pid, creation time and private command endpoint of this script's viewer.
VIEWER_PID = "vsview.pid"
VIEWER_RELOAD_SECONDS = 120
# The environment variables with which vsview (Qt) finds a window system on Linux.
DISPLAY_VARIABLES = ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")
# The frame properties clip_props reads: the colour ones, the field order and the
# duration.
FRAME_PROPS = (
    *(prop for prop, _ in PROPS.values()),
    "_FieldBased",
    "_DurationNum",
    "_DurationDen",
)

_TRACEBACK_FILE = re.compile(r'^\s*File "(?P<file>.+)", line (?P<line>\d+), in ')
# A plain hint added to a script error that contains the fragment (the wording of the
# plugins and of vs-jetpack).
_FLOAT_ONLY = (
    "This method needs a 32-bit float clip: add Convert Format > Bit depth (depth)"
    " set to 32 before it."
)
_ERROR_HINTS = (
    (
        "cuInit",
        "No usable NVIDIA GPU: pick a CPU backend in the method's Backend setting.",
    ),
    (
        "Progressive video isn't field based.",
        (
            "The video does not say its field order: set Top or Bottom field first in the"
            " method's field order setting."
        ),
    ),
    # descale; vsdenoise's BM3D; the bm3dcpu and vszip BM3D plugins.
    ("Only float32 input is supported", _FLOAT_ONLY),
    ("only supports 32 bit float input", _FLOAT_ONLY),
    ("only constant format 32 bit float input supported", _FLOAT_ONLY),
    # vstools' check (FixInterlacedFades).
    ("must be of FLOAT sample type", _FLOAT_ONLY),
)
_FPS = re.compile(r"^(\d+)/(\d+)")
FRAME_WORKER_PY = Path(__file__).with_name("frame_worker.py")
# The variable that names, for chainner_vs.record_durations in a vspipe, the file of
# that evaluation's frame durations (chainner_vs/durations.py, which the worker does
# not import, has the same name).
DURATIONS_VARIABLE = "CHAINNER_VS_DURATIONS"


@dataclass(frozen=True)
class ClipInfo:
    width: int
    height: int
    num_frames: int
    # 0/1 for a variable frame rate; width and height are 0 when they vary.
    fps_num: int
    fps_den: int
    # VapourSynth's name, e.g. "YUV420P8", "RGBS", "Gray16" or "Variable".
    format_name: str


class VSScriptError(NodeAttributedError, VSPathsError):
    """A failed VapourSynth run. node_id is the node whose statement failed, when the
    traceback names one: the run reports the error on that node."""


def vspipe() -> Path:
    """vs_paths.vspipe, whose failure is reported on the node that ran."""
    try:
        return vs_paths.vspipe()
    except VSPathsError as error:
        raise VSScriptError(str(error)) from error


def vs_env() -> dict[str, str]:
    """vs_paths.vs_env, whose failure is reported on the node that ran."""
    try:
        return vs_paths.vs_env()
    except VSPathsError as error:
        raise VSScriptError(str(error)) from error


def script_error(
    script: Path, stderr: str, returncode: int | None = None, program: str = "vspipe"
) -> VSScriptError:
    """The error of a failed run of `script`: the tail of the stderr of `program`, on
    the node of the traceback's last line in the script that is a node's statement;
    without stderr, its exit code (a plugin that crashes it leaves no message)."""
    lines = [line for line in stderr.splitlines() if not _API3_NOTICE.match(line)]
    target = os.path.normcase(os.path.abspath(script))
    try:
        text = script.read_text(encoding="utf-8")
    except OSError:
        text = ""
    node_id = None
    for line in reversed(lines):
        match = _TRACEBACK_FILE.match(line)
        if match and os.path.normcase(os.path.abspath(match["file"])) == target:
            node_id = node_for_line(text, int(match["line"]))
            if node_id is not None:
                break
    message = "\n".join(lines[-STDERR_TAIL_LINES:]).strip()
    hints = dict.fromkeys(hint for part, hint in _ERROR_HINTS if part in message)
    if message and hints:
        message = "\n".join([message, *hints])
    if not message and returncode and returncode < 0:
        # POSIX: a child that a signal ended has the signal's number, negated, as code.
        signal_name = signal.strsignal(-returncode) or "unknown signal"
        return VSScriptError(
            f"{program} was ended by signal {-returncode} ({signal_name}) and left no"
            " message (a plugin crashed).",
            node_id,
        )
    if not message and returncode:
        # Windows' crash codes read as hex: 0xC0000005 is an access violation.
        code = (
            f"0x{returncode & 0xFFFFFFFF:08X}"
            if not 0 < returncode < 256
            else returncode
        )
        message = f"{program} ended with code {code} and no message (a plugin crashed)."
    return VSScriptError(message or f"{program} failed without a message.", node_id)


def _child_env(durations: Path | None) -> dict[str, str]:
    """vs_env, with the file of the evaluation's frame durations when it records them."""
    env = vs_env()
    if durations is not None:
        env[DURATIONS_VARIABLE] = str(durations)
    return env


def _run_vspipe(
    script: Path,
    args: list[str],
    context: NodeContext | None,
    durations: Path | None = None,
) -> str:
    # Files, not pipes: no output volume can block vspipe while Stop is polled (an
    # evaluation can index a long video for minutes; the host restarts a worker that
    # does not stop within seconds).
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with worker_child(
            [str(vspipe()), *args],
            env=_child_env(durations),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            creationflags=_NO_WINDOW,
        ) as process:
            try:
                while True:
                    try:
                        returncode = process.wait(timeout=STOP_POLL_SECONDS)
                        break
                    except subprocess.TimeoutExpired:
                        if context is not None:
                            context.check_aborted()
            finally:
                if process.poll() is None:
                    process.kill()
        if returncode != 0:
            stderr.seek(0)
            text = stderr.read().decode("utf-8", "replace")
            raise script_error(script, text, returncode)
        stdout.seek(0)
        return stdout.read().decode("utf-8", "replace")


def _video_output(
    script: Path,
    output: int,
    context: NodeContext | None,
    durations: Path | None = None,
) -> tuple[ClipInfo, dict[str, str]]:
    """The clip info of an output and all of vspipe's fields for it."""
    # --info evaluates the script and lists every output, whatever --outputindex says.
    text = _run_vspipe(script, ["--info", str(script), "-"], context, durations)
    for block in text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        if fields.get("Output Index") != str(output):
            continue
        if fields.get("Type") != "Video":
            raise VSScriptError(f"Output {output} of the script is not a video clip.")
        fps = _FPS.match(fields["FPS"])
        info = ClipInfo(
            width=int(fields["Width"]) if fields["Width"].isdigit() else 0,
            height=int(fields["Height"]) if fields["Height"].isdigit() else 0,
            num_frames=int(fields["Frames"]),
            fps_num=int(fps[1]) if fps else 0,
            fps_den=int(fps[2]) if fps else 1,
            format_name=fields["Format Name"],
        )
        return info, fields
    raise VSScriptError(f"The script has no output {output}.")


def clip_info(
    script: Path, output: int, context: NodeContext | None = None
) -> ClipInfo:
    """Size, length, frame rate and format of a script's output, from `vspipe --info`;
    Stop of the run of `context` ends vspipe."""
    return _video_output(script.resolve(), output, context)[0]


def _script_copy(script: Path, lines: str, suffix: str) -> Path:
    """The script with `lines` appended, in a new file next to it, so that it finds
    what the script finds there; the caller deletes it."""
    handle, name = tempfile.mkstemp(
        prefix=f"{script.stem}.", suffix=suffix, dir=script.parent
    )
    copy = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(script.read_text(encoding="utf-8") + lines)
    except BaseException:
        copy.unlink(missing_ok=True)
        raise
    return copy


def clip_props(
    script: Path,
    output: int,
    context: NodeContext | None = None,
    *,
    preview: int | None = None,
    durations: Path | None = None,
) -> tuple[ClipInfo, dict[str, int], np.ndarray | None]:
    """clip_info of a script's output and the frame properties (FRAME_PROPS)
    of its first frame that are set, in one evaluation of the script. A first frame
    that fails gives none: the run of the frames fails on it and reports the error.
    With `preview`, the same evaluation renders that frame (the last one past the end)
    as read_frames gives it, or its Y plane in gray when RGB cannot convert its
    matrix; then a clip whose size or format varies raises. The frames it renders record
    their durations in `durations` (chainner_vs.record_durations)."""
    script = script.resolve()
    handle, name = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    props = Path(name)
    frame = props.with_suffix(".frame")
    lines = (
        "\n# chaiNNer reads the colour properties, field order and duration of the first frame.\n"
        "import json\n"
        "import vapoursynth\n"
        "_props = {}\n"
        f"if {output} in vapoursynth.get_outputs():\n"
        "    try:\n"
        f"        _props = vapoursynth.get_output({output}).clip.get_frame(0).props\n"
        "    except vapoursynth.Error:\n"
        "        # The run of the frames fails on this frame again, and reports it.\n"
        "        pass\n"
        f"with open({str(props)!r}, 'w', encoding='utf-8') as _file:\n"
        f"    json.dump({{k: int(_props[k]) for k in {FRAME_PROPS!r} if k in _props}},"
        " _file)\n"
    )
    if preview is not None:
        lines += _preview_lines(output, max(0, preview), frame)
    copy = _script_copy(script, lines, ".props.vpy")
    try:
        info = _video_output(copy, output, context, durations)[0]
        image = None
        if preview is not None:
            if not frame.exists():
                raise _varying(output)
            planes = np.fromfile(frame, np.float32).reshape(-1, info.height, info.width)
            image = _gray_frame(planes) if len(planes) == 1 else _rgb_frame(planes)
        return info, json.loads(props.read_text(encoding="utf-8")), image
    finally:
        copy.unlink(missing_ok=True)
        props.unlink(missing_ok=True)
        frame.unlink(missing_ok=True)


def _preview_lines(output: int, n: int, path: Path) -> str:
    """Script lines that write frame `n` of the output (the last one past the end) to
    `path` as read_frames reads it: float32 planes in vspipe's order, converted as
    _float_output converts. A clip of varying size or format writes nothing."""
    return (
        "\n# chaiNNer renders the Preview frame.\n"
        f"if {output} in vapoursynth.get_outputs():\n"
        f"    _clip = vapoursynth.get_output({output}).clip\n"
        "    _format = _clip.format\n"
        "    if _format is not None and _clip.width and _clip.height:\n"
        "        _family = _format.color_family\n"
        "        if _family == vapoursynth.GRAY:\n"
        "            _to = {'format': vapoursynth.GRAYS}\n"
        "        elif _family == vapoursynth.RGB:\n"
        "            _to = {'format': vapoursynth.RGBS}\n"
        "        else:\n"
        "            # _yuv_to_rgbs: BT.709 for HD (high_definition), else SMPTE 170M.\n"
        "            _hd = _clip.width >= 1280 or _clip.height > 576\n"
        "            _to = {'format': vapoursynth.RGBS, 'matrix_in': 1 if _hd else 6}\n"
        "        _float = _format.sample_type == vapoursynth.FLOAT\n"
        "        _out = _clip\n"
        "        if _family == vapoursynth.YUV or not (_float and _format.bits_per_sample == 32):\n"
        "            _out = _clip.resize.Bicubic(**_to)\n"
        f"        _n = min({n}, _clip.num_frames - 1)\n"
        "        # vspipe's order of RGB planes: G, B, R.\n"
        "        _order = (0,) if _family == vapoursynth.GRAY else (1, 2, 0)\n"
        "        try:\n"
        "            _frame = _out.get_frame(_n)\n"
        "        except vapoursynth.Error:\n"
        "            if _family != vapoursynth.YUV:\n"
        "                raise\n"
        "            # A matrix RGB cannot convert (Planes mode reads it): the Y plane.\n"
        "            _y = _clip.std.ShufflePlanes(0, vapoursynth.GRAY)\n"
        "            _frame = _y.resize.Point(format=vapoursynth.GRAYS).get_frame(_n)\n"
        "            _order = (0,)\n"
        f"        with open({str(path)!r}, 'wb') as _file:\n"
        "            for _plane in _order:\n"
        "                _file.write(memoryview(_frame[_plane]).tobytes())\n"
    )


def save_frames(
    script: Path,
    source: str,
    paths: Sequence[Path],
    context: NodeContext | None = None,
) -> None:
    """Saves the only frame of each output of the script `source` as an image, in one
    evaluation of it: output i goes to paths[i], as a NumPy file of a float32 BGR or gray
    image. `script` is the path its tracebacks name, which the caller deletes (it is
    written only when vspipe runs it or an error needs its lines)."""
    saves = "".join(
        f"chainner_vs.save_frame(vapoursynth.get_output({index}).clip, {str(path)!r})\n"
        for index, path in enumerate(paths)
    )
    lines = (
        "\n# chaiNNer saves the frames as images.\n"
        "import vapoursynth\n"
        f"{BRIDGE_IMPORT}\n"
        f"{saves}"
    )
    evaluate_script(script, source + lines, context)


def evaluate_in_vspipe(script: Path, source: str, context: NodeContext | None) -> None:
    script.write_text(source, encoding="utf-8")
    _run_vspipe(script, ["--info", str(script), "-"], context)


class _FrameProcess:
    """frame_worker.py in a child process, which evaluates scripts one at a time."""

    def __init__(self) -> None:
        self._stderr = tempfile.TemporaryFile()
        self._process = worker_child(
            [str(vs_python()), "-P", str(FRAME_WORKER_PY)],
            env=vs_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            creationflags=_NO_WINDOW,
        )
        # A read waits as long as the script runs: a thread reads, so that a wait can
        # check for Stop (None: the process has ended).
        self._answers: queue.Queue[bytes | None] = queue.Queue()
        # Where the stderr of the script being evaluated starts: what earlier scripts
        # printed says nothing about how this one ended.
        self._stderr_start = 0
        threading.Thread(target=self._read, name="vs frames", daemon=True).start()

    def _read(self) -> None:
        stdout = self._process.stdout
        assert stdout is not None
        for line in stdout:
            self._answers.put(line)
        self._answers.put(None)

    def alive(self) -> bool:
        return self._process.poll() is None

    def _ended(self, script: Path, source: str) -> VSScriptError:
        returncode = self._process.wait()
        self._stderr.seek(self._stderr_start)
        text = self._stderr.read().decode("utf-8", "replace")
        script.write_text(source, encoding="utf-8")
        return script_error(script, text, returncode, "The VapourSynth process")

    def evaluate(self, script: Path, source: str, context: NodeContext) -> None:
        stdin = self._process.stdin
        assert stdin is not None
        request = {"source": source, "script": str(script)}
        self._stderr_start = os.fstat(self._stderr.fileno()).st_size
        try:
            stdin.write(json.dumps(request).encode() + b"\n")
            stdin.flush()
        except OSError as error:
            raise self._ended(script, source) from error
        while True:
            try:
                answer = self._answers.get(timeout=STOP_POLL_SECONDS)
            except queue.Empty:
                if context.aborted:
                    self.kill()
                    context.check_aborted()
                continue
            if answer is None:
                raise self._ended(script, source)
            error = json.loads(answer)["error"]
            if error is not None:
                script.write_text(source, encoding="utf-8")
                raise script_error(script, error)
            return

    def kill(self) -> None:
        self._process.kill()
        self._process.wait()
        self._stderr.close()


# The frame process of the chain run, one script at a time.
frame_process: _FrameProcess | None = None
_frame_process_lock = threading.Lock()


def end_frame_process() -> None:
    """The chain run's end: the process goes with its plugins, modules and models."""
    global frame_process
    with _frame_process_lock:
        if frame_process is not None:
            frame_process.kill()
            frame_process = None


def evaluate_script(script: Path, source: str, context: NodeContext | None) -> None:
    """Evaluates the script once, in the chain run's frame process, which the first
    script of a run starts, as does the first after a crash or a Stop."""
    global frame_process
    if context is None:
        evaluate_in_vspipe(script, source, context)
        return
    with _frame_process_lock:
        if frame_process is None or not frame_process.alive():
            frame_process = _FrameProcess()
        context.add_cleanup(end_frame_process)
        frame_process.evaluate(script, source, context)


def _yuv_to_rgbs(info: ClipInfo) -> str:
    # The _Matrix frame property, when set, beats matrix_in. Else Load Video's guess
    # for untagged video: BT.709 for HD, else SMPTE 170M.
    matrix = 1 if high_definition(info.width, info.height) else 6
    return f"format=vapoursynth.RGBS, matrix_in={matrix}"


def _float_output(info: ClipInfo, fields: dict[str, str], output: int) -> str | None:
    """Script lines that turn the output into float32 RGB (RGBS) or gray (GRAYS) frames
    without alpha, or None when it already is such a clip."""
    family = fields["Color Family"]
    if family == "Gray":
        to = "format=vapoursynth.GRAYS"
    elif family == "RGB":
        to = "format=vapoursynth.RGBS"
    else:
        to = _yuv_to_rgbs(info)
    float32 = fields["Sample Type"] == "Float" and fields["Bits"] == "32"
    if float32 and family != "YUV":
        if fields["Alpha"] == "No":
            return None
        to = ""
    resize = f".resize.Bicubic({to})" if to else ""
    return (
        "\n# chaiNNer reads float32 RGB or gray frames.\n"
        "import vapoursynth\n"
        f"vapoursynth.get_output({output}).clip{resize}.set_output({output})\n"
    )


def _read_into(stream: io.BufferedReader, buffer: memoryview) -> bool:
    done = 0
    while done < len(buffer):
        count = stream.readinto(buffer[done:])
        if not count:
            return False
        done += count
    return True


def _kill_on_stop(
    process: subprocess.Popen[bytes], context: NodeContext, done: threading.Event
) -> None:
    # A read waits until vspipe has rendered the frame, which can take long (an AI
    # model in the script): Stop ends vspipe instead of waiting for it.
    while not done.wait(STOP_POLL_SECONDS):
        if context.aborted:
            process.kill()
            return


def _vspipe_frames(
    script: Path,
    output: int,
    start: int,
    end: int,
    shape: tuple[int, ...],
    unpack: Callable[[np.ndarray], T],
    views: bool,
    context: NodeContext | None,
    durations: Path | None = None,
) -> Iterator[T]:
    """Frames start..end-1 of an output that vspipe writes as float32 arrays of `shape`,
    each made an item by `unpack`. Items that copy what they take from the array let
    the next frame reuse it; items that are `views` of it get a new array per frame."""
    command = [str(vspipe()), "-o", str(output), "-s", str(start), "-e", str(end - 1)]
    buffer: np.ndarray | None = None
    count = 0
    with tempfile.TemporaryFile() as stderr:
        with worker_child(
            [*command, str(script), "-"],
            env=_child_env(durations),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            creationflags=_NO_WINDOW,
        ) as process:
            stdout = process.stdout
            assert isinstance(stdout, io.BufferedReader)
            done = threading.Event()
            if context is not None:
                threading.Thread(
                    target=_kill_on_stop,
                    args=(process, context, done),
                    name="vspipe stop",
                    daemon=True,
                ).start()
            try:
                while count < end - start:
                    if buffer is None or views:
                        buffer = np.empty(shape, np.float32)
                    if not _read_into(stdout, memoryview(buffer).cast("B")):
                        break
                    count += 1
                    yield unpack(buffer)
                stdout.read()
                returncode = process.wait()
            finally:
                done.set()
                # The consumer stopped early, or reading failed.
                if process.poll() is None:
                    process.kill()
        if context is not None:
            context.check_aborted()
        if returncode != 0 or count < end - start:
            stderr.seek(0)
            text = stderr.read().decode("utf-8", "replace")
            raise script_error(script, text, returncode)


def _gray_frame(planes: np.ndarray) -> np.ndarray:
    return planes.reshape(*planes.shape[1:], 1)


def _rgb_frame(planes: np.ndarray) -> np.ndarray:
    # vspipe writes RGB planes as G, B, R (ffmpeg's gbrp order).
    return planes_to_interleaved((planes[1], planes[0], planes[2]))


def _info_fields(info: ClipInfo) -> dict[str, str]:
    """The --info fields read_frames uses, from a ClipInfo's format name ("RGBS",
    "YUV420P10", "GrayH": family prefix; a final S is float32, H float16). A ClipInfo
    does not say whether the output has an alpha clip, so it counts as having one: a
    float32 RGB or gray output is then set again without it, not read as it is."""
    name = info.format_name
    fields = {"Alpha": "Yes", "Sample Type": "Integer", "Bits": ""}
    family = next((f for f in ("Gray", "RGB", "YUV") if name.startswith(f)), None)
    if family is not None:
        fields["Color Family"] = family
    bits = {"S": "32", "H": "16"}.get(name[-1:])
    if bits is not None:
        fields["Sample Type"], fields["Bits"] = "Float", bits
    return fields


def _check_range(info: ClipInfo, output: int, start: int, end: int) -> None:
    if not 0 <= start <= end <= info.num_frames:
        raise ValueError(
            f"Frames {start} to {end} are outside the {info.num_frames} frames of"
            f" output {output}."
        )


def _varying(output: int) -> VSScriptError:
    return VSScriptError(
        f"Output {output} changes size or format between frames. Add a Resize or"
        " Convert Format node so that every frame has the same size and format."
    )


def read_frames(
    script: Path,
    output: int,
    start: int,
    end: int,
    *,
    info: ClipInfo | None = None,
    context: NodeContext | None = None,
    durations: Path | None = None,
) -> Generator[np.ndarray]:
    """Frames start..end-1 of a script's output, rendered by vspipe, as float32 HWC BGR
    arrays (HxWx1 for gray clips). Other formats are converted in the child: YUV with
    the _Matrix frame property, else BT.709 for HD sizes, else SMPTE 170M. `info`,
    the output's clip_info from this same script, saves an evaluation of the script.
    Stop of the run of `context` ends vspipe, also in the middle of a frame. The frames
    record their durations in `durations` (chainner_vs.record_durations)."""
    script = script.resolve()
    if info is None:
        info, fields = _video_output(script, output, context)
    else:
        fields = _info_fields(info)
    _check_range(info, output, start, end)
    if not info.width or not info.height or "Color Family" not in fields:
        raise _varying(output)
    if start == end:
        return
    gray = fields["Color Family"] == "Gray"
    # Gray frames are views of their own array (no copy); RGB frames are interleaved
    # copies.
    shape = (1 if gray else 3, info.height, info.width)
    unpack = _gray_frame if gray else _rgb_frame
    lines = _float_output(info, fields, output)
    if lines is None:
        yield from _vspipe_frames(
            script, output, start, end, shape, unpack, gray, context, durations
        )
        return
    converted = _script_copy(script, lines, ".frames.vpy")
    try:
        yield from _vspipe_frames(
            converted, output, start, end, shape, unpack, gray, context, durations
        )
    finally:
        converted.unlink(missing_ok=True)


def read_planes(
    script: Path,
    output: int,
    start: int,
    end: int,
    *,
    info: ClipInfo,
    rgb: bool,
    context: NodeContext | None = None,
    durations: Path | None = None,
) -> Generator[tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]]:
    """Frames start..end-1 of a script's YUV output, rendered by vspipe, as their Y, U
    and V planes at their stored sizes: float32 arrays of the stored values (integer
    codes, or float samples, chroma centred on 0, as VapourSynth has them). With
    `rgb`, each comes with the frame as read_frames gives it (None without), from the
    same render. `info` is the output's clip_info from this same script. The frames
    record their durations in `durations` (chainner_vs.record_durations)."""
    script = script.resolve()
    _check_range(info, output, start, end)
    if not info.width or not info.height or info.format_name == "Variable":
        raise _varying(output)
    layout = pixel_layout(vs_pix_fmt(info.format_name))
    if layout.kind != "yuv":
        raise VSScriptError(f"Output {output} is {info.format_name}, not YUV.")
    if start == end:
        return
    width, height = info.width, info.height
    chroma_width = width >> layout.subsampling[0]
    chroma_height = height >> layout.subsampling[1]
    # One float32 frame of every plane stacked, padded to the luma's width: one render
    # of the chain gives both the planes and RGB. std.Expr keeps the integer codes.
    planes = (
        "[_clip.std.ShufflePlanes(planes=i, colorfamily=vapoursynth.GRAY)"
        ".std.Expr('x', format=vapoursynth.GRAYS) for i in range(3)]"
    )
    to_rgb = ""
    if rgb:
        # G, B and R (vspipe's order of RGB planes) of the clip read_frames reads.
        to_rgb = f"_rgb = _clip.resize.Bicubic({_yuv_to_rgbs(info)})\n"
        planes = (
            "[_rgb.std.ShufflePlanes(planes=i, colorfamily=vapoursynth.GRAY)"
            f" for i in (1, 2, 0)] + {planes}"
        )
    lines = (
        "\n# chaiNNer reads the planes' values as float32, stacked.\n"
        "import vapoursynth\n"
        f"_clip = vapoursynth.get_output({output}).clip\n"
        f"{to_rgb}"
        f"_planes = {planes}\n"
        "vapoursynth.core.std.StackVertical("
        "[p.std.AddBorders(right=_clip.width - p.width) for p in _planes]"
        f").set_output({output})\n"
    )
    rows = (3 * height if rgb else 0) + height + 2 * chroma_height

    def unpack(
        stack: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
        top = 3 * height if rgb else 0
        frame = None
        if rgb:
            frame = _rgb_frame(stack[:top].reshape(3, height, width))
        y = stack[top : top + height].copy()
        top += height
        u = stack[top : top + chroma_height, :chroma_width].copy()
        top += chroma_height
        v = stack[top : top + chroma_height, :chroma_width].copy()
        return frame, y, u, v

    stacked = _script_copy(script, lines, ".frames.vpy")
    try:
        yield from _vspipe_frames(
            stacked,
            output,
            start,
            end,
            (rows, width),
            unpack,
            False,
            context,
            durations,
        )
    finally:
        stacked.unlink(missing_ok=True)


# The vsview of each preview key (a Preview Clips node), kept while its window is open.
_viewers: dict[str, subprocess.Popen[bytes]] = {}
_viewers_lock = threading.Lock()
# vsview's own process group (session elsewhere): the window stays open after the run
# and gets none of the worker's console signals.
_NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
_BREAKAWAY = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)


def _open_viewer(script: Path, title: str) -> subprocess.Popen[bytes]:
    if importlib.util.find_spec("vsview_ipc") is None:
        raise VSScriptError(
            "Preview Clips needs the chaiNNer build of vsview. Install or update the"
            " VapourSynth package in the dependency manager."
        )
    on_linux = sys.platform.startswith("linux")
    # A QT_QPA_PLATFORM names the platform (offscreen, say) whatever the display.
    if on_linux and not any(os.environ.get(name) for name in DISPLAY_VARIABLES):
        raise VSScriptError(
            "vsview needs a graphical session: neither DISPLAY nor WAYLAND_DISPLAY is"
            " set."
        )
    # vsview's output goes to a log beside the script.
    token = uuid.uuid4().hex
    command = [
        str(vs_python()),
        "-P",
        "-m",
        "vsview",
        str(script),
        f"--chainner-session={token}",
        f"--chainner-title={title}",
    ]
    if sys.platform == "win32" and os.environ.get("CHAINNER_VSVIEW_BRIDGE") == "1":
        command.append("--chainner-embed")
    log_path = script.parent / VIEWER_LOG
    with open(log_path, "wb") as log:

        def start(flags: int) -> subprocess.Popen[bytes]:
            return subprocess.Popen(
                command,
                cwd=script.parent,
                # Linux keeps the user's Qt and VSView settings folder.
                env={**_inherited_env(), **extra_plugin_env()}
                if on_linux
                else vs_env(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                start_new_session=True,
            )

        flags = _NO_WINDOW | _NEW_GROUP
        detach_from_editor = (
            _BREAKAWAY if os.environ.get("CHAINNER_VSVIEW_BRIDGE") == "1" else 0
        )
        try:
            # The native app owns a kill-on-close job for its backend. VSView is
            # the detached exception and must survive that job closing.
            viewer = start(flags | detach_from_editor)
        except PermissionError:
            if not detach_from_editor:
                raise
            # A job supplied by an external launcher may disallow breakaway.
            log.write(b"Could not detach vsview from the enclosing Windows job.\n")
            log.flush()
            viewer = start(flags)
    try:
        ready = _wait_viewer_ready(viewer, token)
        if ready:
            started = psutil.Process(viewer.pid).create_time()
            record = script.parent / VIEWER_PID
            tmp = record.with_name(f"{VIEWER_PID}.{token}.tmp")
            try:
                tmp.write_text(f"{viewer.pid} {started!r} {token}", encoding="utf-8")
                tmp.replace(record)
            finally:
                tmp.unlink(missing_ok=True)
            return viewer
    except Exception:
        # The launching worker owns this child until it publishes the session.
        if viewer.poll() is None:
            viewer.kill()
        viewer.wait()
        raise
    returncode = viewer.returncode
    log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    hint = (
        " On Linux Qt needs a graphical session and libxcb-cursor0." if on_linux else ""
    )
    raise VSScriptError(
        f"vsview ended right after it started (code {returncode}).{hint} The end of"
        f" its log, {log_path}:\n" + "\n".join(log_lines[-VIEWER_LOG_LINES:]).strip()
    )


def _wait_viewer_ready(viewer: subprocess.Popen[bytes], token: str) -> bool:
    from vsview_ipc import request

    deadline = time.monotonic() + VIEWER_START_SECONDS
    while viewer.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise VSScriptError(
                "Timed out waiting for the new vsview window to acknowledge startup."
            )
        try:
            reply = request(
                token, "ready", "", timeout_ms=max(1, int(remaining * 1000))
            )
        except ConnectionError:
            # The child imports Qt before it can listen. An early crash wakes wait immediately.
            try:
                viewer.wait(min(0.05, remaining))
            except subprocess.TimeoutExpired:
                continue
        except OSError as error:
            if viewer.poll() is None:
                raise VSScriptError(
                    f"vsview did not acknowledge startup: {error}"
                ) from error
        else:
            if reply["status"] != "done":
                raise VSScriptError(
                    f"vsview did not acknowledge startup: {reply['message']}"
                )
            return True
    return False


def _viewer_session(script: Path) -> str | None:
    """Recover a live viewer across worker restarts without trusting a reused PID."""
    try:
        parts = (script.parent / VIEWER_PID).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return None
    if len(parts) not in (2, 3):
        raise VSScriptError(
            "The vsview session record is incomplete. Close the viewer and clear vsview.pid."
        )
    try:
        pid, started = int(parts[0]), float(parts[1])
        if abs(psutil.Process(pid).create_time() - started) >= 1:
            return None
    except psutil.NoSuchProcess:
        return None
    except (ValueError, psutil.Error) as error:
        raise VSScriptError(
            f"Could not identify the recorded vsview: {error}"
        ) from error
    if len(parts) == 2 or re.fullmatch(r"[0-9a-f]{32}", parts[2]) is None:
        raise VSScriptError(
            "Close the previous vsview window and Run again to start a managed viewer."
        )
    return parts[2]


def _reload_preview(session: str, title: str) -> None:
    # This wheel module can run in the backend without importing VapourSynth.
    try:
        from vsview_ipc import request
    except ImportError as error:
        raise VSScriptError(
            "Install the bundled vsview fork in the dependency manager."
        ) from error
    deadline = time.monotonic() + VIEWER_RELOAD_SECONDS
    connect_deadline = time.monotonic() + 5
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            reply = request(session, "reload", title, max(1, int(remaining * 1000)))
        except ConnectionError as error:
            # A freshly launched window can still be opening its command endpoint.
            if time.monotonic() >= connect_deadline:
                raise VSScriptError(
                    f"Cannot reach the existing vsview window: {error}"
                ) from error
        except (OSError, ValueError) as error:
            raise VSScriptError(
                f"vsview did not acknowledge the reload: {error}"
            ) from error
        else:
            if reply["status"] == "done":
                return
            if reply["status"] == "error":
                raise VSScriptError(
                    f"vsview could not reload the script: {reply['message']}"
                )
        time.sleep(min(0.2, remaining))
    raise VSScriptError(
        "vsview stayed busy. Finish the active operation and Run again."
    )


def launch_preview(script: Path, key: str, title: str) -> None:
    """Open one detached viewer per script, or ask its existing window to reload."""
    with _viewers_lock:
        viewer = _viewers.get(key)
        if viewer is not None and viewer.poll() is not None:
            del _viewers[key]
        session = _viewer_session(script)
        if session is None:
            if key in _viewers:
                raise VSScriptError(
                    "The live vsview window lost its session record. Close it and Run again."
                )
            _viewers[key] = _open_viewer(script, title)
            return
    _reload_preview(session, title)
