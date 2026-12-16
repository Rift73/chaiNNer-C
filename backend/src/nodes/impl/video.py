# `x as x` imports: the native mirror reads these names in native/src/video_io.cpp
from __future__ import annotations

import hashlib
import itertools
import math
import os
import re
import subprocess as subprocess
import time
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import cache, lru_cache
from io import BufferedIOBase as BufferedIOBase
from pathlib import Path
from threading import Lock, Timer
from types import ModuleType
from typing import TYPE_CHECKING, Generator, Iterator, Sequence, cast

import ffmpeg as ffmpeg

# Also read as "np" by global(globals_, "np") in native/src/video_io.cpp
import numpy as np
from ffmpeg import dag as ffmpeg_dag
from ffmpeg._utils import _recursive_repr
from sanic.log import logger as logger

from ..utils.utils import file_identity
from .colour_info import (
    MATRIX_LABELS,
    SWSCALE_CHROMA_POSITION,
    ChromaLocation,
    ColourInfo,
    Matrix,
    PixelLayout,
    Primaries,
    Range,
    Transfer,
    VideoMode,
    code_to_float,
    detect_colour_info,
    pixel_layout,
    swscale_matrix,
)
from .ffmpeg import FFMpegEnv
from .frame_times import FrameRate, FrameTimes
from .native_buffers import freeze_normalized
from .native_framework_images import planes_to_interleaved
from .native_graph import graph

if TYPE_CHECKING:
    from av.container import InputContainer
    from av.filter import Graph
    from av.rational import AVRational
    from av.video.frame import VideoFrame
    from av.video.stream import VideoStream


def _node_hash(item: object) -> str:
    """ffmpeg-python's get_hash, with the lone surrogates of a file name that is not text, which have no plain UTF-8."""
    text = _recursive_repr(item).encode("utf-8", "surrogatepass")
    return hashlib.md5(text).hexdigest()


ffmpeg_dag.get_hash = _node_hash


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int

    @staticmethod
    def from_file(path: Path, ffmpeg_env: FFMpegEnv):
        return graph().video_metadata(globals(), path, ffmpeg_env)


class VariableRate(Enum):
    """How Load Video reads a video with a variable frame rate."""

    KEEP = "keep"
    CONSTANT = "constant"


@dataclass(frozen=True)
class ReadSettings:
    """What Load Video reads: `mode`, RGB as float32 (`float_rgb`, else 8-bit as before)
    and the five colour choices (ColourInfo.with_choices's arguments); a variable frame
    rate as stored or made constant at `constant_fps` (0: the rate FFmpeg guesses)."""

    mode: VideoMode
    float_rgb: bool
    choices: tuple[Matrix, Transfer, Primaries, Range, ChromaLocation]
    variable: VariableRate = VariableRate.KEEP
    constant_fps: float = 0.0


def float_rgb_levels(layout: PixelLayout, colour: ColourInfo) -> tuple[float, float]:
    """The gain and offset that make libswscale's float RGB of this source read black as
    0 and white as 1. It writes its 16-bit values over 65535, and those reach white at
    the source's highest code shifted to 16 bits (65280 at 8 bits, 65472 at 10).
    Limited-range YUV goes through its matrix, whose white is the 8-bit 65280 at every
    depth. Its gray path converts no range, so limited-range gray takes all of it here:
    (code - 16 s) / (219 s) at s = 2 ** (bits - 8), which over those 16-bit values is the
    same gain and offset at every depth."""
    if not colour.full_range:
        if layout.kind == "yuv":
            return 65535 / 65280, 0.0
        if layout.kind == "gray":
            return 65535 / (219 * 256), -16 / 219
    bits = min(layout.bit_depth, 16)
    return 65535 / (((1 << bits) - 1) << (16 - bits)), 0.0


@dataclass(frozen=True)
class FrameFormat:
    """One conversion a reader applies to every frame: the scale filter `scale` (its
    arguments; None for no scale filter), then `pix_fmt`, after the display matrix's
    rotation when `upright`. A `size` (width, height) frame arrives as `planes`, (rows,
    bytes per row) each, one after another without padding, as the CLI's rawvideo pipe
    writes them; planes are coded as `colour` says, and float RGB takes `gain` and
    `offset` (float_rgb_levels)."""

    pix_fmt: str
    scale: str | None
    upright: bool
    size: tuple[int, int]
    planes: tuple[tuple[int, int], ...]
    colour: ColourInfo | None = None
    gain: float = 1.0
    offset: float = 0.0

    @property
    def frame_bytes(self) -> int:
        return sum(rows * row_bytes for rows, row_bytes in self.planes)

    @property
    def input_options(self) -> dict[str, None]:
        """The CLI reader's input options: frames stay as stored unless `upright`, by
        -noautorotate (a flag, as ffmpeg-python writes a None value), which FFmpeg 5.1.2
        and 8.1 both take; 8.1's -autorotate takes no value."""
        return {} if self.upright else {"noautorotate": None}

    def unpack(self, data: np.ndarray) -> object:
        """A frame's bytes (uint8) as its values: a BGR uint8 image (bgr24), a BGR float32
        image (gbrpf32le) or the list of planes, float32 Y, U and V."""
        if data.size != self.frame_bytes:
            raise RuntimeError(
                f"FFmpeg's frame ended after {data.size} of {self.frame_bytes} bytes."
            )
        width, height = self.size
        if self.pix_fmt == "bgr24":
            return data.reshape(height, width, 3)
        if self.pix_fmt == "gbrpf32le":
            g, b, r = data.view(np.float32).reshape(3, height, width)
            return freeze_normalized(
                planes_to_interleaved((b, g, r), self.gain, self.offset)
            )
        dtype = self.code_dtype
        codes: list[np.ndarray] = []
        offset = 0
        for rows, row_bytes in self.planes:
            plane = data[offset : offset + rows * row_bytes].view(dtype)
            codes.append(plane.reshape(rows, row_bytes // dtype.itemsize))
            offset += rows * row_bytes
        return self.plane_values(codes)

    @property
    def code_dtype(self) -> np.dtype:
        """The planes' code type: uint8 up to 8 bits, else little-endian uint16."""
        colour = self.colour
        assert colour is not None
        return np.dtype(np.uint8 if colour.bit_depth <= 8 else "<u2")

    def plane_values(self, codes: list[np.ndarray]) -> list[np.ndarray]:
        """The planes' codes (rows x samples each; Y, U, V) as their float32 values."""
        colour = self.colour
        assert colour is not None
        return [
            code_to_float(plane, colour.bit_depth, colour.full_range, chroma=index > 0)
            for index, plane in enumerate(codes)
        ]


class _UseCliReader(Exception):
    """The file needs the FFmpeg CLI reader; the message says why."""


@cache
def _pyav() -> ModuleType | None:
    """PyAV, or None (warned once per process) when it cannot be imported."""
    try:
        import av
    except ImportError as error:
        logger.warning(
            "PyAV unavailable (%s); videos are read through the FFmpeg CLI", error
        )
        return None
    return av


def _reader_pyav() -> ModuleType | None:
    """PyAV for Load Video's readers, or None when the FFmpeg CLI reads every file:
    CHAINNER_C_VIDEO_READER=cli, or PyAV missing."""
    return None if os.environ.get("CHAINNER_C_VIDEO_READER") == "cli" else _pyav()


def _upright_filters(matrix: np.ndarray | None) -> list[tuple[str, str | None]]:
    """The filters the FFmpeg CLI inserts for a frame's display matrix, so frames
    come out upright (fftools/ffmpeg_filter.c configure_input_video_filter, with
    cmdutils.c get_rotation and libavutil av_display_rotation_get)."""
    if matrix is None:
        return []
    m = [int(v) for v in matrix]
    a, b, d, e = (v / 65536 for v in (m[0], m[1], m[3], m[4]))
    scale_x, scale_y = math.hypot(a, d), math.hypot(b, e)
    if scale_x == 0 or scale_y == 0:
        return []
    rotation = -(math.atan2(b / scale_y, a / scale_x) * 180 / math.pi)
    theta = -math.copysign(math.floor(abs(rotation) + 0.5), rotation)  # C round()
    theta -= 360 * math.floor(theta / 360 + 0.9 / 360)
    if abs(theta - 90) < 1.0:
        return [("transpose", "cclock_flip" if m[3] > 0 else "clock")]
    if abs(theta - 180) < 1.0:
        flips = [("hflip", m[0] < 0), ("vflip", m[4] < 0)]
        return [(name, None) for name, flip in flips if flip]
    if abs(theta - 270) < 1.0:
        return [("transpose", "clock_flip" if m[3] < 0 else "cclock")]
    if abs(theta) > 1.0:
        return [("rotate", f"{theta:f}*PI/180")]
    return [("vflip", None)] if m[4] < 0 else []


def _converter(
    av: ModuleType,
    stream: VideoStream,
    filters: list[tuple[str, str | None]],
    frame_format: FrameFormat,
):
    """buffer -> the upright filters -> scale -> the format -> buffersink, as the CLI
    reader converts (video_io.cpp FrameIterator)."""
    graph = av.filter.Graph()
    chain = [graph.add_buffer(template=stream)]
    chain += [graph.add(name, arguments) for name, arguments in filters]
    if frame_format.scale is not None:
        chain.append(graph.add("scale", frame_format.scale))
    chain += [graph.add("format", frame_format.pix_fmt), graph.add("buffersink")]
    for upstream, downstream in itertools.pairwise(chain):
        upstream.link_to(downstream)
    graph.configure()
    return graph


def _free_converter(converter: Graph) -> None:
    """Lets a converter's filter graph go with its last reference, not at a later
    collection. PyAV's Graph and its FilterContexts refer to each other (the graph keeps
    its contexts in dicts, each context keeps .graph), and a successful run never
    collects, so the graph and the frames its filters pool (31.7 MiB for a 720p video)
    stayed until some collection. PyAV has no call that frees a graph or drops its
    contexts; the dicts are among its referents, so they are emptied here, once the
    reader is done with the graph."""
    # Imported here, as _pyav imports av: test_video_io.py runs this module's functions
    # and classes in a namespace of its own, without the module's imports.
    import gc

    for referent in gc.get_referents(converter):
        if isinstance(referent, dict):
            referent.clear()


def _frame_bytes(frame: VideoFrame, frame_format: FrameFormat) -> np.ndarray:
    """A converted frame's planes without their row padding, as the CLI pipes them."""
    data = np.empty(frame_format.frame_bytes, np.uint8)
    offset = 0
    for plane, (rows, row_bytes) in zip(frame.planes, frame_format.planes):
        source = np.lib.stride_tricks.as_strided(
            np.frombuffer(plane, np.uint8), (rows, row_bytes), (plane.line_size, 1)
        )
        data[offset : offset + rows * row_bytes].reshape(rows, row_bytes)[:] = source
        offset += rows * row_bytes
    data.setflags(write=False)
    return data


def _frame_values(frame: VideoFrame, frame_format: FrameFormat) -> object:
    """A converted frame's values, as unpack gives them for the CLI's bytes. A float
    RGB frame's G, B and R planes go straight into the BGR image, frozen and registered
    so Load Video's output check borrows it instead of copying it, and Y, U and V codes
    straight to their values, without the bytes."""
    if frame_format.pix_fmt == "bgr24":
        return frame_format.unpack(_frame_bytes(frame, frame_format))
    if frame_format.pix_fmt != "gbrpf32le":
        dtype = frame_format.code_dtype
        return frame_format.plane_values(
            [
                np.lib.stride_tricks.as_strided(
                    np.frombuffer(plane, dtype),
                    (rows, row_bytes // dtype.itemsize),
                    (plane.line_size, dtype.itemsize),
                )
                for plane, (rows, row_bytes) in zip(frame.planes, frame_format.planes)
            ]
        )
    width, height = frame_format.size
    green, blue, red = (
        np.lib.stride_tricks.as_strided(
            np.frombuffer(plane, np.float32), (height, width), (plane.line_size, 4)
        )
        for plane in frame.planes
    )
    return freeze_normalized(
        planes_to_interleaved(
            (blue, green, red), frame_format.gain, frame_format.offset
        )
    )


def _video_track(container: InputContainer) -> VideoStream:
    """The track Load Video reads: the first video track that is not an attached picture
    (cover art, which an MP4 lists first when its metadata stands before its tracks),
    else the first, as video_io.cpp probe_metadata picks ffprobe's entry."""
    tracks = container.streams.video
    first = tracks[0]
    if len(tracks) > 1:
        for track in tracks:
            disposition = track.disposition
            if not disposition & type(disposition).attached_pic:
                return track
    return first


def _variable_timestamps(
    path: Path,
    rate: Fraction | AVRational,
    time_base: Fraction | AVRational,
    av: ModuleType,
) -> bool:
    """Whether the first video track's frames leave the grid of `rate` by half a frame
    or more: its packets' timestamps (`time_base`), from _scan_frames's scan. The answer
    is kept for the file's version (file_identity) and `rate`: a file read again is not
    checked again until it changes."""
    return _timestamps_vary(file_identity(path), path, rate, time_base, av)


@lru_cache(maxsize=64)
def _timestamps_vary(
    identity: tuple,
    path: Path,
    rate: Fraction | AVRational,
    time_base: Fraction | AVRational,
    av: ModuleType,
) -> bool:
    """_variable_timestamps's check, of the file version `identity`. Packets that cannot
    number the frames do not vary here: _pyav_index gives their reason."""
    index = _scan_frames(identity, path, av)
    if isinstance(index, _Unindexed):
        return False
    step = float(1 / (rate * time_base))
    return any(
        abs(pts - index.pts[0] - number * step) >= step / 2
        for number, pts in enumerate(index.pts)
    )


def _variable_rate(path: Path, container: InputContainer, av: ModuleType) -> bool:
    """Whether the first video track's frame rate is variable: one test for every
    container, a frame that leaves the grid of FFmpeg's guessed rate by half a frame or
    more (_variable_timestamps), so timestamps that only jitter below it (a 90 kHz clock
    around 30 fps) stay constant. A track without a known rate is variable. An MP4 or MOV
    whose average rate, counted from its samples, is the guessed one is constant without
    the test."""
    stream = _video_track(container)
    average, guessed = stream.average_rate, stream.guessed_rate
    # None (no rate known), which PyAV's stubs leave out.
    if not average or not guessed:
        return True
    if average == guessed and "mov" in container.format.name.split(","):
        return False
    return _variable_timestamps(path, guessed, stream.time_base, av)


@dataclass(frozen=True)
class FrameIndex:
    """A video's frames as PyAV's reader numbers them: `pts`, every frame's presentation
    timestamp (the first video track's time base) in display order, so frame n is the
    full read's item n; `keyframes`, the numbers of the frames a decoder can start at;
    `discarded`, the number of the packets left out of both: those an edit list hides,
    and those of the frames shown before the first the decoder gives (_scan_frames).
    `irregular`: two frames share a timestamp, or the timestamps start again (captures
    joined by a file copy), each part then in its own display order; a seek by timestamp
    cannot find such a frame. `last_duration`: the last frame's packet duration, or
    None when its packet has none."""

    pts: tuple[int, ...]
    keyframes: tuple[int, ...]
    discarded: int = 0
    irregular: bool = False
    last_duration: int | None = None


@dataclass(frozen=True)
class _Unindexed:
    """A file the FFmpeg CLI reads, not PyAV: why (`reason`), and the number of frames its
    video packets hold where they count them (`packets`; an estimate, the CLI renumbering
    the frames to a constant rate), else None."""

    reason: str
    packets: int | None = None


def frame_index(path: Path, check: Callable[[], None] | None = None) -> FrameIndex:
    """The first video track's FrameIndex, from its packets demuxed without decoding and
    sorted (B-frames store them out of order). A packet flagged as discarded (the frames
    an MP4's edit list hides) is decoded but never shown, so it is left out, as are the
    frames shown before the first the decoder gives, which it never decodes. The scan
    reads the whole file, so its index is kept for the file's version (file_identity),
    as _variable_timestamps keeps its answer; `check` raises to abort the scan (Stop),
    which is then not kept. Raises _UseCliReader when the packets cannot number the
    frames (_scan_frames)."""
    av = _pyav()
    if av is None:
        raise RuntimeError(f"{path} has no frame index: PyAV is unavailable.")
    index = _scan_frames(file_identity(path), path, av, check)
    if isinstance(index, _Unindexed):
        raise _UseCliReader(index.reason)
    return index


# _scan_frames's scans of the last files, by file version, path and PyAV's module.
_SCANS: OrderedDict[tuple[tuple, Path, ModuleType], FrameIndex | _Unindexed] = (
    OrderedDict()
)
_SCANS_LOCK = Lock()
_SCANS_KEPT = 64
# How many packets the scan reads between two checks for Stop (a few ms).
_PACKETS_PER_CHECK = 256


def _scan_frames(
    identity: tuple,
    path: Path,
    av: ModuleType,
    check: Callable[[], None] | None = None,
) -> FrameIndex | _Unindexed:
    """frame_index's scan, or why the packets cannot number the frames: a shown frame's
    packet without a timestamp (MPEG-PS times only some), with the number of the shown
    frames' packets, or packets of which none is shown; either would leave frames out of
    the index. Kept for the file version `identity`, once complete: `check`, called
    every _PACKETS_PER_CHECK packets, raises to abort it."""
    key = (identity, path, av)
    with _SCANS_LOCK:
        kept = _SCANS.get(key)
        if kept is not None:
            _SCANS.move_to_end(key)
            return kept
    # (part, timestamp, keyframe, duration): a keyframe shown before a frame of the part
    # before it starts a new part (timestamps that start again).
    frames: list[tuple[int, int, bool, int]] = []
    packets = shown = part = 0
    latest: int | None = None
    untimed = False
    with av.open(str(path)) as container:
        stream = _video_track(container)
        for packet in container.demux(stream):
            # The empty packet that ends the demux flushes the decoder: no frame.
            if packet.size == 0:
                continue
            packets += 1
            if check is not None and packets % _PACKETS_PER_CHECK == 0:
                check()
            if packet.is_discard:
                continue
            shown += 1
            if packet.pts is None:
                untimed = True
                continue
            if latest is not None and packet.is_keyframe and packet.pts < latest:
                part += 1
                latest = packet.pts
            latest = packet.pts if latest is None else max(latest, packet.pts)
            frames.append((part, packet.pts, packet.is_keyframe, packet.duration or 0))
    scanned: FrameIndex | _Unindexed
    if untimed:
        scanned = _Unindexed("a frame's packet has no timestamp", shown)
    elif packets and not frames:
        scanned = _Unindexed("its packets time none of its frames")
    else:
        frames.sort()
        # The frames shown before the first the decoder gives from the file's start are
        # never decoded (the full read starts at that one): an open GOP's leading frames
        # where the file starts with one (a segment cut from a stream, which refer to
        # the GOP before the cut), or a stream cut inside a GOP. They are left out, as
        # the discarded ones.
        first = _first_decoded(path, av)
        dropped = (
            0
            if first is None
            else sum(part == 0 and pts < first for part, pts, _, _ in frames)
        )
        frames = frames[dropped:]
        pts = tuple(pts for _, pts, _, _ in frames)
        scanned = FrameIndex(
            pts,
            tuple(n for n, (_, _, keyframe, _) in enumerate(frames) if keyframe),
            packets - shown + dropped,
            part > 0 or any(a == b for a, b in itertools.pairwise(pts)),
            (frames[-1][3] or None) if frames else None,
        )
    with _SCANS_LOCK:
        _SCANS[key] = scanned
        while len(_SCANS) > _SCANS_KEPT:
            _SCANS.popitem(last=False)
    return scanned


def _first_decoded(path: Path, av: ModuleType) -> int | None:
    """The timestamp of the first frame the first video track's decoder gives from the
    file's start, as the full read decodes it (_decode); None when it gives none, or
    one without a timestamp. The frames a decoder drops do not depend on its threads,
    so it keeps PyAV's default ones (frame threads would delay the first frame)."""
    with av.open(str(path)) as container:
        frames = _decode(container, _video_track(container), path, av)
        try:
            frame = next(frames, None)
        finally:
            frames.close()
    return None if frame is None else frame.pts


def _pyav_index(path: Path) -> FrameIndex | _Unindexed:
    """The FrameIndex of a file PyAV reads, or why the FFmpeg CLI reads it: packets that
    cannot number the frames (_scan_frames), or irregular timestamps (FrameIndex), where
    a seek's frame n would not be the full read's. A variable frame rate is read in
    process, each stored frame once."""
    av = _pyav()
    assert av is not None
    index = _scan_frames(file_identity(path), path, av)
    if isinstance(index, FrameIndex) and index.irregular:
        return _Unindexed("its timestamps repeat or start again", len(index.pts))
    return index


@dataclass(frozen=True)
class _Timing:
    """What a file's first video track's timestamps say: its scan (`index`), whether
    its rate is variable (_variable_rate), its `time_base`, and `origin`, the file's
    start (the container's, which an input's -ss counts from) in that time base."""

    index: FrameIndex | _Unindexed
    variable: bool
    time_base: Fraction
    origin: float
    # Where the file says the video track ends (_track_end), in the time base, or None.
    track_end: int | None = None


@lru_cache(maxsize=64)
def _timing(identity: tuple, path: Path, av: ModuleType) -> _Timing:
    """The file version `identity`'s _Timing, which Load Video's count asks at every run
    (a seek of its Preview included). Kept for the version, as _timestamps_vary's
    answer is: opening the file decodes the first frame of an H.264 track to learn its
    parameters (37 ms at 1080p). A failed open is not kept."""
    with av.open(str(path)) as container:
        stream = _video_track(container)
        rational = stream.time_base
        time_base = Fraction(rational.numerator, rational.denominator)
        start = container.start_time
        index = _scan_frames(identity, path, av)
        variable = isinstance(index, FrameIndex) and (
            index.irregular or _variable_rate(path, container, av)
        )
        track_end = _track_end(container, stream, time_base)
    # The container's start is in microseconds (AV_TIME_BASE).
    origin = 0.0 if start is None else start / 1_000_000 / float(time_base)
    return _Timing(index, variable, time_base, origin, track_end)


def _track_end(
    container: InputContainer, stream: VideoStream, time_base: Fraction
) -> int | None:
    """Where the file says the video track ends, in `time_base`: an MP4's or MOV's track
    start and duration, a Matroska or WebM track's own DURATION tag; None where it says
    nothing of the track alone (the container's length counts its other tracks). A tag
    past the container's own end is an old one that a cut left behind: that end stands."""
    names = container.format.name.split(",")
    if "mov" in names and stream.duration:
        return (stream.start_time or 0) + stream.duration
    if "matroska" in names:
        tag = stream.metadata.get("DURATION")
        match = re.fullmatch(r"(\d+):(\d\d):(\d\d)(?:\.(\d+))?", str(tag))
        if match is not None:
            hours, minutes, whole, fraction = match.groups()
            digits = fraction or ""
            seconds = Fraction(int(hours) * 3600 + int(minutes) * 60 + int(whole)) + (
                Fraction(int(digits), 10 ** len(digits)) if digits else 0
            )
            if container.duration is not None:
                # In microseconds (AV_TIME_BASE), as the start.
                length = (container.start_time or 0) + container.duration
                seconds = min(seconds, Fraction(length, 1_000_000))
            return round(seconds / time_base)
    return None


def repaired_times(
    pts: tuple[int, ...],
    time_base: Fraction,
    last_duration: int | None,
    track_end: int | None = None,
) -> FrameTimes:
    """The frames' times from their timestamps `pts` (in display order, each part of a
    joined copy in its own), from 0 and strictly increasing, no frame dropped: each
    frame at its own time within its part, or one tick after the frame before when that
    is later (equal timestamps), so a shift ends as soon as the stored times allow. A
    part that starts again continues after the frame before at the average step. The
    last frame ends at the later of its packet's end and the track's end (`track_end`,
    where the file states it), else after the average step. `starts` is a read-only
    int64 array."""
    stored = np.asarray(pts, np.int64)
    steps = np.diff(stored)
    forward = steps[steps > 0]
    step = max(round(float(forward.mean())), 1) if forward.size else 1
    bounds = [0, *(np.flatnonzero(steps < 0) + 1).tolist(), len(stored)]
    starts = np.empty(len(stored), np.int64)
    shift = -int(stored[0]) if len(stored) else 0
    for begin, stop in itertools.pairwise(bounds):
        if begin:
            shift = int(starts[begin - 1]) + step - int(stored[begin])
        own = stored[begin:stop] + shift
        offsets = np.arange(stop - begin, dtype=np.int64)
        # starts[i] = max(own[i], starts[i - 1] + 1), within the part.
        starts[begin:stop] = np.maximum.accumulate(own - offsets) + offsets
    last = int(starts[-1]) if len(starts) else 0
    ends = [last + last_duration] if last_duration else []
    if track_end is not None:
        ends.append(track_end + shift)
    end = max([*ends, last + 1]) if ends else last + step
    return FrameTimes(_read_only(starts), time_base, end)


def _read_only(starts: np.ndarray) -> Sequence[int]:
    """`starts`, an int64 array, read-only: 8 bytes a frame where a tuple of Python
    integers takes 36; it reads as FrameTimes' sequence of integers (len, index,
    slice, iteration)."""
    starts.setflags(write=False)
    return cast("Sequence[int]", starts)


@lru_cache(maxsize=16)
def _stored_times(identity: tuple, path: Path, av: ModuleType) -> FrameTimes | None:
    """The file version `identity`'s frame times (repaired_times), one object per
    version, kept only for a variable rate (a constant one has its index); None for a
    constant rate and where its packets cannot number its frames."""
    timing = _timing(identity, path, av)
    index = timing.index
    if not timing.variable or not isinstance(index, FrameIndex):
        return None
    return repaired_times(
        index.pts, timing.time_base, index.last_duration, timing.track_end
    )


def constant_frames(times: FrameTimes, rate: Fraction) -> np.ndarray:
    """Make constant: for each frame of a constant `rate`, the number of the stored frame
    it shows, read-only. The video's end at the rate gives the count (at least 1). A
    frame's tick is the first k with start <= (k + 0.3) / rate. With at least as many
    ticks as frames, a frame on the tick of the one before moves to the next tick, but
    one that would move by more than a tick keeps its own (frames crowded closer: the
    last on a tick is shown); with fewer, frames keep their ticks. Each tick shows the
    last frame at or before it."""
    assert times.end is not None
    count = max(1, round(times.seconds(times.end) * rate))
    scale = times.time_base * rate
    numerator, denominator = scale.numerator * 10, scale.denominator * 10
    phase = 3 * scale.denominator
    starts = np.asarray(times.starts, np.int64)
    largest = int(starts[-1]) if len(starts) else 0
    if largest * numerator + phase >= 1 << 62:
        # A fine time base or an odd rate: exact in Python's integers.
        starts = starts.astype(object)
    # ceil((start * numerator - phase) / denominator), at least 0.
    ideal = np.maximum(0, -((phase - starts * numerator) // denominator)).astype(
        np.int64
    )
    numbers = np.arange(len(ideal), dtype=np.int64)
    if count >= len(ideal):
        moved = numbers + np.maximum.accumulate(ideal - numbers)
        ticks = np.where(moved - ideal > 1, ideal, moved)
    else:
        ticks = ideal
    shown = np.zeros(count, np.int64)
    kept = ticks < count
    np.maximum.at(shown, ticks[kept], numbers[kept])
    table = np.maximum.accumulate(shown).astype(
        np.int32 if len(ideal) < 1 << 31 else np.int64
    )
    table.setflags(write=False)
    return table


@lru_cache(maxsize=8)
def _constant_table(
    identity: tuple, path: Path, av: ModuleType, rate: Fraction
) -> np.ndarray:
    """constant_frames of the file version `identity` at `rate`, kept for the pair: a
    seek of the Preview does not build it again."""
    times = _stored_times(identity, path, av)
    assert times is not None
    return constant_frames(times, rate)


def _repeating(
    frames: Iterator[list[object]], numbers: np.ndarray
) -> Iterator[list[object]]:
    """Make constant's frames: the stored frames `frames`, from stored frame numbers[0]
    on, each read once and given for each of `numbers` that names it."""
    try:
        at = int(numbers[0]) - 1 if len(numbers) else 0
        current: list[object] | None = None
        for number in numbers:
            while at < number:
                current = next(frames, None)
                if current is None:
                    return
                at += 1
            assert current is not None
            yield current
    finally:
        _close(frames)


@lru_cache(maxsize=64)
def _guessed_rate(
    identity: tuple, path: Path, av: ModuleType
) -> Fraction | AVRational | None:
    """The first video track's rate as FFmpeg guesses it (PyAV's guessed_rate), for the
    file version `identity`: kept as _timing's answer is. A failed open is not
    kept."""
    with av.open(str(path)) as container:
        return _video_track(container).guessed_rate


def variable_frame_times(path: Path) -> FrameTimes | None:
    """The whole video's frame times when its frame rate is variable (one object per
    file version, as Load Video's FPS carries them), else None: a constant rate, a file
    whose packets cannot number its frames, or PyAV unavailable."""
    av = _reader_pyav()
    if av is None:
        return None
    return _stored_times(file_identity(path), path, av)


class PastTheEnd(ValueError):
    """A frame past the end of a video of `count` frames."""

    def __init__(self, n: int, count: int):
        super().__init__(f"frame {n} is past the end (the video has {count} frames)")
        self.count = count


def _past_the_end(n: int, count: int) -> PastTheEnd:
    return PastTheEnd(n, count)


def _before_the_start(n: int) -> ValueError:
    return ValueError(f"frame {n} is before the start (the first frame is 0)")


def _set_up_decoder(stream: VideoStream, av: ModuleType) -> None:
    """Threads, and a stream's crop as stored: without `unaligned`, libavcodec keeps the
    planes aligned by cropping less at the left, so the frame is wider than the file's
    (the CLI crops exactly, ffmpeg_dec.c: "lavfi does not require aligned frame data")."""
    stream.thread_type = "AUTO"
    stream.codec_context.flags |= av.codec.context.Flags.unaligned


def _decode(
    container: InputContainer,
    stream: VideoStream,
    path: Path,
    av: ModuleType,
    skip_before: int | None = None,
) -> Generator[VideoFrame, None, None]:
    """The track's frames decoded from where the container is (its start or a seek).
    With `skip_before` (a timestamp), the packets of frames shown before it skip their
    frames that no other frame refers to, which are then not given: the frames given
    decode as they would without the skips."""
    try:
        for packet in container.demux(stream):
            if skip_before is not None:
                early = packet.pts is not None and packet.pts < skip_before
                stream.codec_context.skip_frame = "NONREF" if early else "DEFAULT"
            try:
                frames = packet.decode()
            except av.error.InvalidDataError as error:
                # The CLI skips a broken packet too (no -xerror).
                logger.warning("Skipping undecodable data in %s: %s", path, error)
                continue
            yield from frames
    finally:
        if skip_before is not None:
            stream.codec_context.skip_frame = "DEFAULT"


# The keyframes _seek starts from, nearest first, before it decodes from the file's start.
_SEEK_TRIES = 3


def _from_timestamp(
    frames: Iterator[VideoFrame], target: int
) -> Generator[VideoFrame, None, bool]:
    """`frames` from the one with timestamp `target` on, and True; False, with none
    yielded, when they pass the timestamp or end first."""
    for frame in frames:
        if frame.pts is not None and frame.pts >= target:
            if frame.pts != target:
                return False
            yield frame
            yield from frames
            return True
    return False


def _seek(
    container: InputContainer,
    stream: VideoStream,
    path: Path,
    av: ModuleType,
    n: int,
    skip_before: int | None = None,
) -> Generator[VideoFrame, None, None]:
    """The track's frames decoded from frame `n` (frame_index's number) on, as the full
    read decodes them: a seek to the nearest keyframe at or before it, then decoding up
    to its timestamp. When the decoded frames pass the timestamp, the seek starts again
    from the keyframe before (nearest first): a decoder started at an open GOP's
    keyframe skips the GOP's leading frames, which refer to the GOP before, and a
    demuxer that seeks by decoding timestamps (MPEG-TS) lands past the keyframe, so the
    decoder starts at the next one. After _SEEK_TRIES keyframes, or for a frame before
    the index's first keyframe (an edit list hides the one before it), the file is
    decoded from its start in a container of its own, as the full read decodes it.
    `skip_before` is _decode's: the frames before that timestamp no frame refers to are
    not given."""
    index = frame_index(path)
    if n >= len(index.pts):
        raise _past_the_end(n, len(index.pts))
    target = index.pts[n]
    # The _SEEK_TRIES keyframes nearest at or before frame n, nearest first.
    nearest = bisect_right(index.keyframes, n)
    tries = index.keyframes[max(nearest - _SEEK_TRIES, 0) : nearest]
    for start in (index.pts[k] for k in reversed(tries)):
        container.seek(start, stream=stream, backward=True, any_frame=False)
        frames = _decode(container, stream, path, av, skip_before)
        if (yield from _from_timestamp(frames, target)):
            return
        frames.close()
    with av.open(str(path)) as again:
        stream = _video_track(again)
        _set_up_decoder(stream, av)
        frames = _decode(again, stream, path, av, skip_before)
        try:
            if (yield from _from_timestamp(frames, target)):
                return
        finally:
            frames.close()
    raise RuntimeError(f"Frame {n} of {path} (timestamp {target}) was never decoded.")


class _Converters:
    """One decoder's conversions to each of `formats`, configured from its first frame,
    as the CLI configures its filters (the display matrix's upright filters)."""

    def __init__(
        self,
        path: Path,
        stream: VideoStream,
        formats: list[FrameFormat],
        av: ModuleType,
    ):
        self.path = path
        self.stream = stream
        self.formats = formats
        self.av = av
        # The filter graphs (_converter), one per format, once the first frame came.
        self.graphs = None
        self.first = True

    def values(self, frame: VideoFrame) -> list[object]:
        """The frame's values in each format, as the CLI reader unpacks them. Raises
        _UseCliReader on the first frame of a file the CLI would treat differently."""
        if self.graphs is None:
            display = self.av.sidedata.sidedata.Type.DISPLAYMATRIX
            side = frame.side_data.get(display)
            rotation = None if side is None else np.frombuffer(bytes(side), "<i4")
            upright = _upright_filters(rotation)
            self.graphs = [
                _converter(self.av, self.stream, upright if f.upright else [], f)
                for f in self.formats
            ]
        values: list[object] = []
        for frame_format, convert in zip(self.formats, self.graphs):
            convert.push(frame)
            converted = convert.pull()
            size = (converted.width, converted.height)
            if size != frame_format.size:
                message = (
                    f"a {size[0]}x{size[1]} frame where"
                    f" {frame_format.size[0]}x{frame_format.size[1]} was expected"
                )
                if self.first:
                    raise _UseCliReader(message)
                raise RuntimeError(f"Video {self.path} changed size: {message}")
            if any(plane.line_size < 0 for plane in converted.planes):
                # The vflip filter a vertically flipped display matrix asks for hands a
                # frame it passes through unconverted (the file's own pixel format)
                # bottom-up: a negative row stride, whose rows lie outside the plane's
                # buffer.
                message = "its display matrix flips the frames vertically"
                if self.first:
                    raise _UseCliReader(message)
                raise RuntimeError(f"Video {self.path}: {message}")
            values.append(_frame_values(converted, frame_format))
        self.first = False
        return values

    def free(self) -> None:
        """Lets the filter graphs go now (_free_converter)."""
        for convert in self.graphs or ():
            _free_converter(convert)
        self.graphs = None


def _pyav_frames(
    path: Path, formats: list[FrameFormat], av: ModuleType, start: int = 0
) -> Generator[list[object], None, None]:
    """Frames decoded in-process from frame `start` (frame_index's number) on, each
    converted to every one of `formats` and unpacked: the values the CLI reader gives,
    FFmpeg's decoder and the same libswscale conversion without the pipe. Raises
    _UseCliReader before its first frame for a file the CLI would treat differently."""
    with av.open(str(path)) as container:
        stream = _video_track(container)
        index = _pyav_index(path)
        if isinstance(index, _Unindexed):
            raise _UseCliReader(index.reason)
        _set_up_decoder(stream, av)
        frames = (
            _decode(container, stream, path, av)
            if start == 0
            else _seek(container, stream, path, av, start)
        )
        converters = _Converters(path, stream, formats, av)
        try:
            for frame in frames:
                yield converters.values(frame)
        finally:
            frames.close()
            converters.free()


def _resume(
    first: list[object], rest: Generator[list[object], None, None]
) -> Iterator[list[object]]:
    try:
        yield first
        yield from rest
    finally:
        rest.close()


def _close(iterator: Iterator[object]) -> None:
    close = getattr(iterator, "close", None)
    if close is not None:
        close()


def _zip_readers(readers: list[Iterator[object]]) -> Iterator[list[object]]:
    """The CLI readers' frames side by side (one FFmpeg per format)."""
    try:
        for values in zip(*readers):
            yield list(values)
    finally:
        for reader in readers:
            _close(reader)


def _discarding(frames: Iterator[list[object]], start: int) -> Iterator[list[object]]:
    """The CLI readers' frames from frame `start` on. The CLI renumbers the frames to a
    constant rate, which a seek's timestamp would not match, so the frames before it
    are decoded and discarded."""
    try:
        for read in range(start):
            if next(frames, None) is None:
                raise _past_the_end(start, read)
        first = next(frames, None)
        if first is None:
            raise _past_the_end(start, start)
        yield first
        yield from frames
    finally:
        _close(frames)


def _first(frames: Iterator[list[object]], count: int) -> Iterator[list[object]]:
    """The first `count` frames; the reader closes after them, not at its end."""
    try:
        yield from itertools.islice(frames, max(count, 0))
    finally:
        _close(frames)


def _only(frames: Iterator[list[object]]) -> Iterator[np.ndarray]:
    """The frames of a reader with one format."""
    try:
        for (frame,) in frames:
            assert isinstance(frame, np.ndarray)
            yield frame
    finally:
        _close(frames)


def _items(
    frames: Iterator[list[object]], rgb: bool, planes: bool
) -> Iterator[
    tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]
]:
    """Each frame's values (RGB first, then the planes) as (RGB frame, Y, U, V)."""
    try:
        for values in frames:
            frame = values[0] if rgb else None
            assert frame is None or isinstance(frame, np.ndarray)
            plane_values = values[-1] if planes else [None, None, None]
            assert isinstance(plane_values, list)
            y, u, v = plane_values
            yield frame, y, u, v
    finally:
        _close(frames)


class VideoLoader:
    # Both readers' libswscale flags (native/src/video_io.cpp FrameIterator).
    SWS_FLAGS = "lanczos+accurate_rnd+full_chroma_int+full_chroma_inp+bitexact"

    def __init__(
        self, path: Path, ffmpeg_env: FFMpegEnv, settings: ReadSettings | None = None
    ):
        graph().video_loader_init(globals(), self, path, ffmpeg_env)
        self._guess_rate(path)
        self.settings = settings
        self.colour: ColourInfo | None = None
        self.formats: list[FrameFormat] = []
        # _count's answer, once counted.
        self._counted: tuple[int, bool] | None = None
        # A variable frame rate's times as stored (Keep), or for each frame made
        # constant the stored frame it shows (Make constant); None for a constant rate.
        self.times: FrameTimes | None = None
        self.constant: np.ndarray | None = None
        if settings is not None:
            self._read_timing(path, settings)
        if settings is not None:
            # The video stream video_loader_init probed.
            stream: dict[str, object] = vars(self)["video_stream"]
            colour, warnings = detect_colour_info(stream)
            if colour.transfer in (Transfer.PQ, Transfer.HLG) and colour.hdr is None:
                # HEVC and AV1 carry HDR10 metadata in the bitstream, which ffprobe
                # reports on frames only: the first frame's. Without it, the video is
                # read with no HDR10 metadata. The probe is kept for the file's version,
                # as video_loader_init's is (video_io.cpp probe_file).
                try:
                    probe = graph().video_probe(
                        globals(),
                        str(path),
                        ffmpeg_env.ffprobe,
                        select_streams=vars(self)["video_selector"],
                        read_intervals="%+#1",
                        show_frames=None,
                    )
                except ffmpeg.Error as error:
                    message = (
                        str(error)
                        if error.stderr is None
                        else error.stderr.decode("utf-8", "replace").strip()
                    )
                    logger.warning(
                        "%s: its first frame's HDR10 metadata could not be read, so it"
                        " is left out: %s",
                        path,
                        message,
                    )
                    probe = {}
                frames = probe.get("frames") or [{}]
                frame_side_data = frames[0].get("side_data_list") or []
                if frame_side_data:
                    stream_side_data = stream.get("side_data_list")
                    side_data = [
                        *(
                            stream_side_data
                            if isinstance(stream_side_data, list)
                            else []
                        ),
                        *frame_side_data,
                    ]
                    stream = {**stream, "side_data_list": side_data}
                    colour, warnings = detect_colour_info(stream)
            for warning in warnings:
                logger.warning("%s: %s", path, warning)
            self.colour = colour.with_choices(*settings.choices)
            self.formats = self._formats(path, stream, self.colour, settings)

    def _guess_rate(self, path: Path) -> None:
        """metadata at the rate the readers give the frames at, FFmpeg's guess (PyAV's
        guessed_rate, the CLI's constant rate), where the track's average differs from
        ffprobe's r_frame_rate: that is the timestamps' resolution in a recording whose
        timestamps jitter (90000 for a phone's 25 fps video), and twice the rate of a
        short or timeless H.264 track. A count by duration follows the rate."""
        stream: dict[str, object] = vars(self)["video_stream"]
        average = stream.get("avg_frame_rate")
        if average is None or average == stream.get("r_frame_rate"):
            return
        av = _pyav()
        if av is None:
            return
        try:
            guessed = _guessed_rate(file_identity(path), path, av)
        except av.error.FFmpegError as reason:
            logger.warning("Keeping %s's rate from its probe: %s", path, reason)
            return
        metadata: VideoMetadata = vars(self)["metadata"]
        if not guessed or float(guessed) == metadata.fps:
            return
        fps = float(guessed)
        count = metadata.frame_count
        if stream.get("nb_frames") is None:
            count = int(count * fps / metadata.fps)
        vars(self)["metadata"] = VideoMetadata(
            metadata.width, metadata.height, fps, count
        )

    def _file_timing(self, path: Path) -> _Timing | None:
        """The file's _Timing where PyAV can read it, else None (logged)."""
        av = _reader_pyav()
        if av is None:
            return None
        try:
            return _timing(file_identity(path), path, av)
        except av.error.FFmpegError as reason:
            logger.warning("Reading %s's timestamps failed: %s", path, reason)
            return None

    def _read_timing(self, path: Path, settings: ReadSettings) -> None:
        """A variable frame rate's metadata: the stored frames' count and their average
        rate (frames / duration) with their times (Keep), or the count and rate made
        constant (Make constant). A constant rate keeps the probe's."""
        timing = self._file_timing(path)
        av = _reader_pyav()
        if timing is None or not timing.variable or av is None:
            return
        identity = file_identity(path)
        times = _stored_times(identity, path, av)
        assert times is not None
        metadata: VideoMetadata = vars(self)["metadata"]
        assert times.end is not None
        if settings.variable is VariableRate.CONSTANT:
            rate = Fraction(settings.constant_fps or metadata.fps).limit_denominator(
                1_000_000
            )
            self.constant = _constant_table(identity, path, av, rate)
            fps: float = float(rate)
            count = len(self.constant)
        else:
            self.times = times
            count = len(times.starts)
            fps = FrameRate(float(count / times.seconds(times.end)), times)
        vars(self)["metadata"] = VideoMetadata(
            metadata.width, metadata.height, fps, count
        )

    @property
    def cli_options(self) -> dict[str, object]:
        """The FFmpeg CLI reader's output options (video_io.cpp FrameIterator): a file
        whose packets lack timestamps through the fps filter at the FPS output's rate,
        which FFmpeg would otherwise give at its timestamps' resolution (90000 frames a
        second for an MPEG-TS); the filter picks each tick's frame, where -fps_mode cfr
        -r drops the frames after a long still. A variable rate's frames as stored;
        else none (FFmpeg's constant rate, the stored frames of a constant-rate
        file)."""
        path: Path = vars(self)["path"]
        timing = self._file_timing(path)
        if timing is None:
            return {}
        if isinstance(timing.index, _Unindexed):
            metadata: VideoMetadata = vars(self)["metadata"]
            if metadata.fps <= 0:
                return {}
            rate = Fraction(metadata.fps).limit_denominator(1_000_000)
            return {"vf": f"fps={rate}"}
        return {"fps_mode": "passthrough"} if timing.variable else {}

    def _audio_origin(self) -> float:
        """Seconds from the file's start (where the audio input's clock starts) to its
        first video frame's time, 0 where it is unknown."""
        path: Path = vars(self)["path"]
        timing = self._file_timing(path)
        if timing is None or not isinstance(timing.index, FrameIndex):
            return 0.0
        if not timing.index.pts:
            return 0.0
        return max(float((timing.index.pts[0] - timing.origin) * timing.time_base), 0.0)

    def _span(self, first: int, length: int) -> tuple[Fraction, Fraction] | None:
        """Frames `first` to first + length - 1's span in seconds from the first video
        frame: when the first starts and when the last ends; None where the times are
        unknown (the FFmpeg CLI's constant rate then numbers them)."""
        path: Path = vars(self)["path"]
        metadata: VideoMetadata = vars(self)["metadata"]
        if self.constant is not None:
            rate = Fraction(metadata.fps)
            return first / rate, (first + length) / rate
        timing = self._file_timing(path)
        if timing is None or not isinstance(timing.index, FrameIndex):
            return None
        index = timing.index
        # A constant rate keeps no times: this run's are made from its index.
        times = self.times or repaired_times(
            index.pts, timing.time_base, index.last_duration, timing.track_end
        )
        assert times.end is not None
        if first >= len(times.starts):
            return None
        last = first + length
        end = int(times.starts[last]) if last < len(times.starts) else times.end
        return times.seconds(int(times.starts[first])), times.seconds(end)

    def range_rate(self, first: int, length: int) -> float:
        """A Range's FPS output (video_io.cpp load_video): a variable rate kept as stored
        gives the Range's own times, from its first frame, with the whole video's (one
        object per file version, _stored_times) for the seek bar; else the video's
        FPS."""
        metadata: VideoMetadata = vars(self)["metadata"]
        times = self.times
        if times is None or length <= 0 or first >= len(times.starts):
            return metadata.fps
        assert times.end is not None
        last = min(first + length, len(times.starts))
        base = int(times.starts[first])
        end = int(times.starts[last]) if last < len(times.starts) else times.end
        starts = _read_only(np.asarray(times.starts[first:last], np.int64) - base)
        own = FrameTimes(starts, times.time_base, end - base, whole=times)
        return FrameRate(float(len(starts) / own.seconds(end - base)), own)

    def range_audio_stream(self, first: int, length: int):
        """A Range's audio (video_io.cpp load_video): from its first frame's time to the
        end of its last, by the frames' times where they are known, else at the FPS's
        constant rate. A Range from frame 0 keeps the audio before the first frame (its
        `video_start`), so a copy needs no cut at its start."""
        metadata: VideoMetadata = vars(self)["metadata"]
        span = self._span(first, length)
        if span is None:
            if metadata.fps <= 0:
                return self.get_audio_stream()
            return self.get_audio_stream(length / metadata.fps, first / metadata.fps)
        origin = self._audio_origin()
        start, end = span
        if first == 0:
            return self.get_audio_stream(origin + float(end))
        return self.get_audio_stream(float(end - start), origin + float(start))

    def _formats(
        self,
        path: Path,
        stream: dict[str, object],
        colour: ColourInfo,
        settings: ReadSettings,
    ) -> list[FrameFormat]:
        """The RGB format (RGB and Both) and the planes format (Planes and Both)."""
        metadata: VideoMetadata = vars(self)["metadata"]
        layout = pixel_layout(str(stream.get("pix_fmt") or ""))
        formats: list[FrameFormat] = []
        if settings.mode is not VideoMode.PLANES:
            chosen = any(choice.value != "auto" for choice in settings.choices)
            if settings.float_rgb or chosen:
                formats.append(self.rgb_format(metadata, layout, colour, settings))
            else:
                formats.append(self.legacy_format())
        if settings.mode is not VideoMode.RGB:
            if layout.kind == "gray":
                raise ValueError(
                    f"{path.name} is gray video, so it has no U and V planes; read it in"
                    " RGB mode."
                )
            if layout.kind == "rgb" or colour.matrix is Matrix.RGB:
                raise ValueError(
                    f"{path.name} is RGB-coded, so it has no Y, U and V planes; read it"
                    " in RGB mode."
                )
            if layout.planar is None:
                raise ValueError(
                    f"Planes mode cannot read {path.name}'s pixel format"
                    f" {stream.get('pix_fmt')}; read it in RGB mode."
                )
            side_data = stream.get("side_data_list")
            if isinstance(side_data, list) and any(
                entry.get("side_data_type") == "Display Matrix"
                and entry.get("rotation") not in (None, 0)
                for entry in side_data
            ):
                logger.warning(
                    "%s: its planes are read as stored, without the rotation the file"
                    " asks for.",
                    path,
                )
            (width, height), (chroma_width, chroma_height) = (
                colour.luma_size,
                colour.chroma_size,
            )
            sample = 1 if colour.bit_depth <= 8 else 2
            planes = (
                (height, width * sample),
                *((chroma_height, chroma_width * sample),) * 2,
            )
            formats.append(
                FrameFormat(
                    layout.planar, None, False, colour.luma_size, planes, colour
                )
            )
        return formats

    @staticmethod
    def rgb_format(
        metadata: VideoMetadata,
        layout: PixelLayout,
        colour: ColourInfo,
        settings: ReadSettings,
    ) -> FrameFormat:
        """Float32 RGB (gbrpf32le) or 8-bit RGB (bgr24), upright, converted by the colour
        information's matrix and range; float also by its chroma siting (libswscale
        otherwise assumes centre siting, as 8-bit RGB did before RGB Precision)."""
        width, height = metadata.width, metadata.height
        arguments = []
        if layout.kind != "rgb":
            # libswscale would convert BT.2020 constant luminance as non-constant.
            matrix = swscale_matrix(colour.matrix.value)
            convertible = matrix is not None and colour.matrix is not Matrix.BT2020_CL
            # Gray has no chroma for a matrix to convert, whatever its tag says (a PNG
            # stream's says RGB).
            if not convertible and layout.kind != "gray":
                raise ValueError(
                    f"RGB mode cannot convert the {MATRIX_LABELS[colour.matrix]} matrix;"
                    " read the video in Planes mode and convert it with Planes to RGB."
                )
            if convertible:
                arguments.append(f"in_color_matrix={matrix}")
            # Gray stays full range here, whatever its colour says: float_rgb_levels
            # takes its range.
            source_range = "pc" if layout.kind == "gray" else colour.range.value
            arguments.append(f"in_range={source_range}")
            if settings.float_rgb:
                position = SWSCALE_CHROMA_POSITION[colour.chroma_location]
                arguments += [
                    f"in_h_chr_pos={position[0]}",
                    f"in_v_chr_pos={position[1]}",
                ]
        scale = ":".join([*arguments, f"flags={VideoLoader.SWS_FLAGS}"])
        if settings.float_rgb:
            planes = ((height, width * 4),) * 3
            gain, offset = float_rgb_levels(layout, colour)
            return FrameFormat(
                "gbrpf32le",
                scale,
                True,
                (width, height),
                planes,
                gain=gain,
                offset=offset,
            )
        planes = ((height, width * 3),)
        return FrameFormat("bgr24", scale, True, (width, height), planes)

    def legacy_format(self) -> FrameFormat:
        """bgr24 as Load Video read it before its Mode: FFmpeg's conversion by the file's
        tags, and untagged HD video as BT.709. The CLI reader's format None."""
        # metadata and input_matrix (the matrix for untagged HD video) are set by
        # video_loader_init (native/src/video_io.cpp).
        metadata: VideoMetadata = vars(self)["metadata"]
        matrix: str | None = vars(self)["input_matrix"]
        flags = self.SWS_FLAGS
        scale = (
            f"flags={flags}"
            if matrix is None
            else f"in_color_matrix={matrix}:flags={flags}"
        )
        width, height = metadata.width, metadata.height
        planes = ((height, width * 3),)
        return FrameFormat("bgr24", scale, True, (width, height), planes)

    def preview_format(self) -> FrameFormat:
        """The Preview's format in every Mode: float32 RGB by the loader's colour
        information, as Mode RGB with float RGB Precision reads it."""
        settings = self.settings
        assert settings is not None and self.colour is not None
        metadata: VideoMetadata = vars(self)["metadata"]
        stream: dict[str, object] = vars(self)["video_stream"]
        layout = pixel_layout(str(stream.get("pix_fmt") or ""))
        rgb = ReadSettings(VideoMode.RGB, True, settings.choices)
        return self.rgb_format(metadata, layout, self.colour, rgb)

    def get_audio_stream(self, duration: float | None = None, start: float = 0.0):
        """The file's audio streams, for Save Video's mux; with a `duration` (seconds),
        only that much of them, and from `start` (seconds, the input's -ss) when it is
        past 0. The mux reads the file the stream's input names (its "filename"). The
        stream's `video_start` is when the first video frame read is shown, in seconds
        on the audio input's own clock (from its -ss, else the file's start): the audio
        before it is not the video's (an MP4's audio that starts before its video). Its
        `variable_rate` says the frames are read at a variable rate as stored (Keep)."""
        if start <= 0:
            audio = graph().video_audio_stream(globals(), self, duration)
            audio.video_start = self._audio_origin()
        else:
            path: Path = vars(self)["path"]
            cut = {"ss": start} if duration is None else {"ss": start, "t": duration}
            audio = ffmpeg.input(path, **cut).audio
            audio.video_start = 0.0
        # The frames keep a variable rate: at a fixed FPS the audio would drift.
        audio.variable_rate = self.times is not None
        return audio

    def frame_count(self) -> int:
        """The number of frames the readers give: exact where PyAV reads the file
        (exact_frame_count), else an estimate, which the FFmpeg CLI's renumbered frames
        can pass or fall short of: the number of the video packets of a file whose
        packets lack timestamps (_scan_frames), the track's duration at its rate for a
        variable frame rate, else the probe's (metadata.frame_count)."""
        return self._count()[0]

    def header_frame_count(self) -> int | None:
        """The video track's frame count as the file's header gives it, an estimate,
        for Load Video's warning when its frames end early (load_video.py shortfall):
        the track's frame count (MP4's), which also counts the frames an edit list
        hides (a stream-copy cut keeps those of its first GOP): less them, as PyAV's
        index counts their packets, and None where the FFmpeg CLI reads the file, as it
        cannot tell them apart; else metadata's count by the track's duration, a
        Matroska or WebM track's own DURATION tag before the container's duration,
        which a longer audio track lengthens."""
        stream: dict[str, object] = vars(self)["video_stream"]
        metadata: VideoMetadata = vars(self)["metadata"]
        if stream.get("nb_frames") is not None:
            if self.exact_frame_count() is None:
                return None
            return metadata.frame_count - frame_index(vars(self)["path"]).discarded
        return self._duration_count()

    def _duration_count(self) -> int:
        """The frames the track's duration holds at metadata's rate, an estimate: its
        duration, or a Matroska or WebM track's own DURATION tag before the container's
        duration, which a longer audio track lengthens."""
        stream: dict[str, object] = vars(self)["video_stream"]
        metadata: VideoMetadata = vars(self)["metadata"]
        duration = stream.get("duration")
        if duration is not None:
            return int(float(str(duration)) * metadata.fps)
        tags = stream.get("tags")
        tag = tags.get("DURATION") if isinstance(tags, dict) else None
        match = re.fullmatch(r"(\d+):(\d\d):(\d\d(?:\.\d+)?)", str(tag))
        if match is not None:
            hours, minutes, seconds = match.groups()
            total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            return int(total * metadata.fps)
        return metadata.frame_count

    def exact_frame_count(self) -> int | None:
        """The number of frames where PyAV reads the file (its frame_index's), else None:
        the FFmpeg CLI reads it (CLI forced, PyAV missing, _pyav_index's files, which the
        readers log, or a file PyAV cannot open, which is logged)."""
        count, exact = self._count()
        return count if exact else None

    def _count(self) -> tuple[int, bool]:
        """frame_count's number, and whether it is exact. Counted once per loader: a
        count opens the file, and Load Video asks for both."""
        if self._counted is None:
            self._counted = self._count_frames()
        return self._counted

    def _count_frames(self) -> tuple[int, bool]:
        path: Path = vars(self)["path"]
        metadata: VideoMetadata = vars(self)["metadata"]
        if self.constant is not None:
            return len(self.constant), True
        if _reader_pyav() is not None:
            # A failed open is logged, and the reader goes to the CLI too (_pyav_reader).
            timing = self._file_timing(path)
            if timing is not None:
                index = timing.index
                if isinstance(index, FrameIndex):
                    return len(index.pts), True
                if index.packets is not None:
                    return index.packets, False
                # The CLI's constant rate: an MP4's sample count knows nothing of it.
                return self._duration_count(), False
        return metadata.frame_count, False

    def _pyav_reader(
        self, path: Path, formats: list[FrameFormat], start: int = 0
    ) -> Iterator[list[object]] | None:
        """PyAV's in-process decoder from frame `start` on, or None when the FFmpeg CLI
        reads the file: CHAINNER_C_VIDEO_READER=cli, PyAV missing, or a file PyAV would
        read differently."""
        av = _reader_pyav()
        if av is None:
            return None
        frames = _pyav_frames(path, formats, av, start)
        try:
            first = next(frames)
        except StopIteration:
            return iter(())
        except (_UseCliReader, av.error.FFmpegError) as reason:
            logger.warning("Reading %s through the FFmpeg CLI: %s", path, reason)
            return None
        return _resume(first, frames)

    def stream_frames(self) -> Iterator[np.ndarray]:
        """The frames as bgr24, as Load Video read them before its Mode: PyAV's
        in-process decoder when available, else (or for a file it would read
        differently) the FFmpeg CLI through a pipe. CHAINNER_C_VIDEO_READER=cli
        forces the CLI."""
        # path is set by video_loader_init (native/src/video_io.cpp).
        path: Path = vars(self)["path"]
        frames = self._pyav_reader(path, [self.legacy_format()])
        if frames is None:
            return graph().video_stream_frames(globals(), self)
        return _only(frames)

    def stream_items(
        self, start: int = 0, stop: int | None = None
    ) -> Iterator[
        tuple[
            np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None
        ]
    ]:
        """Load Video's items by its settings: (RGB frame, Y, U, V), None for what its
        Mode leaves out, from the readers stream_frames uses: frames `start` to `stop`
        - 1 (to the end without a `stop`, and as a slice, fewer when the video ends
        first). Frame n is the full read's item n, bit for bit: PyAV seeks to it, the
        CLI decodes and discards the frames before it. The CLI runs one FFmpeg per
        format (two in Both mode)."""
        settings = self.settings
        assert settings is not None
        if start < 0:
            raise _before_the_start(start)
        constant = self.constant
        if constant is None:
            frames = self._stored(start, stop)
        else:
            # Make constant: the stored frames the frames start to stop - 1 show.
            numbers = constant[start:stop]
            if len(numbers) == 0:
                raise _past_the_end(start, len(constant))
            frames = _repeating(self._stored(numbers[0], None), numbers)
        rgb = settings.mode is not VideoMode.PLANES
        planes = settings.mode is not VideoMode.RGB
        return _items(frames, rgb, planes)

    def _stored(self, start: int, stop: int | None) -> Iterator[list[object]]:
        """The stored frames `start` to `stop` - 1 in each of the loader's formats."""
        path: Path = vars(self)["path"]
        legacy = self.legacy_format()
        if self.formats == [legacy] and start == 0:
            frames = _zip_readers([self.stream_frames()])
        else:
            frames = self._pyav_reader(path, self.formats, start)
        if frames is None:
            frames = _zip_readers(
                [
                    graph().video_stream_frames(
                        globals(), self, None if f == legacy else f
                    )
                    for f in self.formats
                ]
            )
            if start > 0:
                frames = _discarding(frames, start)
        if stop is not None:
            frames = _first(frames, stop - start)
        return frames


class PreviewReader:
    """A node's open reader for its Preview (preview_frame): float32 BGR frames in the
    loader's preview_format, frame n being the full read's frame n. PyAV keeps the
    container, the converter and the decoder's place: a later frame of the GOP the
    decoder is in decodes forward; an earlier one, or one of a later GOP, seeks to its
    keyframe (as stream_items(n, n + 1) does) and decodes forward: whichever passes
    fewer frames. The frames a seek's decode passes, and each frame shown, stay kept,
    the nearest to the frame shown first, up to PREVIEW_KEPT_BYTES: a kept frame (the same frame again, a step back, a
    drag back within them) is shown without a seek or a decode, the decoder's own
    frame, so it is the full read's bit for bit. A file the FFmpeg CLI
    reads keeps its pipe: a later frame reads forward, an earlier one reads again from
    the start. `key` is the file version and the format the reader is for."""

    def __init__(self, loader: VideoLoader, key: tuple):
        self.loader = loader
        self.key = key
        self.path: Path = vars(loader)["path"]
        self.format = loader.preview_format()
        self.last_used = time.monotonic()
        self._av = _reader_pyav()
        # PyAV's open file, the conversion of its video track and the decoded frames
        # from the decoder's place on; or the CLI's frames. _next is the next's number.
        self._container = None
        self._converters: _Converters | None = None
        self._decoded: Generator[VideoFrame, None, None] | None = None
        self._piped: Iterator[np.ndarray] | None = None
        self._next = 0
        # PyAV's decoded frames by number, and the bytes of their buffers.
        self._kept: dict[int, VideoFrame] = {}
        self._kept_bytes = 0

    def frame(self, n: int) -> np.ndarray:
        """Frame `n` (n >= 0). PyAV falls back to the CLI before its first frame, as
        stream_items does. A variable rate made constant shows the stored frame n shows."""
        constant = self.loader.constant
        if constant is not None:
            if n >= len(constant):
                raise _past_the_end(n, len(constant))
            n = int(constant[n])
        if self._av is not None:
            try:
                return self._decoded_frame(self._av, n)
            except (_UseCliReader, self._av.error.FFmpegError) as reason:
                if self._converters is not None and not self._converters.first:
                    raise
                logger.warning(
                    "Previewing %s through the FFmpeg CLI: %s", self.path, reason
                )
                self.close()
                self._av = None
        return self._piped_frame(n)

    def _decoded_frame(self, av: ModuleType, n: int) -> np.ndarray:
        if self._container is None:
            self._container = av.open(str(self.path))
            index = _pyav_index(self.path)
            if isinstance(index, _Unindexed):
                raise _UseCliReader(index.reason)
            stream = _video_track(self._container)
            _set_up_decoder(stream, av)
            self._converters = _Converters(self.path, stream, [self.format], av)
        converters = self._converters
        assert converters is not None
        index = frame_index(self.path)
        if n >= len(index.pts):
            raise _past_the_end(n, len(index.pts))
        # Decoding forward passes the frames from the decoder's place to n, a seek those
        # from n's keyframe (the nearest at or before it; without one, the file's start)
        # to n: forward only when that passes fewer, the place being past the keyframe.
        frame = self._kept.get(n)
        if frame is None:
            frame = self._decode_to(av, index, n)
        self._keep(n, None)
        (image,) = converters.values(frame)
        assert isinstance(image, np.ndarray)
        return image

    def _decode_to(self, av: ModuleType, index: FrameIndex, n: int) -> VideoFrame:
        """Frame n decoded, from the decoder's place or a seek to n's keyframe: kept
        (_keep), and after a seek also the frames passed. A forward step keeps only its
        frame: a kept frame holds its buffer, so the decoder allocates a new one for the
        next, which costs more than a forward step's decode saves later."""
        container = self._container
        assert container is not None and self._converters is not None
        nearest = bisect_right(index.keyframes, n)
        keyframe = index.keyframes[nearest - 1] if nearest else -1
        decoded = self._decoded
        # The frames a seek's decode keeps start where those up to n fill the bound, by
        # the kept frames' size: the frames before them no frame refers to are skipped.
        kept_from = 0
        if decoded is None or not keyframe < self._next <= n:
            if decoded is not None:
                decoded.close()
            # Without a keyframe at or before n, _seek decodes from the file's start.
            start = max(keyframe, 0)
            if self._kept:
                frame_bytes = self._kept_bytes / len(self._kept)
                kept_from = max(start, n + 1 - int(PREVIEW_KEPT_BYTES // frame_bytes))
            stream = self._converters.stream
            skip_before = index.pts[kept_from] if kept_from > start else None
            decoded = _seek(container, stream, self.path, av, start, skip_before)
            self._decoded = decoded
            self._next = start
            sought = True
        else:
            sought = False
        frame = None
        while self._next <= n:
            frame = next(decoded, None)
            if frame is None:
                raise RuntimeError(f"{self.path} ended before its frame {n}.")
            # Skipped frames are not given: the frame's number is its timestamp's.
            pts = frame.pts
            number = self._next
            if kept_from and pts is not None:
                number = bisect_left(index.pts, pts)
            if (sought and number >= kept_from) or number == n:
                self._keep(n, (number, frame))
            self._next = number + 1
        assert frame is not None
        return frame

    def _keep(self, n: int, decoded: tuple[int, VideoFrame] | None) -> None:
        """Keeps the frame `decoded` (its number and frame) unless it is kept already,
        then drops the kept frames farthest from frame n while they hold more than
        PREVIEW_KEPT_BYTES (frame n's own stays)."""
        if decoded is not None and decoded[0] not in self._kept:
            number, frame = decoded
            self._kept[number] = frame
            self._kept_bytes += sum(plane.buffer_size for plane in frame.planes)
        if self._kept_bytes <= PREVIEW_KEPT_BYTES:
            return
        for number in sorted(self._kept, key=lambda kept: -abs(kept - n)):
            if self._kept_bytes <= PREVIEW_KEPT_BYTES or number == n:
                break
            frame = self._kept.pop(number)
            self._kept_bytes -= sum(plane.buffer_size for plane in frame.planes)

    def _piped_frame(self, n: int) -> np.ndarray:
        piped = self._piped
        if piped is None or n < self._next:
            if piped is not None:
                _close(piped)
            piped = graph().video_stream_frames(globals(), self.loader, self.format)
            self._piped = piped
            self._next = 0
        image = None
        while self._next <= n:
            # The CLI renumbers frames to a constant rate: decoded and discarded.
            image = next(piped, None)
            if image is None:
                raise _past_the_end(n, self._next)
            self._next += 1
        assert image is not None
        return image

    def close(self) -> None:
        """Closes the decoder and its file, or the pipe, and lets the kept frames go."""
        self._kept.clear()
        self._kept_bytes = 0
        if self._decoded is not None:
            self._decoded.close()
            self._decoded = None
        if self._converters is not None:
            self._converters.free()
            self._converters = None
        if self._container is not None:
            self._container.close()
            self._container = None
        if self._piped is not None:
            _close(self._piped)
            self._piped = None


# preview_frame keeps a reader for at most PREVIEW_READERS nodes, and closes one idle for
# PREVIEW_IDLE_SECONDS: Windows renames or deletes no file a reader holds open.
PREVIEW_READERS = 4
# The most bytes of decoded frames a PreviewReader keeps: about 170 frames of 1080p
# 8-bit 4:2:0 video (3.1 MB each), 20 of 4K 10-bit 4:2:0 (24.9 MB each).
PREVIEW_KEPT_BYTES = 512 << 20
PREVIEW_IDLE_SECONDS = 60.0
_previews_lock = Lock()
# By node id, the least recently used first.
_previews: OrderedDict[str, PreviewReader] = OrderedDict()
_previews_timer: Timer | None = None


def preview_frame(node_id: str, loader: VideoLoader, n: int) -> np.ndarray:
    """Frame `n` of the loader's video for node `node_id`'s Preview: float32 BGR, the
    frame Mode RGB with float RGB Precision reads (stream_items(n, n + 1)), whatever
    the loader's Mode. The node's PreviewReader stays open, so the frames after it come
    without a seek; it opens again when the node's file or settings change."""
    if n < 0:
        raise _before_the_start(n)
    path: Path = vars(loader)["path"]
    # A variable rate made constant numbers the frames otherwise.
    constant = None if loader.constant is None else vars(loader)["metadata"].fps
    key = (file_identity(path), loader.preview_format(), constant)
    with _previews_lock:
        # The reader is this call's alone until it is kept again.
        reader = _previews.pop(node_id, None)
    if reader is not None and reader.key != key:
        reader.close()
        reader = None
    if reader is None:
        reader = PreviewReader(loader, key)
    try:
        image = reader.frame(n)
    except BaseException:
        reader.close()
        raise
    _keep_preview(node_id, reader)
    return image


def previewed(path: str) -> bool:
    """Whether a kept preview reader holds the file at `path` open (Save Video names it
    when it cannot replace that file)."""
    with _previews_lock:
        paths = [reader.path for reader in _previews.values()]
    for held in paths:
        try:
            if os.path.samefile(held, path):
                return True
        except OSError:
            continue
    return False


def close_preview(node_id: str) -> None:
    """Closes node `node_id`'s preview reader, if it has one (the node was cleared or
    removed), so its file is no longer held open."""
    with _previews_lock:
        reader = _previews.pop(node_id, None)
    if reader is not None:
        _close_readers([reader])


def close_previews() -> None:
    """Closes every node's preview reader (at the worker's shutdown: a chain's end keeps
    them, for the next preview's step)."""
    global _previews_timer
    with _previews_lock:
        closing = list(_previews.values())
        _previews.clear()
        if _previews_timer is not None:
            _previews_timer.cancel()
            _previews_timer = None
    _close_readers(closing)


def _keep_preview(node_id: str, reader: PreviewReader) -> None:
    """Keeps `reader` as the node's, closing the one it replaces (a concurrent call's)
    and the least recently used beyond PREVIEW_READERS."""
    global _previews_timer
    reader.last_used = time.monotonic()
    with _previews_lock:
        replaced = _previews.pop(node_id, None)
        closing = [] if replaced is None else [replaced]
        _previews[node_id] = reader
        while len(_previews) > PREVIEW_READERS:
            closing.append(_previews.popitem(last=False)[1])
        if _previews_timer is None:
            _previews_timer = _idle_timer(PREVIEW_IDLE_SECONDS)
    _close_readers(closing)


def _idle_timer(seconds: float) -> Timer:
    timer = Timer(max(seconds, 0.0), _close_idle_previews)
    timer.daemon = True
    timer.start()
    return timer


def _close_idle_previews() -> None:
    """The idle timer: closes the readers idle for PREVIEW_IDLE_SECONDS, and waits for
    the next one to be."""
    global _previews_timer
    now = time.monotonic()
    with _previews_lock:
        idle = [
            node_id
            for node_id, reader in _previews.items()
            if now - reader.last_used >= PREVIEW_IDLE_SECONDS
        ]
        closing = [_previews.pop(node_id) for node_id in idle]
        _previews_timer = None
        if _previews:
            oldest = min(reader.last_used for reader in _previews.values())
            _previews_timer = _idle_timer(oldest + PREVIEW_IDLE_SECONDS - now)
    _close_readers(closing)


def _close_readers(readers: list[PreviewReader]) -> None:
    """Closes each reader, logging every failure; the first is raised once all have
    closed."""
    error: Exception | None = None
    for reader in readers:
        try:
            reader.close()
        except Exception as failure:
            logger.warning(
                "Closing the Preview's reader of %s failed",
                reader.path,
                exc_info=failure,
            )
            error = error or failure
    if error is not None:
        raise error
