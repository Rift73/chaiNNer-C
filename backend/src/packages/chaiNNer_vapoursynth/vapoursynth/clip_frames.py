from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from sanic.log import logger

import navi
from api import Generator, IteratorOutputInfo, NodeContext, OutputId
from nodes.groups import if_enum_group
from nodes.impl.colour_info import (
    VIDEO_MODE_LABELS,
    ColourInfo,
    VideoMode,
    code_to_float,
    detect_colour_info,
)
from nodes.impl.frame_times import FrameRate, FrameTimes
from nodes.impl.vapoursynth.colour_props import colour_stream, vs_pix_fmt
from nodes.impl.vapoursynth.runner import (
    ClipInfo,
    VSScriptError,
    clip_props,
    read_frames,
    read_planes,
)
from nodes.impl.vapoursynth.script import (
    BRIDGE_IMPORT,
    VideoClip,
    VSFilter,
    clip_var,
    one_clip,
)
from nodes.properties.inputs import (
    EnumInput,
    NumberInput,
    VideoClipInput,
    VideoSeekInput,
)
from nodes.properties.outputs import (
    ColourInfoOutput,
    ImageOutput,
    LargeImageOutput,
    NumberOutput,
)

from ..chains import chain_dir, write_script
from . import clips_group

# One item of the frames: Frame, Index, Y, U, V (None for another mode's outputs).
Item = tuple[
    np.ndarray | None, int, np.ndarray | None, np.ndarray | None, np.ndarray | None
]
# The time base of the frame times of a clip whose frames' durations differ: 1/90000
# second, MPEG's.
TIME_BASE = Fraction(1, 90000)


class FrameSelection(Enum):
    # The seek bar's Set start and Set end buttons set these values (VideoSeekInput).
    ALL = "all"
    RANGE = "range"


def frame_range(selection: FrameSelection, first: int, last: int, count: int):
    """The frames start..end-1 a run renders: all, or Start to End (an End past the end
    reads to the end)."""
    if selection is FrameSelection.ALL:
        return 0, count
    if first > last:
        raise ValueError(f"Start ({first}) is after End ({last}).")
    if first >= count:
        raise ValueError(
            f"Start ({first}) is past the clip's last frame ({count - 1}). Set Start and"
            " End with the seek bar's Set start and Set end."
        )
    return first, min(last, count - 1) + 1


def varies(record: VideoClip | VSFilter) -> bool:
    """Whether a clip in the chain of `record` has frames whose durations differ under
    a constant clip rate (Frames to Clip of frames with their times)."""
    return (isinstance(record, VideoClip) and record.varies) or any(
        varies(dep) for dep in record.deps
    )


class Durations:
    """The durations that the frames of a run record (chainner_vs.record_durations) in
    `path`, by frame number, read as they are written; `default` for a frame without
    one."""

    def __init__(self, path: Path, default: Fraction | None):
        self.path = path
        self.default = default
        self.recorded: dict[int, tuple[int, int]] = {}
        self.offset = 0

    def __getitem__(self, n: int) -> Fraction:
        if n not in self.recorded:
            with self.path.open("rb") as file:
                file.seek(self.offset)
                text = file.read()
            # Whole lines only: the frame being rendered may be writing its own.
            text = text[: text.rfind(b"\n") + 1]
            self.offset += len(text)
            for line in text.decode("utf-8").splitlines():
                index, num, den = (int(part) for part in line.split())
                self.recorded[index] = (num, den)
        num, den = self.recorded[n]
        if num > 0 and den > 0:
            return Fraction(num, den)
        if self.default is None:
            raise ValueError(
                f"Frame {n} of the clip has no duration (_DurationNum, _DurationDen),"
                " and the clip has no frame rate (it varies)."
            )
        return self.default


@dataclass(frozen=True)
class FramesInfo:
    """The generator's metadata: the clip, the mode and the clip's ColourInfo."""

    clip: ClipInfo
    mode: VideoMode
    colour: ColourInfo


def get_item_types(info: FramesInfo):
    clip = info.clip
    width, height = clip.width or None, clip.height or None
    types: dict[OutputId, navi.ExpressionJson] = {}
    if info.mode is not VideoMode.PLANES:
        channels = 1 if clip.format_name.startswith("Gray") else 3
        types[OutputId(0)] = navi.Image(width=width, height=height, channels=channels)
    if info.mode is not VideoMode.RGB:
        chroma_width, chroma_height = info.colour.chroma_size
        types[OutputId(3)] = navi.Image(width=width, height=height, channels=1)
        chroma = navi.Image(
            width=chroma_width or None, height=chroma_height or None, channels=1
        )
        types[OutputId(4)] = types[OutputId(5)] = chroma
    return types


@clips_group.register(
    schema_id="chainner:vapoursynth:clip_frames",
    name="Clip Frames",
    description=[
        (
            "Iterates over the frames of a clip as images, rendered by vspipe: all of"
            " them, or a Range from Start to End."
        ),
        (
            "The seek bar picks the frame the Preview shows, rendered at each run and"
            " while the bar moves. Set start and Set end set the Range there, and Run"
            " this frame runs the chain on that frame alone. A Range renders only its"
            " frames, through every filter before this node."
        ),
        (
            "Gray clips give gray images; every other clip is converted to RGB (YUV with"
            " the clip's matrix, else as Load Video reads untagged video: BT.709 at"
            " least 1280 pixels wide or above 576 lines, else BT.601). Add a Convert"
            " Format node before this one to choose the conversion yourself."
        ),
        (
            "Mode Planes gives a YUV clip's Y, U and V planes at their own sizes"
            " instead, as Load Video's Planes mode does; Both gives both."
        ),
        (
            "Use this node's own Index and FPS for Save Image or Save Video. After a"
            " filter that drops or adds frames (decimation, double-rate"
            " deinterlacing) they differ from the source's, and an output of another"
            " loop (Load Video's Index) cannot be used in this one."
        ),
        (
            "A clip whose frames have durations of their own (a clip rate of 0, or"
            " Frames to Clip of a video whose frame rate varies) gives its frames"
            " with their times on FPS, which Save Video keeps. Filters that change"
            " the rate (Assume FPS, SelectEvery, change_fps, FlowFPS) work from the"
            " clip's average rate and lose those times: for them, load the video with"
            " Variable Frame Rate: Make constant."
        ),
    ],
    see_also=["chainner:vapoursynth:load_clip"],
    icon="MdVideoCameraBack",
    inputs=[
        VideoClipInput("Clip").with_docs(
            "The clip whose frames come out one by one as images.", hint=True
        ),
        VideoSeekInput(
            "Seek",
            frames_input=3,
            in_input=4,
            out_input=5,
            frame_count_output=8,
            fps_output=2,
        )
        .with_id(2)
        .with_docs(
            "The frame the Preview shows, by its number in this clip (0 is the first);"
            " each run renders it, and so does moving the bar, through the nodes"
            " before this one only. The bar is empty until the first run, which"
            " evaluates the chain to count the frames. Run this frame renders only that"
            " frame through what this node feeds (and what that needs).",
            hint=True,
        ),
        EnumInput(
            FrameSelection,
            "Frames",
            default=FrameSelection.ALL,
            option_labels={FrameSelection.ALL: "All", FrameSelection.RANGE: "Range"},
            preferred_style="tabs",
        )
        .with_id(3)
        .with_docs(
            "All renders every frame. Range renders only the frames from Start to End,"
            " both included, still through every filter before this node, so a frame"
            " after field matching or decimation is the one All gives.\n\n"
            "Example: Start `100`, End `199` gives 100 frames.",
            hint=True,
        ),
        if_enum_group(3, FrameSelection.RANGE)(
            NumberInput("Start", default=0, min=0)
            .with_id(4)
            .with_docs(
                "The first frame rendered, by its number in this clip (0 is the first)."
                " Past the clip's last frame, the run fails.\n\nExample: `100`",
                hint=True,
            ),
            NumberInput("End", default=9, min=0)
            .with_id(5)
            .with_docs(
                "The last frame rendered, included. Past the clip's last frame, the"
                " clip is rendered to its end.\n\nExample: `199`",
                hint=True,
            ),
        ),
        EnumInput(
            VideoMode,
            "Mode",
            default=VideoMode.RGB,
            option_labels=VIDEO_MODE_LABELS,
        )
        .with_id(1)
        .with_docs(
            "RGB gives each frame as one image (gray for a gray clip). Planes gives"
            " the planes as stored: Y with 0 black and 1 white, U and V centred on 0.5,"
            " values outside 0-1 kept (the clip's range and bit depth undone). Both"
            " gives both. Planes and Both need a YUV clip.",
            hint=True,
        ),
    ],
    outputs=[
        ImageOutput("Frame").null_unless(1, "VideoMode::Rgb | VideoMode::Both"),
        NumberOutput(
            "Index",
            output_type="""
                match Input3 {
                    FrameSelection::Range => max(int, Input4) & min(int, Input5),
                    _ => min(uint, max(0, IterOutput0.length - 1)),
                }
            """,
        )
        .with_docs(
            "The frame's number in this clip: 0 for its first frame, Start for the first"
            " frame of a Range."
        )
        .with_never_reason("Start is after End."),
        NumberOutput("FPS", output_type="0..").with_docs(
            "The clip's frame rate. When its frames' durations differ, the average"
            " rate (or the clip's own rate), which carries each frame's time to Save"
            " Video's FPS."
        ),
        ImageOutput("Y", channels=1).null_unless(
            1, "VideoMode::Planes | VideoMode::Both"
        ),
        ImageOutput("U", channels=1).null_unless(
            1, "VideoMode::Planes | VideoMode::Both"
        ),
        ImageOutput("V", channels=1).null_unless(
            1, "VideoMode::Planes | VideoMode::Both"
        ),
        ColourInfoOutput().with_docs(
            "The clip's colour information, from its first frame's properties"
            " (_Matrix, _Transfer, _Primaries, _Range, _ChromaLocation); a property"
            " that is not set is guessed as Load Video guesses it."
        ),
        LargeImageOutput("Preview", has_handle=False).with_docs(
            "The seek bar's frame in RGB (gray for a gray clip), whatever the Mode."
        ),
        NumberOutput("Frame Count", output_type="uint").with_docs(
            "The number of frames in this clip, after every filter before this node."
        ),
    ],
    iterator_outputs=IteratorOutputInfo(
        outputs=[0, 1, 3, 4, 5],
        length_type="""
            match Input3 {
                FrameSelection::Range => max(0, Input5 - Input4 + 1),
                _ => uint,
            }
        """,
    ).with_item_types(FramesInfo, get_item_types),
    node_context=True,
    side_effects=True,
    kind="generator",
)
def clip_frames_node(
    context: NodeContext,
    clip: VideoClip,
    seek: int,
    selection: FrameSelection,
    first: int,
    last: int,
    mode: VideoMode,
) -> tuple[Generator[Item], float, ColourInfo, np.ndarray, int]:
    folder = chain_dir(context)
    variable = varies(clip)

    def durations_file() -> Path:
        """A new file for the durations of one evaluation that this run reads: an
        evaluation of the same script elsewhere (another run of this node, a seek, the
        viewer) never writes it. It goes at the run's end, after its vspipe."""
        return folder / f"durations-{uuid.uuid4().hex[:12]}.txt"

    # The frames record their durations when the clip's rate varies (a rate of 0, or
    # durations from Frames to Clip); a clip of a constant rate costs nothing.
    var = clip_var(context.node_id)
    recorded = VideoClip(
        var=var,
        stmt=(
            f"{var} = chainner_vs.record_durations("
            f"{one_clip(clip, 'Clip Frames')}, {variable})"
        ),
        deps=(clip,),
        imports=frozenset({BRIDGE_IMPORT}),
        node_id=context.node_id,
    )
    script = write_script(context, [(recorded, "Clip")], folder / "frames.vpy")
    shown_durations = durations_file()
    context.add_cleanup(lambda: shown_durations.unlink(missing_ok=True))
    try:
        # One evaluation for the length, FPS, colour and the Preview.
        info, props, preview = clip_props(
            script, 0, context, preview=seek, durations=shown_durations
        )
    except VSScriptError as error:
        # The Preview frame's own error names no line of the chain.
        if error.node_id is None:
            error.node_id = context.node_id
        raise
    assert preview is not None
    shown = max(0, min(seek, info.num_frames - 1))
    # The Preview is the frame Mode RGB reads, unless it is the Y plane of a matrix
    # RGB cannot convert.
    is_frame = preview.shape[2] == (1 if info.format_name.startswith("Gray") else 3)
    if not is_frame:
        logger.warning(
            "Clip Frames: the Preview shows the Y plane in gray: RGB cannot convert"
            " the clip's matrix."
        )
    pix_fmt = vs_pix_fmt(info.format_name)
    colour, warnings = detect_colour_info(
        colour_stream(props, pix_fmt, info.width, info.height)
    )
    for warning in warnings:
        logger.warning("Clip Frames: %s", warning)
    if mode is not VideoMode.RGB and not pix_fmt.startswith("yuv"):
        raise ValueError(
            f"Mode {VIDEO_MODE_LABELS[mode]} needs a YUV clip, and this clip is"
            f" {info.format_name}. Choose Mode RGB, or convert the clip to YUV before"
            " this node."
        )
    # A Range that fails fails at its first item, so that the node still reports its
    # Preview and Frame Count, by which the seek bar sets the Range again.
    try:
        start, end = frame_range(selection, first, last, info.num_frames)
        invalid = None
    except ValueError as error:
        start = end = 0
        invalid = error
    times: FrameTimes | None = None
    # The duration of a frame without one.
    default: Fraction | None = None
    fps: float = info.fps_num / info.fps_den
    if variable or not info.fps_num:
        rate = Fraction(info.fps_num, info.fps_den) if info.fps_num else None
        if rate is None and props.get("_DurationNum", 0) > 0:
            # A clip rate of 0: the first frame's.
            rate = Fraction(props["_DurationDen"], props["_DurationNum"])
        if rate is None:
            raise ValueError(
                "The clip's frame rate varies (0) and its first frame has no duration"
                " (_DurationNum, _DurationDen): set one with Assume FPS."
            )
        default = 1 / rate
        times = FrameTimes([], TIME_BASE, None, complete=False)
        fps = FrameRate(float(rate), times)
    # The time of the current frame of the Range, from its start, in seconds.
    elapsed = Fraction(0)

    def note(index: int, durations: Durations) -> None:
        """Appends frame `index`'s start to the times before it is given, and the end
        after the Range's last frame, from the `durations` of the evaluation that gives
        it."""
        nonlocal elapsed
        if times is None:
            return
        starts = times.starts
        assert isinstance(starts, list)
        if index != start + len(starts) or index >= end:
            return
        tick = 0
        if starts:
            elapsed += durations[index - 1]
            # Rounded from the exact sum: no drift; strictly increasing.
            tick = max(round(elapsed / TIME_BASE), starts[-1] + 1)
        starts.append(tick)
        if index == end - 1:
            last = round((elapsed + durations[index]) / TIME_BASE)
            times.end = max(last, tick + 1)
            times.complete = True

    # Float samples as they are (VapourSynth's float chroma is centred on 0).
    float_samples = info.format_name.endswith(("H", "S"))

    def values(plane: np.ndarray, chroma: bool) -> np.ndarray:
        if float_samples:
            return plane + np.float32(0.5) if chroma else plane
        return code_to_float(plane, colour.bit_depth, colour.full_range, chroma)

    def ended(close: Callable[[], None], path: Path) -> Callable[[], None]:
        """The cleanup of a vspipe of the frames: `close` stops it (when the run ended
        before its last frame), then its durations file goes."""

        def end() -> None:
            close()
            path.unlink(missing_ok=True)

        return end

    def items(first: int, stop: int) -> Iterator[Item]:
        """The frames first..stop-1, numbered as the clip numbers them."""
        if invalid is not None:
            raise invalid
        if mode is VideoMode.RGB:
            if is_frame and (first, stop) == (shown, shown + 1):
                # Run this frame: the Preview is the frame, without a second vspipe.
                note(shown, Durations(shown_durations, default))
                yield preview, shown, None, None, None
                return
        # Each vspipe of the frames (a restart too) records in a file of its own.
        path = durations_file()
        durations = Durations(path, default)
        if mode is VideoMode.RGB:
            # The info above: vspipe evaluates the script once more, for the frames.
            frames = read_frames(
                script, 0, first, stop, info=info, context=context, durations=path
            )
            # Stops vspipe when the run ends before the last frame.
            context.add_cleanup(ended(frames.close, path))
            for index, frame in enumerate(frames, first):
                note(index, durations)
                yield frame, index, None, None, None
            return
        planes = read_planes(
            script,
            0,
            first,
            stop,
            info=info,
            rgb=mode is VideoMode.BOTH,
            context=context,
            durations=path,
        )
        context.add_cleanup(ended(planes.close, path))
        for index, (frame, y, u, v) in enumerate(planes, first):
            note(index, durations)
            yield frame, index, values(y, False), values(u, True), values(v, True)

    def frames(first: int = start, stop: int = end) -> Iterator[Item]:
        try:
            yield from items(first, stop)
        except VSScriptError as error:
            # A plugin's error at frame time names no line of the script. The
            # iteration's error arrives without this node, so it goes on it here.
            if error.node_id is None:
                error.node_id = context.node_id
            raise

    def around(before: int, after: int) -> tuple[Iterator[Item], int, int]:
        """The context frames around a Range (api/iter.py Generator.context), as Load
        Video reads them: up to `before` frames before Start and `after` after End, as
        far as the clip has them; none for All or a Range that cannot run."""
        b = a = 0
        if selection is FrameSelection.RANGE and invalid is None:
            b = max(0, min(before, start))
            a = max(0, min(after, info.num_frames - end))
        return frames(start - b, end + a), b, a

    # As Load Video's: items numbered from Start, and a one-frame Range (Run this frame)
    # is a one-item run of that frame, which Save Video saves as an image.
    one = selection is FrameSelection.RANGE and end - start == 1
    generator = (
        Generator.from_iter(supplier=frames, expected_length=end - start)
        .with_metadata(FramesInfo(info, mode, colour))
        .with_range(start, start if one else None, around)
    )
    # Frames come from vspipe's pipe, as Load Video's come from FFmpeg's.
    generator.source_paths = ()
    return generator, fps, colour, preview, info.num_frames
