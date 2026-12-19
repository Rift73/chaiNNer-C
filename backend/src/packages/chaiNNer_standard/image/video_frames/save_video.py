from __future__ import annotations

# `x as x` imports: the native mirror reads these names in native/src/video_io.cpp
import os as os
import re
import sys
import threading
import weakref
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from subprocess import Popen
from typing import Any, Callable, Literal

import ffmpeg as ffmpeg
import numpy as np
from sanic.log import logger as logger

from api import Collector, IteratorInputInfo, KeyInfo, NodeContext
from gpu import nvidia
from nodes.groups import Condition, if_enum_group, if_group, required
from nodes.impl.colour_info import (
    MATRIX_LABELS,
    SWSCALE_CHROMA_POSITION,
    ChromaLocation,
    ColourInfo,
    Matrix,
    PixelLayout,
    Primaries,
    Range,
    Transfer,
    float_to_code,
    high_definition,
    option_value,
    pixel_layout,
    subsampling_from_sizes,
    swscale_matrix,
)
from nodes.impl.ffmpeg import FFMpegEnv
from nodes.impl.frame_times import FrameTimes
from nodes.impl.image_utils import to_uint8, to_uint16
from nodes.impl.item_window import Prepared, register_phases
from nodes.impl.native_buffers import gbr_planes_u16
from nodes.impl.native_graph import graph
from nodes.impl.native_image_io import cv_save_image
from nodes.impl.plane_resample import Kernel, resample_plane
from nodes.impl.yuv_rgb import (
    guess_colour_info,
    planes_to_rgb,
    resolve_colour_info,
    siting,
)
from nodes.properties.inputs import (
    ColourInfoInput,
    DirectoryInput,
    EnumInput,
    ImageInput,
    RelativePathInput,
    SliderInput,
    TextInput,
    colour_override_inputs,
)
from nodes.properties.inputs.generic_inputs import AudioStreamInput
from nodes.properties.inputs.numeric_inputs import NumberInput
from nodes.utils.utils import get_h_w_c

from .. import video_frames_group


class VideoFormat(Enum):
    MKV = "mkv"
    MP4 = "mp4"
    MOV = "mov"
    WEBM = "webm"
    AVI = "avi"
    GIF = "gif"

    @property
    def ext(self) -> str:
        return self.value

    @property
    def muxer(self) -> str:
        """FFmpeg's muxer for the extension, as FFmpeg picks it from a file name: Save Video
        writes a temporary file ending in .tmp, so it names the muxer."""
        return "matroska" if self == VideoFormat.MKV else self.value

    @property
    def encoders(self) -> tuple[VideoEncoder, ...]:
        return graph().video_container_encoders(globals(), self)


class VideoEncoder(Enum):
    H264 = "libx264"
    H265 = "libx265"
    VP9 = "libvpx-vp9"
    FFV1 = "ffv1"
    AV1 = "libsvtav1"
    PRORES = "prores_ks"
    H264_NVENC = "h264_nvenc"
    H265_NVENC = "hevc_nvenc"
    AV1_NVENC = "av1_nvenc"

    @property
    def formats(self) -> tuple[VideoFormat, ...]:
        return graph().video_encoder_formats(globals(), self)

    @property
    def bit_depths(self) -> tuple[int, ...]:
        """The bit depths the encoder takes in the pinned FFmpeg (ffmpeg -h encoder=...),
        of those Save Video writes, in increasing order. NVENC has no deeper coding: its
        16-bit input formats are encoded in 10 bits."""
        return {
            VideoEncoder.H264: (8, 10),
            VideoEncoder.H265: (8, 10, 12),
            VideoEncoder.VP9: (8, 10, 12),
            VideoEncoder.FFV1: (8, 9, 10, 12, 14, 16),
            VideoEncoder.AV1: (8, 10),
            VideoEncoder.PRORES: (10,),
            VideoEncoder.H264_NVENC: (8, 10),
            VideoEncoder.H265_NVENC: (8, 10),
            VideoEncoder.AV1_NVENC: (8, 10),
        }[self]

    @property
    def pixel_formats(self) -> tuple[str, ...]:
        """The YUV and RGB pixel formats the encoder takes in the pinned FFmpeg, of those
        Save Video writes. NVENC's own semi-planar and MSB-aligned forms of these (p010le,
        nv16, p210le, yuv444p10msble) are FFmpeg's choice for them, which only moves the
        same codes; its 10-bit RGB would be coded as 4:2:0 YUV, so it is left out. What
        an older GPU lacks (10 bits, 4:2:2, 4:4:4), the encoder refuses when it starts."""
        depths = ["" if depth == 8 else f"{depth}le" for depth in self.bit_depths]
        layouts = {
            VideoEncoder.AV1: ("420",),
            VideoEncoder.AV1_NVENC: ("420",),
            VideoEncoder.PRORES: ("422", "444"),
        }.get(self, ("420", "422", "444"))
        formats = [f"yuv{layout}p{depth}" for layout in layouts for depth in depths]
        if self in (VideoEncoder.H265, VideoEncoder.VP9, VideoEncoder.FFV1):
            formats += [f"gbrp{depth}" for depth in depths]
        if self is VideoEncoder.FFV1:
            formats.remove("gbrp")  # FFV1 takes 8-bit RGB as bgr0 only
        if self in (VideoEncoder.H264_NVENC, VideoEncoder.H265_NVENC):
            formats.append("gbrp")
        return tuple(formats)

    @property
    def auto_depth(self) -> int | None:
        """The most bits Bit Depth Auto gives the encoder: what players commonly
        decode (H.264 8, H.265, VP9 and AV1 10); FFV1 keeps the source's."""
        return {
            VideoEncoder.H264: 8,
            VideoEncoder.H265: 10,
            VideoEncoder.VP9: 10,
            VideoEncoder.AV1: 10,
            VideoEncoder.PRORES: 10,
            VideoEncoder.H264_NVENC: 8,
            VideoEncoder.H265_NVENC: 10,
            VideoEncoder.AV1_NVENC: 10,
        }.get(self)

    @property
    def nvenc(self) -> bool:
        return self.value.endswith("_nvenc")


class VideoPreset(Enum):
    ULTRA_FAST = "ultrafast"
    SUPER_FAST = "superfast"
    VERY_FAST = "veryfast"
    FAST = "fast"
    MEDIUM = "medium"
    SLOW = "slow"
    SLOWER = "slower"
    VERY_SLOW = "veryslow"


class ProResProfile(Enum):
    PROXY = "proxy"
    LT = "lt"
    STANDARD = "standard"
    HQ = "hq"
    P4444 = "4444"
    P4444_XQ = "4444xq"


class NvencPreset(Enum):
    P1 = "p1"
    P2 = "p2"
    P3 = "p3"
    P4 = "p4"
    P5 = "p5"
    P6 = "p6"
    P7 = "p7"


class AudioSettings(Enum):
    AUTO = "auto"
    COPY = "copy"
    TRANSCODE = "transcode"


class Simplicity(Enum):
    SIMPLE = 0
    ADVANCED = 1


class SimpleVideoFormat(Enum):
    MP4_H264 = "mp4_h264"
    MP4_H265 = "mp4_h265"
    WEBM = "webm"
    GIF = "gif"


class VideoInputMode(Enum):
    RGB = "rgb"
    PLANES = "planes"


class BitDepth(Enum):
    AUTO = "auto"
    BITS_8 = "8"
    BITS_10 = "10"
    BITS_12 = "12"
    BITS_16 = "16"


class SitingCorrection(Enum):
    AUTO = "auto"
    OFF = "off"
    ON = "on"


def get_simple_format(
    simple_video_format: SimpleVideoFormat, quality: int
) -> tuple[VideoFormat, VideoEncoder, VideoPreset, int]:
    return graph().video_simple_format(globals(), simple_video_format, quality)


PARAMETERS: dict[VideoEncoder, list[Literal["preset", "crf", "profile", "cq"]]] = {
    VideoEncoder.H264: ["preset", "crf"],
    VideoEncoder.H265: ["preset", "crf"],
    VideoEncoder.VP9: ["crf"],
    VideoEncoder.FFV1: [],
    VideoEncoder.AV1: ["preset", "crf"],
    VideoEncoder.PRORES: ["profile"],
    VideoEncoder.H264_NVENC: ["preset", "cq"],
    VideoEncoder.H265_NVENC: ["preset", "cq"],
    VideoEncoder.AV1_NVENC: ["preset", "cq"],
}


@dataclass(frozen=True)
class WriteSettings:
    """Save Video's input mode, Colour Info input (None when unconnected), the five
    colour choices (ColourInfo.with_choices's arguments), bit depth and chroma siting
    correction."""

    mode: VideoInputMode
    colour: ColourInfo | None
    choices: tuple[Matrix, Transfer, Primaries, Range, ChromaLocation]
    bit_depth: BitDepth
    siting: SitingCorrection


def rgb_payload(img: np.ndarray, white: float) -> np.ndarray:
    """An RGB frame as Save Video pipes it: gbrp16le, the G, B and R planes in 16 bits,
    so FFmpeg's YUV conversion keeps more than 8 bits of the float image, with 1.0 as
    the code `white` (Writer.rgb_white)."""
    planes = gbr_planes_u16(np.ascontiguousarray(img), white)
    if planes is not None:
        return planes
    scaled = np.rint(np.clip(img, 0, 1) * white).astype(np.uint16)
    return np.ascontiguousarray(scaled.transpose(2, 0, 1)[[1, 0, 2]])


def atomic_target(path: str) -> Any:
    """A temporary file in path's folder, renamed onto path by commit()
    (native/include/atomic_file.hpp): the output of Save Video's audio mux and copy pass,
    and the check of path before the encode. FFmpeg on
    Windows reads its arguments as UTF-8, which a lone UTF-16 unit in a name does not have."""
    if sys.platform == "win32":
        try:
            path.encode("utf-8")
        except UnicodeEncodeError:
            shown = path.encode("utf-8", "backslashreplace").decode("utf-8")
            raise ValueError(
                f"FFmpeg cannot write to {shown} on Windows: the folder or file name"
                " holds a character that is not valid text. Choose another name."
            ) from None
    return graph().AtomicTarget(path)


def claim_video_file(path: str) -> str:
    """The name Save Video's FFmpeg writes the video under: path when no file is there,
    else the first free one of <name>-2<ext>, <name>-3<ext> and so on, created empty here
    so that no other writer takes it."""
    return graph().video_claim_file(globals(), path)


def colour_tags(colour: ColourInfo) -> dict[str, str]:
    """`colour` as FFmpeg's colour tag options."""
    return {
        "colorspace": option_value(colour.matrix),
        "color_primaries": option_value(colour.primaries),
        "color_trc": option_value(colour.transfer),
        "color_range": option_value(colour.range),
        "chroma_sample_location": option_value(colour.chroma_location),
    }


def planar_format(colour: ColourInfo) -> str:
    """The planar pixel format of planes coded as `colour` says (4:4:4, 4:2:2 or 4:2:0
    YUV, or RGB for the identity matrix)."""
    depth = "" if colour.bit_depth == 8 else f"{colour.bit_depth}le"
    if colour.matrix is Matrix.RGB:
        return f"gbrp{depth}"
    layout = {(0, 0): "444", (1, 0): "422", (1, 1): "420"}[colour.subsampling]
    return f"yuv{layout}p{depth}"


# What to do when the frames do not fit the FPS's times (TimedPipe, Writer.close).
FIT_THE_FPS = (
    "Connect the FPS of the node that gives the frames (Clip Frames), or type a number"
    " for a constant rate."
)


class TimedPipe:
    """Frames with their own times as NUT: rawvideo packets, each at its frame's start in
    the times' time base, which FFmpeg reads from Save Video's pipe in place of rawvideo at
    a constant rate. A frame goes out as soon as it is given. Frames past the end of the
    times follow at the average rate's step, with one warning."""

    def __init__(
        self,
        times: FrameTimes,
        rate: float,
        pixel_format: str,
        width: int,
        height: int,
        warn: Callable[[str], None],
    ):
        import av

        self.times = times
        self.rate = rate
        self.warn = warn
        self.frames = 0
        self.start = 0
        self.chunks: list[bytes] = []
        # A buffer that holds a whole frame (at most 6 bytes a pixel: 16-bit RGB or 4:4:4),
        # and a flush after each packet: one chunk a frame, written when the frame is.
        self.container = av.open(
            self,
            "w",
            format="nut",
            buffer_size=width * height * 6 + 65536,
            container_options={"flush_packets": "1"},
        )
        self.stream = self.container.add_stream("rawvideo")
        self.stream.codec_context.width = width
        self.stream.codec_context.height = height
        self.stream.codec_context.pix_fmt = pixel_format
        self.stream.time_base = times.time_base
        self.packet = av.Packet

    def write(self, data: bytes) -> int:
        self.chunks.append(data)
        return len(data)

    def packets(self, payload: bytes) -> list[bytes]:
        """The NUT bytes of the next frame, whose bytes are `payload` (a bytes-like object:
        the frame's own memory where it can be, video_io.cpp frame_payload): its packet, after
        the header at the first frame."""
        starts = self.times.starts
        index = self.frames
        if index < len(starts):
            self.start = int(starts[index])
        else:
            if index == len(starts):
                self.warn(
                    f"Save Video got more frames than the FPS has times for ({len(starts)}):"
                    " a node before it changed the number of frames, so the rest follow at"
                    f" {self.rate:g} FPS. {FIT_THE_FPS}"
                )
            self.start += max(1, round(1 / (self.rate * self.times.time_base)))
        self.frames += 1
        packet = self.packet(payload)
        packet.stream = self.stream
        packet.time_base = self.times.time_base
        packet.pts = packet.dts = self.start
        self.container.mux_one(packet)
        chunks, self.chunks = self.chunks, []
        return chunks


@dataclass
class Writer:
    container: VideoFormat
    encoder: VideoEncoder | None
    fps: float
    audio: object | None
    audio_settings: AudioSettings
    save_path: str
    output_params: dict[str, str | float]
    global_params: list[str]
    ffmpeg_env: FFMpegEnv
    # save_path's atomic target, whose check() runs before the encode. FFmpeg writes save_path
    # itself when it is free, else a free name beside it, `<name>-2<ext>` and so on
    # (video_io.cpp writer_open); a run that ends early keeps that file, finished.
    target: Any
    out: Popen | None = None
    # Save Video's colour settings; None writes RGB as without them (Auto, 8-bit).
    settings: WriteSettings | None = None
    # In Planes mode, how the planes are coded (from the first frame).
    coding: ColourInfo | None = None
    # The encode pass writes a fragmented MP4 or MOV, which the pass that finishes it (the
    # audio mux, else a stream copy) writes with -movflags faststart (video_io.cpp save_video).
    faststart: bool = False
    # Frames with their own times (frame_times) go through this pipe, made at the start.
    timed_pipe: TimedPipe | None = None
    # Save Video's node context, held weakly, which shows the writer's warnings.
    context: Callable[[], NodeContext | None] | None = None

    @property
    def frame_times(self) -> FrameTimes | None:
        """The frames' own times, which the FPS carries when it is a variable-rate
        video's (a FrameRate); None for a constant rate and for AVI, which keeps none."""
        if self.container is VideoFormat.AVI:
            return None
        return getattr(self.fps, "times", None)

    def warn(self, message: str) -> None:
        context = self.context() if self.context is not None else None
        if context is None:
            logger.warning(message)
        else:
            context.warn(message)

    def start(self, width: int, height: int):
        if self.encoder is VideoEncoder.AV1:
            # SVT-AV1 prints its settings to stderr whatever FFmpeg's log level is, and
            # a finished encode logs what FFmpeg printed. FFmpeg inherits this.
            os.environ.setdefault("SVT_LOG", "1")
        times = self.frame_times
        if times is not None:
            # Each frame at its own time, in its own time base: no constant output rate.
            params = self.output_params
            params.pop("r", None)
            params["fps_mode"] = "passthrough"
            params["enc_time_base"] = "demux"
            if self.container in (VideoFormat.MP4, VideoFormat.MOV):
                params["video_track_timescale"] = times.time_base.denominator
            if times.complete and times.end is not None and len(times.starts):
                _append_bsf(
                    params, _last_duration(times, int(times.starts[-1]), times.end)
                )
        # Create the writer and run process
        graph().video_writer_start(globals(), self, width, height)
        if times is not None and self.out is not None:
            self.timed_pipe = TimedPipe(
                times, float(self.fps), self.pipe_format, width, height, self.warn
            )

    def write_frame(self, frame: object, prepared: Prepared | None = None):
        """Writes a frame: an image, or Save Video's iterated inputs (Image Sequence,
        Y, U, V), of which its Input Mode takes the image or the planes."""
        graph().video_writer_frame(globals(), self, frame, prepared)

    def early_end(self) -> tuple[str, float] | None:
        """For the finishing pass of a run that ended early (video_io.cpp finish_ended):
        the bitstream filter that gives the last frame written its duration up to the next
        frame's start (the times' end after the last frame), and that end in seconds, where
        the audio is cut. None for a constant rate, for GIF and when the end is unknown."""
        pipe = self.timed_pipe
        if pipe is None or pipe.frames == 0 or self.container is VideoFormat.GIF:
            return None
        times = pipe.times
        if pipe.frames < len(times.starts):
            end = int(times.starts[pipe.frames])
        elif (
            pipe.frames == len(times.starts)
            and times.complete
            and times.end is not None
        ):
            end = times.end
        else:
            return None
        bsf = _last_duration(times, pipe.start, end, from_start=True)
        return bsf, float(end * times.time_base)

    def close(self):
        """Finishes a completed run (the collector's on_complete). A stopped or failed
        run never comes here: the chain's cleanup keeps its video (writer_end), so the
        count is not judged then."""
        pipe = self.timed_pipe
        if (
            pipe is not None
            and pipe.times.complete
            and pipe.frames < len(pipe.times.starts)
        ):
            self.warn(
                f"Save Video got {pipe.frames} frames where the FPS has the times of"
                f" {len(pipe.times.starts)}: a node before it changed the number of"
                f" frames. {FIT_THE_FPS}"
            )
        graph().video_writer_close(globals(), self)

    def _planes(
        self, frame: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The frame's Y, U and V planes in Planes mode, None in RGB mode."""
        settings = self.settings
        if settings is None or settings.mode is VideoInputMode.RGB:
            return None
        assert isinstance(frame, tuple)
        _, y, u, v = frame
        if y is None or u is None or v is None:
            raise ValueError(
                "Save Video's Planes mode needs the Y, U and V planes (gray video, without"
                " U and V, cannot be written)."
            )
        return y, u, v

    @staticmethod
    def _image(frame: object) -> np.ndarray:
        image = frame[0] if isinstance(frame, tuple) else frame
        if image is None:
            raise ValueError("Save Video's RGB mode needs the Image Sequence.")
        assert isinstance(image, np.ndarray)
        return image

    def first_frame(self, frame: object) -> tuple[int, int]:
        """The video's (width, height) from its first frame: the image's, or in Planes
        mode the Y plane's, when the planes' coding is also set. The pixel format is
        checked here, before FFmpeg starts (whose failure to start is only logged)."""
        planes = self._planes(frame)
        if planes is None:
            h, w, _ = get_h_w_c(self._image(frame))
            self._check_pixel_format(w, h)
            return w, h
        settings = self.settings
        assert settings is not None
        y, u, v = planes
        luma, chroma = (y.shape[1], y.shape[0]), (u.shape[1], u.shape[0])
        if u.shape != v.shape:
            raise ValueError(
                f"The U and V planes must have one size, not {chroma[0]}x{chroma[1]} and"
                f" {v.shape[1]}x{v.shape[0]}."
            )
        subsampling = subsampling_from_sizes(luma, chroma)
        if subsampling not in ((0, 0), (1, 0), (1, 1)):
            raise ValueError(
                f"Save Video writes 4:4:4, 4:2:2 and 4:2:0 planes; U and V of"
                f" {chroma[0]}x{chroma[1]} beside a {luma[0]}x{luma[1]} Y are none of them."
            )
        colour = resolve_colour_info(settings.colour, luma, chroma, *settings.choices)
        if colour.matrix is Matrix.RGB and subsampling != (0, 0):
            raise ValueError(
                "RGB-coded planes (G, B, R) cannot be subsampled: use 4:4:4."
            )
        self.coding = replace(colour, bit_depth=self._bit_depth())
        self._check_pixel_format(*luma)
        return luma

    def _bit_depth(self) -> int:
        """Bit Depth, or for Auto the Colour Info's (8 without it) rounded up to one the
        encoder takes (else its deepest), at most the encoder's auto_depth."""
        settings = self.settings
        if settings is not None and settings.bit_depth is not BitDepth.AUTO:
            return int(settings.bit_depth.value)
        depth = 8
        if settings is not None and settings.colour is not None:
            depth = max(8, settings.colour.bit_depth)
        encoder = self.encoder
        if encoder is None:
            return depth
        depths = encoder.bit_depths
        depth = next((d for d in depths if d >= depth), depths[-1])
        cap = encoder.auto_depth
        return depth if cap is None else min(depth, cap)

    @property
    def _output_layout(self) -> PixelLayout | None:
        """The coding of the -pix_fmt given; None without one, or without output options
        to read."""
        params = self.output_params
        fmt = str(params.get("pix_fmt", "")) if hasattr(params, "get") else ""
        return pixel_layout(fmt) if fmt else None

    @property
    def pipe_format(self) -> str:
        """The pixel format frames are piped in: the planes' own; RGB as gbrp16le, so
        a YUV conversion keeps more than 8 bits, but as bgr24 for GIF's palette and RGB
        output of up to 8 bits, which then stay exact (libswscale reduces 16 bits to 8
        by a shift, off by one for half the codes)."""
        if self.coding is not None:
            return planar_format(self.coding)
        output = self._output_layout
        if self.container is VideoFormat.GIF or (
            output is not None and output.kind == "rgb" and output.bit_depth <= 8
        ):
            return "bgr24"
        return "gbrp16le"

    @property
    def rgb_white(self) -> float:
        """The gbrp16le code of white: libswscale's RGB to YUV or gray takes 65280 as
        white at every output depth, so 65535 gave Y 236 at 8 bits, limited range; RGB
        output reaches its highest code at 65535. Without a -pix_fmt, FFmpeg keeps the
        piped RGB on an encoder that takes RGB and converts to YUV on one that does not
        (H.264, and a container's default encoder)."""
        output = self._output_layout
        if output is None:
            encoder = self.encoder
            takes_rgb = encoder is not None and any(
                fmt.startswith("gbrp") for fmt in encoder.pixel_formats
            )
            return 65535.0 if takes_rgb else 65280.0
        return 65280.0 if output.kind in ("yuv", "gray") else 65535.0

    @property
    def input_options(self) -> dict[str, str]:
        """FFmpeg's options for the piped frames besides their format: in Planes mode the
        colour tags the output gets (_tag: the planes' own, a user's tag winning), as
        FFmpeg 8.1 converts frames whose tags differ from the output's (untagged BT.709
        planes came out with other codes) where the integrated 5.1.2 only tags them, so
        planes are never converted. None for RGB, which the scale filter converts to the
        output's tags."""
        if self.coding is None:
            return {}
        params = self.output_params
        user = params if hasattr(params, "get") else {}
        return {
            key: str(user.get(key, value))
            for key, value in colour_tags(self.coding).items()
        }

    def check_frame(self, frame: object, size: tuple[int, int]) -> None:
        """Check the source geometry before writing even a prepared payload."""
        planes = self._planes(frame)
        if planes is None:
            h, w, _ = get_h_w_c(self._image(frame))
            if (w, h) != size:
                raise ValueError(
                    f"The frames changed size: {w}x{h} after {size[0]}x{size[1]}."
                )
            return
        coding = self.coding
        assert coding is not None
        y, u, v = planes
        luma, chroma = coding.luma_size, coding.chroma_size
        if (
            (y.shape[1], y.shape[0]) != luma
            or (u.shape[1], u.shape[0]) != chroma
            or u.shape != v.shape
        ):
            raise ValueError(
                f"The planes changed size: Y {y.shape[1]}x{y.shape[0]}, U"
                f" {u.shape[1]}x{u.shape[0]} and V {v.shape[1]}x{v.shape[0]} after"
                f" Y {luma[0]}x{luma[1]} and U/V {chroma[0]}x{chroma[1]}."
            )

    def payload(self, frame: object) -> np.ndarray:
        """A frame's bytes in pipe_format."""
        coding = self.coding
        planes = self._planes(frame)
        if coding is None or planes is None:
            if self.pipe_format == "bgr24":
                return to_uint8(self._image(frame), normalized=True)
            return rgb_payload(self._image(frame), self.rgb_white)
        self.check_frame(frame, coding.luma_size)
        y, u, v = planes
        u, v = self._sited(u, v)
        chroma_coded = coding.matrix is not Matrix.RGB
        codes = [
            float_to_code(
                plane, coding.bit_depth, coding.full_range, chroma_coded and i > 0
            )
            for i, plane in enumerate((y, u, v))
        ]
        return np.concatenate([c.ravel() for c in codes])

    def _sited(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """U and V moved by the chroma siting correction: resized planes keep the source's
        chroma positions only where its siting is centred, so chroma sited elsewhere is
        resampled (Spline36) to where the saved siting places it. Auto corrects when the
        Colour Info says the source was not centre-sited and the chroma grew."""
        settings, coding = self.settings, self.coding
        assert settings is not None and coding is not None
        source = settings.colour
        if settings.siting is SitingCorrection.OFF:
            return u, v
        if source is None:
            if settings.siting is SitingCorrection.ON:
                raise ValueError(
                    "Chroma Siting Correction On needs the Colour Info input: the source's"
                    " plane sizes."
                )
            return u, v
        (width, height), (source_width, source_height) = (
            coding.chroma_size,
            source.chroma_size,
        )
        if settings.siting is SitingCorrection.AUTO and not (
            source.chroma_location is not ChromaLocation.CENTER
            and (width > source_width or height > source_height)
        ):
            return u, v
        _, _, new_left, new_top = siting(coding.chroma_location, coding.subsampling)
        _, _, old_left, old_top = siting(source.chroma_location, source.subsampling)
        # In chroma pixels of the saved planes: where the saved siting expects each
        # sample, less where the source's siting put the sample now there.
        left = new_left - old_left * width / source_width
        top = new_top - old_top * height / source_height
        if left == 0 and top == 0:
            return u, v
        u, v = (
            resample_plane(
                p, width, height, Kernel.SPLINE36, src_left=left, src_top=top
            )
            for p in (u, v)
        )
        return u, v

    def save_frame(self, frame: object, path: Path) -> None:
        """Saves the frame as the video would hold it to the PNG at path, in the video's
        folder, without starting FFmpeg (a run of one chosen frame): the RGB image, or the
        planes, their chroma moved by the siting correction, converted to RGB by their
        coding; in 16 bits when the video would have more than 8, else in 8. A frame the
        video's writer would refuse, or settings it could not start with, raise as they
        would at the video's first frame."""
        width, height = self.first_frame(frame)
        graph().video_writer_check(globals(), self, width, height)
        params = dict(self.output_params)
        self.colour_options(params, width, height)
        planes, coding = self._planes(frame), self.coding
        if planes is None or coding is None:
            img = self._image(frame)
        else:
            y, u, v = planes
            u, v = self._sited(u, v)
            # The matrix leaves values outside 0..1 (planes_to_rgb does not clip).
            img = np.clip(
                planes_to_rgb(
                    y, u, v, coding.matrix, coding.chroma_location, Kernel.SPLINE36
                ),
                0,
                1,
            )
        deep = pixel_layout(str(params["pix_fmt"])).bit_depth > 8
        cv_save_image(
            path,
            to_uint16(img, normalized=True) if deep else to_uint8(img, normalized=True),
            [],
        )

    def colour_options(self, params: dict[str, Any], width: int, height: int) -> None:
        """Save Video's colour options, in place, before the
        writer starts: GIF gets a palette made for each frame; YUV output carries all its
        colour tags, -chroma_sample_location included, and is converted to match them
        with filtered chroma, exact rounding and explicit chroma positions (libswscale
        otherwise assumes centre siting). A tag the user gives in Additional parameters
        wins and a user -vf runs before the conversion; RGB output and a user
        -filter_complex (or -lavfi) keep FFmpeg's own conversion. Planes are written in
        their own format, without conversion."""
        if "pix_fmt" not in params or {"filter_complex", "lavfi"} & params.keys():
            return
        if self.container is VideoFormat.GIF:
            # FFmpeg would replace yuv420p with the fixed 3-3-2 palette of bgr8.
            if str(params["pix_fmt"]) == "yuv420p":
                params["pix_fmt"] = "pal8"
                _append_filter(
                    params,
                    "split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1",
                )
            return
        coding = self.coding
        if coding is not None:
            params["pix_fmt"] = planar_format(coding)
            self._tag(params, coding)
            _append_frame_tags(params)
            _nvenc_siting(params)
            return
        depth = self._bit_depth()
        if str(params["pix_fmt"]) == "yuv420p":
            layout = "420"
            if params.get("vcodec") == VideoEncoder.PRORES.value:
                layout = "444" if _prores_444(params) else "422"
            params["pix_fmt"] = f"yuv{layout}p" + ("" if depth == 8 else f"{depth}le")
        if not str(params["pix_fmt"]).startswith(("yuv", "nv", "p0", "p2")):
            return
        colour = self._rgb_colour(width, height)
        if colour is None:
            self._tag_by_size(params, width, height)
        else:
            self._tag(params, colour)
        self._append_conversion(params)
        _append_frame_tags(params)
        _nvenc_siting(params)

    def _rgb_colour(self, width: int, height: int) -> ColourInfo | None:
        """The YUV output's colour in RGB mode: the Colour Info input (else the size
        guess) with the choices applied; None without either (the size guess by tags).
        An RGB-coded Colour Info gives its transfer and primaries only."""
        settings = self.settings
        if settings is None:
            return None
        chosen = any(choice.value != "auto" for choice in settings.choices)
        if settings.colour is None and not chosen:
            return None
        guess = guess_colour_info((width, height), (-(-width // 2), -(-height // 2)))
        base = settings.colour or guess
        if base.matrix is Matrix.RGB:
            base = replace(
                base,
                matrix=guess.matrix,
                range=guess.range,
                chroma_location=guess.chroma_location,
            )
        colour = base.with_choices(*settings.choices)
        if self.encoder is VideoEncoder.PRORES and settings.choices[3] is Range.AUTO:
            colour = replace(colour, range=Range.LIMITED)  # ProRes knows no other
        if colour.matrix in (Matrix.BT2020_CL, Matrix.YCGCO, Matrix.ICTCP, Matrix.RGB):
            raise ValueError(
                f"Save Video's RGB mode cannot convert to the {MATRIX_LABELS[colour.matrix]}"
                " matrix (FFmpeg's scale filter has no such conversion). Convert with RGB"
                " to Planes and save in Planes mode, or choose another Matrix."
            )
        return colour

    @staticmethod
    def _tag(params: dict[str, Any], colour: ColourInfo) -> None:
        """The colour tags, and for H.265 and AV1 the HDR10 metadata (the mastering display
        and light levels) as x265 and SVT-AV1 write it; a user's tag or encoder option
        wins."""
        for key, value in colour_tags(colour).items():
            params.setdefault(key, value)
        hdr = colour.hdr
        names = {
            VideoEncoder.H265.value: ("x265-params", "master-display", "max-cll"),
            VideoEncoder.AV1.value: (
                "svtav1-params",
                "mastering-display",
                "content-light",
            ),
        }.get(str(params.get("vcodec")))
        if hdr is None or names is None:
            return
        key, mastering_key, light_key = names
        user = str(params.get(key, ""))
        options = [user] if user else []
        if hdr.mastering_display is not None and f"{mastering_key}=" not in user:
            mastering = hdr.mastering_display
            if key == "svtav1-params":
                mastering = _svt_mastering_display(mastering)
            options.append(f"{mastering_key}={mastering}")
        if (hdr.max_cll, hdr.max_fall) != (None, None) and f"{light_key}=" not in user:
            options.append(f"{light_key}={hdr.max_cll or 0},{hdr.max_fall or 0}")
        if options:
            params[key] = ":".join(options)

    @staticmethod
    def _tag_by_size(params: dict[str, Any], width: int, height: int) -> None:
        """Without a user matrix, primaries or transfer, the size picks BT.601 or BT.709
        (players disagree on untagged video, upstream chaiNNer #3053). A user matrix picks
        the missing primaries and transfer of its own family (BT.2020: bt2020 primaries
        and BT.709's curve, which H.273 makes BT.2020's at 8 bits); primaries or a
        transfer without a matrix, or a matrix of no family here, add neither. Chroma is
        left-sited, as MPEG-2, H.264, HEVC and VP9 decoders assume."""
        family = None
        if not {"colorspace", "color_primaries", "color_trc"} & params.keys():
            family = "bt709" if high_definition(width, height) else "smpte170m"
        elif "colorspace" in params:
            family = {
                "bt709": "bt709",
                "smpte170m": "smpte170m",
                "bt470bg": "smpte170m",
                "bt2020nc": "bt2020",
                "bt2020_ncl": "bt2020",
                "bt2020c": "bt2020",
                "bt2020_cl": "bt2020",
            }.get(str(params["colorspace"]))
        if family is not None:
            primaries = "bt470bg" if family == "smpte170m" and height == 576 else family
            params.setdefault("colorspace", family)
            params.setdefault("color_primaries", primaries)
            params.setdefault("color_trc", "bt709" if family == "bt2020" else family)
        params.setdefault("color_range", "tv")
        params.setdefault("chroma_sample_location", "left")

    @staticmethod
    def _append_conversion(params: dict[str, Any]) -> None:
        """The scale filter to the final tags: scale's names for the matrices FFmpeg can
        tag (another tag converts as FFmpeg's default), the range and the chroma
        positions."""
        matrix, colour_range = (
            swscale_matrix(str(params.get("colorspace", ""))),
            str(params["color_range"]),
        )
        location = str(params.get("chroma_sample_location", ""))
        positions = {loc.value: pos for loc, pos in SWSCALE_CHROMA_POSITION.items()}
        scale = "scale="
        if matrix is not None:
            scale += f"out_color_matrix={matrix}:"
        if colour_range in ("tv", "mpeg", "pc", "jpeg"):
            scale += f"out_range={colour_range}:"
        if location in positions:
            scale += f"out_h_chr_pos={positions[location][0]}:"
            scale += f"out_v_chr_pos={positions[location][1]}:"
        _append_filter(params, scale + "flags=accurate_rnd+full_chroma_int")

    def _check_pixel_format(self, width: int, height: int) -> None:
        """Refuses a pixel format or frame size the encoder cannot take, and warns about
        4:4:4, which many hardware players cannot play, and about a -pix_fmt Planes mode
        ignores."""
        if "pix_fmt" not in self.output_params:
            return
        params = dict(self.output_params)
        given = str(params["pix_fmt"])
        self.colour_options(params, width, height)
        fmt = str(params["pix_fmt"])
        if self.coding is not None and given not in ("yuv420p", fmt):
            logger.warning(
                "Save Video writes the planes as %s, not the -pix_fmt %s given.",
                fmt,
                given,
            )
        encoder = next(
            (e for e in VideoEncoder if e.value == params.get("vcodec")), None
        )
        if encoder is VideoEncoder.AV1 and min(width, height) < 16:
            raise ValueError(
                f"The AV1 encoder needs frames of at least 16x16, not {width}x{height}:"
                " SVT-AV1 can crash FFmpeg on smaller ones. Resize the frames or choose"
                " another encoder."
            )
        if encoder is None or not fmt.startswith(("yuv4", "gbrp")):
            return
        if fmt not in encoder.pixel_formats:
            raise ValueError(
                f"The {encoder.value} encoder cannot write {fmt}; it writes"
                f" {', '.join(encoder.pixel_formats)}. Choose another Bit Depth or"
                " encoder (FFV1 writes every layout up to 16 bits)."
            )
        if encoder is VideoEncoder.PRORES:
            if fmt.startswith("yuv444") != _prores_444(params):
                raise ValueError(
                    f"The ProRes {params['profile:v']} profile cannot hold {fmt}: 4444 and"
                    " 4444 XQ hold 4:4:4 frames, the others 4:2:2."
                )
            if fmt.startswith("yuv422") and width % 2:
                raise ValueError(
                    f"ProRes 4:2:2 cannot keep an odd width ({width}): the encoder damages"
                    " the last column's chroma, without an error. Make the width even, or"
                    " save 4:4:4 with a 4444 profile."
                )
            if str(params.get("color_range")) in ("pc", "jpeg"):
                raise ValueError(
                    "ProRes is limited range only, and FFmpeg would save full-range codes"
                    " tagged limited. Choose Range Limited, or save full-range planes"
                    " with another encoder."
                )
        settings = self.settings
        if (
            (encoder is VideoEncoder.PRORES or encoder.nvenc)
            and settings is not None
            and settings.colour is not None
            and settings.colour.hdr is not None
        ):
            logger.warning(
                "%s gets its colour tags, without the HDR10 mastering display and light"
                " levels: %s can only take them from a decoded video's frames.",
                self.save_path,
                encoder.value,
            )
        if fmt.startswith("yuv444") and encoder not in (
            VideoEncoder.FFV1,
            VideoEncoder.PRORES,
        ):
            logger.warning(
                "%s is 4:4:4, which many hardware players cannot play.", self.save_path
            )


def _prores_444(params: dict[str, Any]) -> bool:
    """Whether the ProRes profile in FFmpeg's options is one of 4:4:4 frames."""
    return str(params["profile:v"]).startswith("4444")


def _svt_mastering_display(display: str) -> str:
    """A mastering display as x265 writes it (HdrInfo: chromaticities in 1/50000 and
    luminance in 1/10000 cd/m2) as SVT-AV1 reads it, chromaticities in units of 1 and
    luminance in cd/m2."""
    return re.sub(
        r"(G|B|R|WP|L)\((\d+),(\d+)\)",
        lambda m: "{}({:.5f},{:.5f})".format(
            m[1],
            *(int(m[i]) / (10000 if m[1] == "L" else 50000) for i in (2, 3)),
        ),
        display,
    )


def _append_filter(params: dict[str, Any], chain: str) -> None:
    """The user's -vf (or -filter:v, or -filter) runs first, then `chain`: FFmpeg keeps
    only the last of several, so a -filter left beside it would be dropped."""
    filters = [params.pop(key) for key in ("vf", "filter:v", "filter") if key in params]
    params["vf"] = ",".join([*filters, chain])


def _last_duration(
    times: FrameTimes, last: int, end: int, from_start: bool = False
) -> str:
    """A bitstream filter that gives the frame that starts at `last` (the last one) its own
    duration, to `end`, where FFmpeg would repeat the step before it: a still at the end
    keeps its length. The packet whose time is past half a tick before `last` is that
    frame; -bsf:v splits at every comma, so the condition is (1 + sgn(time - that)) / 2.
    PTS and DTS are named: setts' default for both, TS, moved the frames after a still by
    its length where the encoder codes B-frames. `from_start`: times from the first
    packet's (a finished file's stream copy, whose first frame an edit list may delay)."""
    after = float((last - Fraction(1, 2)) * times.time_base)
    duration = float((end - last) * times.time_base)
    time = "(PTS-STARTPTS)*TB" if from_start else "PTS*TB"
    return (
        f"setts=pts=PTS:dts=DTS:duration=DURATION+(1+sgn({time}-"
        f"{after!r}))/2*(round({duration!r}/TB)-DURATION)"
    )


def _append_bsf(params: dict[str, Any], bsf: str) -> None:
    """`bsf` after the bitstream filters already set: a second -bsf:v would replace them.
    A user's -bsf without a stream (the encode pass has only the video) joins them, so
    one option holds the chain."""
    chain = [str(params.pop(key)) for key in ("bsf", "bsf:v") if key in params]
    params["bsf:v"] = ",".join(filter(None, (*chain, bsf)))


def _append_frame_tags(params: dict[str, Any]) -> None:
    """The matrix, primaries and transfer tags also on the frames (setparams), last in
    the chain. FFmpeg 7 and later take the tags from the frames: they drop
    -color_primaries and -color_trc, which a filter or raw input leaves unset, and
    convert again to a -colorspace the frames do not carry (scale's BT.601 frames carry
    bt470bg), which loses the chroma siting. FFmpeg 5.1.2 takes the options. Only the
    names Save Video's own tags use, which setparams takes from FFmpeg 5.1 on."""
    names = {
        "colorspace": {m.value for m in Matrix if m is not Matrix.AUTO},
        "color_primaries": {p.value for p in Primaries if p is not Primaries.AUTO},
        "color_trc": {t.value for t in Transfer if t is not Transfer.AUTO},
    }
    tags = [
        f"{key}={params[key]}"
        for key, values in names.items()
        if str(params.get(key)) in values
    ]
    if tags:
        _append_filter(params, "setparams=" + ":".join(tags))


def _nvenc_siting(params: dict[str, Any]) -> None:
    """NVENC writes no chroma siting into its stream, so only Matroska's and WebM's own tag
    would hold -chroma_sample_location: players of an MP4, MOV or AVI would assume left
    (H.264, H.265) or nothing (AV1). The encoder's metadata bitstream filter writes it. A
    user's -bsf wins; AV1 has no way to say centre."""
    location = str(params.get("chroma_sample_location"))
    # Save Video's own last-frame duration (_last_duration, first in the chain) is no
    # user's filter.
    if any(
        key.startswith("bsf") and not str(value).startswith("setts=pts=PTS:dts=DTS:")
        for key, value in params.items()
    ):
        return
    if params.get("vcodec") in ("h264_nvenc", "hevc_nvenc") and location != "left":
        kind = {"center": 1, "topleft": 2, "top": 3, "bottomleft": 4, "bottom": 5}.get(
            location
        )
        if kind is not None:
            codec = str(params["vcodec"]).split("_")[0]
            _append_bsf(params, f"{codec}_metadata=chroma_sample_loc_type={kind}")
    elif params.get("vcodec") == "av1_nvenc":
        position = {"left": "vertical", "topleft": "colocated"}.get(location)
        if position is not None:
            _append_bsf(params, f"av1_metadata=chroma_sample_position={position}")


@dataclass
class VideoCollector(Collector[tuple[np.ndarray | None, ...], None]):
    """Save Video's collector; its commit phase writes prepared frames to `writer`."""

    writer: Writer


class FrameCollector(Collector[tuple[np.ndarray | None, ...], None]):
    """Save Video's collector in a run of one chosen frame (frame_collector)."""


# The pictures the one-frame runs' Save Video nodes claim, until their chain ends: by
# the picture's path without the container, the claims' containers, one per node.
_PICTURE_CLAIMS: dict[str, list[VideoFormat]] = {}
_PICTURE_LOCK = threading.Lock()


def frame_collector(
    node_context: NodeContext,
    items: tuple[int, ...],
    save_dir: Path,
    video_name: str,
    simplicity: Simplicity,
    container: VideoFormat,
    encoder: VideoEncoder,
    preset: str | int,
    crf: int,
    additional_parameters: str | None,
    simple_video_format: SimpleVideoFormat,
    quality: int,
    fps: float,
    audio: object | None,
    audio_settings: AudioSettings,
    settings: WriteSettings,
) -> FrameCollector:
    """Save Video in a run of one chosen frame (Load Video's "Run this frame", or
    Start = End): `items`, the frame numbers of the videos that feed the node (one, or
    several distinct ones, ascending). The frame goes to `<video name>_f000123.png`
    (`<video name>_f000005_f000123.png` for several numbers)
    next to where the video would go, as the video would hold it (Writer.save_frame).
    When another node of the run claims that picture for another container (film.mkv
    and film.mp4), each names its container: `<video name>_mkv_f000123.png`; the name
    is chosen at the first frame, once the loop's collectors are all made.
    FFmpeg never starts, the video's file is never touched and the audio is left out.
    Settings the video would refuse raise as they would for the video (its folder, the
    Additional parameters, then its first frame). A second frame is an error: the loop
    runs one item."""
    if simplicity is Simplicity.SIMPLE:
        container, encoder, simple_preset, crf = get_simple_format(
            simple_video_format, quality
        )
        preset = simple_preset.value
    video = (save_dir / f"{video_name}.{container.ext}").resolve()
    video.parent.mkdir(parents=True, exist_ok=True)
    params, global_params = graph().video_output_options(
        globals(),
        str(video),
        container,
        encoder,
        preset,
        crf,
        fps,
        simplicity,
        additional_parameters,
    )
    chosen = (
        f"the one chosen frame {items[0]}"
        if len(items) == 1
        else f"the chosen frames {', '.join(map(str, items))}"
    )
    if audio is not None and container is not VideoFormat.GIF:
        logger.info(
            "Save Video saves %s as %s PNG, without the audio.",
            chosen,
            "a" if len(items) == 1 else "one",
        )
    writer = Writer(
        container=container,
        encoder=encoder,
        fps=fps,
        audio=None,
        audio_settings=audio_settings,
        save_path=str(video),
        output_params=params,
        global_params=global_params,
        # Never started (only its checks run), so FFmpeg's paths are never used.
        ffmpeg_env=FFMpegEnv.from_env(),
        target=None,
        settings=settings,
    )
    numbers = "".join(f"_f{item:06d}" for item in items)
    claim = os.path.normcase(str((save_dir / f"{video_name}{numbers}").resolve()))
    with _PICTURE_LOCK:
        _PICTURE_CLAIMS.setdefault(claim, []).append(container)

    def release() -> None:
        with _PICTURE_LOCK:
            claims = _PICTURE_CLAIMS[claim]
            claims.remove(container)
            if not claims:
                del _PICTURE_CLAIMS[claim]

    node_context.add_cleanup(release)
    frames = 0

    def iterate(frame: object) -> None:
        nonlocal frames
        frames += 1
        if frames > 1:
            raise RuntimeError(
                f"Save Video got a second frame in a run of {chosen}:"
                " the loop's generator gave more than its one item."
            )
        with _PICTURE_LOCK:
            shared = len(set(_PICTURE_CLAIMS[claim])) > 1
        tag = f"_{container.ext}" if shared else ""
        writer.save_frame(
            frame, (save_dir / f"{video_name}{tag}{numbers}.png").resolve()
        )

    return FrameCollector(on_iterate=iterate, on_complete=lambda: None)


@video_frames_group.register(
    schema_id="chainner:image:save_video",
    name="Save Video",
    description=[
        "Combines an iterable sequence into a video, which it saves to a file.",
        "Uses FFMPEG to write video files.",
        "When a run ends early (an error or Stop), the frames rendered so far are kept as a video; it never replaces an earlier file, which it is saved beside instead.",
        "This iterator is much slower than just using FFMPEG directly, so if you are doing a simple conversion, just use FFMPEG outside chaiNNer instead.",
    ],
    icon="MdVideoCameraBack",
    inputs=[
        if_enum_group(19, VideoInputMode.RGB)(
            required()(ImageInput("Image Sequence", channels=3).make_optional())
        ),
        DirectoryInput(must_exist=False, full_path=True),
        RelativePathInput("Video Name"),
        EnumInput(
            VideoInputMode,
            "Input Mode",
            default=VideoInputMode.RGB,
            option_labels={VideoInputMode.RGB: "RGB", VideoInputMode.PLANES: "Planes"},
            preferred_style="tabs",
        )
        .with_id(19)
        .with_docs(
            "RGB saves RGB images. Planes saves Y, U and V planes (Load Video's Planes"
            " mode) as they are, at the bit depth chosen below: equal sizes are 4:4:4,"
            " U and V of half Y's width 4:2:2, of half its width and height 4:2:0."
        ),
        if_enum_group(19, VideoInputMode.PLANES)(
            required()(
                ImageInput("Y", channels=1).make_optional().with_id(20),
                ImageInput("U", channels=1).make_optional().with_id(21),
                ImageInput("V", channels=1).make_optional().with_id(22),
            )
        ),
        EnumInput(Simplicity, default=Simplicity.SIMPLE, preferred_style="tabs")
        .with_id(16)
        .with_docs(
            "Simple mode offers a more user-friendly interface, while advanced mode allows for more customization of the underlying FFMPEG options."
        ),
        if_enum_group(16, Simplicity.ADVANCED)(
            EnumInput(
                VideoFormat,
                label="Format",
                label_style="inline",
                option_labels={
                    VideoFormat.MKV: "mkv",
                    VideoFormat.MP4: "mp4",
                    VideoFormat.MOV: "mov",
                    VideoFormat.WEBM: "WebM",
                    VideoFormat.AVI: "avi",
                    VideoFormat.GIF: "GIF",
                },
            ).with_id(4),
            EnumInput(
                VideoEncoder,
                label="Encoder",
                label_style="inline",
                option_labels={
                    VideoEncoder.H264: "H.264 (AVC)",
                    VideoEncoder.H265: "H.265 (HEVC)",
                    VideoEncoder.VP9: "VP9",
                    VideoEncoder.FFV1: "FFV1",
                    VideoEncoder.AV1: "SVT-AV1",
                    VideoEncoder.PRORES: "ProRes",
                    VideoEncoder.H264_NVENC: "H.264 (NVENC)",
                    VideoEncoder.H265_NVENC: "H.265 (NVENC)",
                    VideoEncoder.AV1_NVENC: "AV1 (NVENC)",
                },
                conditions={
                    VideoEncoder.H264: Condition.enum(4, VideoEncoder.H264.formats),
                    VideoEncoder.H265: Condition.enum(4, VideoEncoder.H265.formats),
                    VideoEncoder.VP9: Condition.enum(4, VideoEncoder.VP9.formats),
                    VideoEncoder.FFV1: Condition.enum(4, VideoEncoder.FFV1.formats),
                    VideoEncoder.AV1: Condition.enum(4, VideoEncoder.AV1.formats),
                    VideoEncoder.PRORES: Condition.enum(4, VideoEncoder.PRORES.formats),
                    VideoEncoder.H264_NVENC: Condition.const(nvidia.is_available)
                    & Condition.enum(4, VideoEncoder.H264_NVENC.formats),
                    VideoEncoder.H265_NVENC: Condition.const(nvidia.is_available)
                    & Condition.enum(4, VideoEncoder.H265_NVENC.formats),
                    VideoEncoder.AV1_NVENC: Condition.const(nvidia.is_available)
                    & Condition.enum(4, VideoEncoder.AV1_NVENC.formats),
                },
            )
            .with_id(3)
            .wrap_with_conditional_group(),
            if_enum_group(3, (VideoEncoder.H264, VideoEncoder.H265))(
                EnumInput(
                    VideoPreset,
                    label="Preset",
                    label_style="inline",
                    default=VideoPreset.MEDIUM,
                )
                .with_docs(
                    "For more information on presets, see [here](https://trac.ffmpeg.org/wiki/Encode/H.264#Preset)."
                )
                .with_id(8),
            ),
            if_enum_group(3, (VideoEncoder.H264, VideoEncoder.H265, VideoEncoder.VP9))(
                SliderInput(
                    "CRF",
                    min=0,
                    max=51,
                    default=23,
                    ends=("Best", "Worst"),
                )
                .with_docs(
                    "For more information on CRF, see [here](https://trac.ffmpeg.org/wiki/Encode/H.264#crf)."
                )
                .with_id(9),
            ),
            if_enum_group(3, VideoEncoder.AV1)(
                SliderInput(
                    "Preset",
                    min=0,
                    max=11,
                    default=8,
                    ends=("Slowest", "Fastest"),
                )
                .with_docs(
                    "SVT-AV1's preset: lower is smaller and much slower. From 10 on it is"
                    " meant for automated work and may show artifacts. Frames must be at"
                    " least 16x16."
                )
                .with_id(31),
                SliderInput(
                    "CRF",
                    min=1,
                    max=63,
                    default=35,
                    ends=("Best", "Worst"),
                )
                .with_docs(
                    "SVT-AV1's constant rate factor. It is not lossless at any value."
                )
                .with_id(32),
            ),
            if_enum_group(3, VideoEncoder.PRORES)(
                EnumInput(
                    ProResProfile,
                    label="Profile",
                    label_style="inline",
                    default=ProResProfile.HQ,
                    option_labels={
                        ProResProfile.PROXY: "422 Proxy",
                        ProResProfile.LT: "422 LT",
                        ProResProfile.STANDARD: "422",
                        ProResProfile.HQ: "422 HQ",
                        ProResProfile.P4444: "4444",
                        ProResProfile.P4444_XQ: "4444 XQ",
                    },
                )
                .with_docs(
                    "The profile sets the bitrate and, for 4444 and 4444 XQ, 4:4:4 chroma"
                    " instead of 4:2:2, which needs an even width. ProRes is always 10-bit"
                    " and limited range here."
                )
                .with_id(33),
            ),
            if_enum_group(
                3,
                (
                    VideoEncoder.H264_NVENC,
                    VideoEncoder.H265_NVENC,
                    VideoEncoder.AV1_NVENC,
                ),
            )(
                EnumInput(
                    NvencPreset,
                    label="Preset",
                    label_style="inline",
                    default=NvencPreset.P4,
                    option_labels={
                        NvencPreset.P1: "P1 (fastest)",
                        NvencPreset.P2: "P2",
                        NvencPreset.P3: "P3",
                        NvencPreset.P4: "P4",
                        NvencPreset.P5: "P5",
                        NvencPreset.P6: "P6",
                        NvencPreset.P7: "P7 (best)",
                    },
                )
                .with_docs(
                    "NVENC encodes on an NVIDIA GPU, and fails with the GPU's reason if it"
                    " lacks the codec, bit depth or chroma layout (AV1 needs an RTX 40 or"
                    " newer; frames must be at least about 145x49 and of even size)."
                )
                .with_id(34),
            ),
            if_enum_group(3, (VideoEncoder.H264_NVENC, VideoEncoder.H265_NVENC))(
                SliderInput("CQ", min=1, max=51, default=23, ends=("Best", "Worst"))
                .with_docs("NVENC's constant quality level.")
                .with_id(35),
            ),
            if_enum_group(3, VideoEncoder.AV1_NVENC)(
                SliderInput("CQ", min=1, max=63, default=30, ends=("Best", "Worst"))
                .with_docs("NVENC's constant quality level.")
                .with_id(36),
            ),
            TextInput(
                "Additional parameters",
                multiline=True,
                allow_empty_string=True,
                has_handle=False,
            )
            .make_optional()
            .with_docs(
                "Allow adding extra FFmpeg parameters the same way you would in CLI. [Link to FFmpeg documentation](https://ffmpeg.org/documentation.html).",
                hint=True,
            )
            .with_id(13),
        ),
        if_enum_group(16, Simplicity.SIMPLE)(
            EnumInput(
                SimpleVideoFormat,
                label="Video Format",
                option_labels={
                    SimpleVideoFormat.MP4_H264: "MP4 (H.264/AVC)",
                    SimpleVideoFormat.MP4_H265: "MP4 (H.265/HEVC)",
                    SimpleVideoFormat.WEBM: "WebM",
                    SimpleVideoFormat.GIF: "GIF",
                },
            ).with_id(17),
            if_group(~Condition.enum(17, SimpleVideoFormat.GIF))(
                SliderInput("Quality", min=0, max=100, default=75).with_id(18),
            ),
        ),
        NumberInput(
            "FPS", default=30, min=1, step=1, precision=4, keeps_frame_times=True
        )
        .with_id(14)
        .with_docs(
            "Load Video's FPS of a video with a variable frame rate also carries when each"
            " frame is shown: the video keeps those times (AVI, which cannot, is written at"
            " the average rate). A typed number is a constant rate."
        ),
        if_group(~Condition.enum(4, VideoFormat.GIF))(
            AudioStreamInput().make_optional().with_id(15).suggest(),
            if_group(Condition.type(15, "AudioStream"))(
                EnumInput(
                    AudioSettings,
                    label="Audio",
                    default=AudioSettings.AUTO,
                    conditions={
                        AudioSettings.COPY: ~Condition.enum(4, VideoFormat.WEBM)
                    },
                    label_style="inline",
                )
                .with_docs(
                    "The first audio stream can be discarded, copied or transcoded at 320 kb/s."
                    " Some audio formats are not supported by selected container, thus copying the audio may fail."
                    " Some players may not output the audio stream if its format is not supported."
                    " If it isn't working for you, verify compatibility or use FFMPEG to mux the audio externally."
                )
                .with_id(10)
            ),
        ),
        ColourInfoInput()
        .make_optional()
        .with_id(23)
        .with_docs(
            "The source's colour information (Load Video's Colour Info): the colour"
            " tags, the bit depth for Auto and the source's plane sizes for the chroma"
            " siting correction."
        ),
        *colour_override_inputs(24),
        EnumInput(
            BitDepth,
            "Bit Depth",
            default=BitDepth.AUTO,
            option_labels={
                BitDepth.AUTO: "Auto",
                BitDepth.BITS_8: "8-bit",
                BitDepth.BITS_10: "10-bit",
                BitDepth.BITS_12: "12-bit",
                BitDepth.BITS_16: "16-bit",
            },
        )
        .with_id(29)
        .with_docs(
            "Auto writes the Colour Info's bit depth, rounded up to one the encoder"
            " writes (FFV1: 8, 9, 10, 12, 14 or 16 bits), at most 8 bits for H.264 and 10"
            " for H.265, VP9 and AV1 (what players commonly decode), and 8 bits without"
            " Colour Info. ProRes is always 10-bit, NVENC and AV1 at most 10. 16-bit needs"
            " FFV1."
        ),
        if_enum_group(19, VideoInputMode.PLANES)(
            EnumInput(
                SitingCorrection,
                "Chroma Siting Correction",
                default=SitingCorrection.AUTO,
            )
            .with_id(30)
            .with_docs(
                "Planes resized on their own (an upscale) keep the source's chroma"
                " positions only for centre-sited chroma. Auto moves U and V to where"
                " the saved chroma siting places them when the Colour Info says the"
                " source's chroma was not centre-sited and the chroma grew; On always"
                " realigns by the Colour Info's plane sizes, Off never."
            ),
        ),
    ],
    iterator_inputs=IteratorInputInfo(inputs=[0, 20, 21, 22]),
    outputs=[],
    key_info=KeyInfo.enum(4),
    kind="collector",
    side_effects=True,
    node_context=True,
)
def save_video_node(
    node_context: NodeContext,
    _: None,
    save_dir: Path,
    video_name: str,
    mode: VideoInputMode,
    _y: None,
    _u: None,
    _v: None,
    simplicity: Simplicity,
    container: VideoFormat,
    encoder: VideoEncoder,
    video_preset: VideoPreset,
    crf: int,
    av1_preset: int,
    av1_crf: int,
    prores_profile: ProResProfile,
    nvenc_preset: NvencPreset,
    nvenc_cq: int,
    av1_nvenc_cq: int,
    additional_parameters: str | None,
    simple_video_format: SimpleVideoFormat,
    quality: int,
    fps: float,
    audio: Any,
    audio_settings: AudioSettings,
    colour_info: ColourInfo | None,
    matrix: Matrix,
    transfer: Transfer,
    primaries: Primaries,
    range_: Range,
    chroma_location: ChromaLocation,
    bit_depth: BitDepth,
    siting_correction: SitingCorrection,
) -> Collector[tuple[np.ndarray | None, ...], None]:
    settings = WriteSettings(
        mode,
        colour_info,
        (matrix, transfer, primaries, range_, chroma_location),
        bit_depth,
        siting_correction,
    )
    if (
        simplicity is Simplicity.ADVANCED
        and encoder.nvenc
        and encoder in container.encoders
        and not nvidia.is_available
    ):
        raise ValueError(
            f"The {encoder.value} encoder needs an NVIDIA GPU, and this computer has none."
            " Choose a software encoder (H.264, H.265, VP9, AV1, FFV1 or ProRes)."
        )
    # FFmpeg's values for the encoder's own inputs: its preset or profile, and its quality.
    preset, level = {
        VideoEncoder.AV1: (av1_preset, av1_crf),
        VideoEncoder.PRORES: (prores_profile.value, 0),
        VideoEncoder.H264_NVENC: (nvenc_preset.value, nvenc_cq),
        VideoEncoder.H265_NVENC: (nvenc_preset.value, nvenc_cq),
        VideoEncoder.AV1_NVENC: (nvenc_preset.value, av1_nvenc_cq),
    }.get(encoder, (video_preset.value, crf))
    chosen = node_context.chosen_items
    if chosen is not None:
        return frame_collector(
            node_context,
            chosen,
            save_dir,
            video_name,
            simplicity,
            container,
            encoder,
            preset,
            level,
            additional_parameters,
            simple_video_format,
            quality,
            fps,
            audio,
            audio_settings,
            settings,
        )
    if (
        simplicity is Simplicity.ADVANCED
        and container is VideoFormat.AVI
        and getattr(fps, "times", None) is not None
    ):
        node_context.warn(
            "AVI cannot keep the times of a video with a variable frame rate, so Save Video"
            f" writes its frames at the average rate of {fps:g} FPS; choose MKV or MP4 to"
            " keep them."
        )
    if (
        audio is not None
        and getattr(audio, "variable_rate", False)
        and getattr(fps, "times", None) is None
        and not (simplicity is Simplicity.ADVANCED and container is VideoFormat.GIF)
    ):
        node_context.warn(
            "The video's frame rate varies, so at a fixed FPS its audio drifts out of"
            " sync; connect Load Video's FPS to FPS, or set Load Video's Variable Frame"
            " Rate to Make constant."
        )
    collector = graph().video_save(
        globals(),
        node_context,
        _,
        save_dir,
        video_name,
        simplicity,
        container,
        encoder,
        preset,
        level,
        additional_parameters,
        simple_video_format,
        quality,
        fps,
        audio,
        audio_settings,
        settings,
    )
    collector.writer.context = weakref.ref(node_context)
    return collector


def prepare_video_frame(
    collector: VideoCollector | FrameCollector, inputs: list[np.ndarray | None]
) -> np.ndarray | None:
    """The frame Save Video would pipe for this iteration in RGB mode, in its
    writer's pipe format (fixed by the container and parameters in RGB mode); in Planes
    mode, without an image, or in a run of one chosen frame (its PNG), None: the node
    runs whole."""
    if isinstance(collector, FrameCollector):
        return None
    writer = collector.writer
    settings = writer.settings
    if inputs[0] is None or (
        settings is not None and settings.mode is VideoInputMode.PLANES
    ):
        return None
    return writer.payload(tuple(inputs))


def commit_video_frame(
    collector: VideoCollector, inputs: list[np.ndarray | None], prepared: Prepared
) -> None:
    """Save Video's iteration with its prepared frame as the pipe payload."""
    collector.writer.write_frame(tuple(inputs), prepared)


register_phases("chainner:image:save_video", prepare_video_frame, commit_video_frame)
