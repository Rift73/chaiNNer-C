from __future__ import annotations

import itertools
import os
import weakref
from typing import Union

import numpy as np

import navi
from api import BaseOutput, BroadcastData

from ...impl.color.color import Color
from ...impl.frame_times import FrameRate, FrameTimes
from ...utils.format import format_color_with_channels
from ...utils.seed import Seed


class NumberOutput(BaseOutput[Union[int, float]]):
    def __init__(
        self,
        label: str,
        output_type: navi.ExpressionJson = "number",
    ):
        super().__init__(
            navi.intersect_with_error("number", output_type),
            label,
            associated_type=Union[int, float],
        )

    def get_broadcast_data(self, value: int | float) -> BroadcastData | None:
        # A video's FPS with the frames' times: the seek bar, which covers the whole video
        # also for a Range, shows when each frame starts.
        if isinstance(value, FrameRate) and value.times is not None:
            times = value.times.whole or value.times
            if times.complete:
                key, steps = _frame_ms_steps(times)
                return {"frameTimes": key, "frameMs": steps}
        return None

    def get_broadcast_type(self, value: int | float):
        return navi.literal(value)

    def enforce(self, value: object) -> int | float:
        assert isinstance(value, (int, float))
        return value


# The key and steps of each FrameTimes still alive, by its id(): a generator broadcasts its FPS
# again with every item it gives, and a run sends the steps once, then the key alone
# (process.compute_broadcast). An entry goes when its times are freed, before the id can be
# reused; the keys of another backend process never match.
_frame_ms: dict[int, tuple[weakref.ref[FrameTimes], str, str]] = {}
_frame_ms_process = os.urandom(4).hex()
_frame_ms_keys = itertools.count(1)


def _frame_ms_steps(times: FrameTimes) -> tuple[str, str]:
    """The times' key and the milliseconds from each frame's start to the next one's, of the
    starts rounded to whole milliseconds: one step per frame after the first, joined by
    commas, a run of k equal steps d written `d*k`."""
    known = _frame_ms.get(id(times))
    if known is not None and known[0]() is times:
        return known[1], known[2]
    # A start in milliseconds, rounded half up: (2 * start * p + q) // (2 * q) for
    # time_base * 1000 = p / q.
    scale = times.time_base * 1000
    starts = np.asarray(times.starts, dtype=np.int64)
    ms = (2 * scale.numerator * starts + scale.denominator) // (2 * scale.denominator)
    steps = np.diff(ms)
    run_starts = np.flatnonzero(np.diff(steps)) + 1
    run_starts = np.concatenate(([0], run_starts)) if len(steps) else run_starts
    run_lengths = np.diff(np.concatenate((run_starts, [len(steps)])))
    run_steps = steps[run_starts].tolist()
    parts = list(map(str, run_steps))
    for run in np.flatnonzero(run_lengths > 1).tolist():
        parts[run] = f"{run_steps[run]}*{run_lengths[run]}"
    encoded = ",".join(parts)
    key = f"{_frame_ms_process}-{next(_frame_ms_keys)}"
    entry = id(times)
    _frame_ms[entry] = (
        weakref.ref(times, lambda _: _frame_ms.pop(entry, None)),
        key,
        encoded,
    )
    return key, encoded


class TextOutput(BaseOutput):
    def __init__(
        self,
        label: str,
        output_type: navi.ExpressionJson = "string",
        has_handle: bool = True,
    ):
        super().__init__(
            navi.intersect_with_error("string", output_type),
            label,
            has_handle=has_handle,
        )

    def get_broadcast_type(self, value: str):
        return navi.literal(value)

    def enforce(self, value: object) -> str:
        assert isinstance(value, str)
        return value


def FileNameOutput(label: str = "Name", of_input: int | None = None):
    output_type = (
        "string"
        if of_input is None
        else f"splitFilePath(Input{of_input}.path).basename"
    )

    return TextOutput(label=label, output_type=output_type)


class SeedOutput(BaseOutput):
    def __init__(self, label: str = "Seed"):
        super().__init__(output_type="Seed", label=label, kind="generic")

    def enforce(self, value: object) -> Seed:
        assert isinstance(value, Seed)
        return value


class ColorOutput(BaseOutput):
    def __init__(
        self,
        label: str = "Color",
        color_type: navi.ExpressionJson = "Color",
        channels: int | None = None,
    ):
        super().__init__(
            output_type=navi.intersect_with_error(
                color_type, navi.Color(channels=channels)
            ),
            label=label,
            kind="generic",
        )

        self.channels = channels

    def enforce(self, value: object) -> Color:
        assert isinstance(value, Color)

        if self.channels is not None and value.channels != self.channels:
            expected = format_color_with_channels([self.channels])
            actual = format_color_with_channels([value.channels])
            raise ValueError(
                f"The output {self.label} was supposed to return {expected} but actually returned {actual}."
                f" This is a bug in the implementation of the node."
                f" Please report this bug."
            )

        return value


class BoolOutput(BaseOutput):
    def __init__(
        self,
        label: str = "Logical",
        *,
        output_type: navi.ExpressionJson = "bool",
    ):
        super().__init__(
            output_type=navi.intersect_with_error("bool", output_type),
            label=label,
            kind="generic",
        )


class AudioStreamOutput(BaseOutput):
    def __init__(self, label: str = "Audio Stream"):
        super().__init__(
            output_type="AudioStream",
            label=label,
            kind="generic",
        )


class ImageMetadataOutput(BaseOutput):
    def __init__(self, label: str = "Metadata"):
        super().__init__(
            output_type="ImageMetadata",
            label=label,
            kind="generic",
        )
        self.with_docs(
            "The file's colour profile, EXIF and DPI, for Save Image to write. Save Image reads them from the file as it writes: if the chain overwrites this file before that, it writes what the file holds by then. With Convert To sRGB on they are read at load."
        )


class AnyOutput(BaseOutput):
    def __init__(self, label: str = "Any", output_type: navi.ExpressionJson = "Any"):
        super().__init__(
            output_type=output_type,
            label=label,
            kind="generic",
        )

    def enforce(self, value: object) -> object:
        return value


class ColourInfoOutput(BaseOutput):
    """A video's colour information (nodes.impl.colour_info.ColourInfo)."""

    def __init__(self, label: str = "Colour Info"):
        super().__init__(output_type="ColourInfo", label=label, kind="generic")
