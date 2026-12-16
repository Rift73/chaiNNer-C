"""The times of a video's frames. A video with a variable frame rate has no FPS that says
when each frame is shown, so the FPS such a video gives is a FrameRate: its average as a
number, which also carries the frames' times to the input it is connected to. Any
arithmetic on it gives a plain number, a constant rate."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence


@dataclass
class FrameTimes:
    """When each frame is shown: frame i from `starts[i]` to `starts[i + 1]`, the last one
    to `end`, in units of `time_base` seconds. `starts` begins at 0 and strictly
    increases. A source that learns its times while it runs appends a frame's start
    before it gives the frame, and sets `end` and `complete` after the last one. The
    times of a Range of a video's frames begin at the Range's first frame; `whole` is then
    the whole video's, for its seek bar."""

    starts: Sequence[int]
    time_base: Fraction
    end: int | None
    complete: bool = True
    whole: FrameTimes | None = None

    def seconds(self, ticks: int) -> Fraction:
        return ticks * self.time_base


class FrameRate(float):
    """Frames per second, with the frames' `times` when they are not evenly spaced."""

    times: FrameTimes | None = None

    def __new__(cls, rate: float, times: FrameTimes | None = None) -> FrameRate:
        self = super().__new__(cls, rate)
        self.times = times
        return self
