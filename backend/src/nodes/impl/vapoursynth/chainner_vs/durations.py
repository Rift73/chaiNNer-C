"""Frame durations (_DurationNum, _DurationDen) in a VapourSynth script: set from a
table, and recorded as the frames are rendered."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any


def set_durations(clip: Any, path: str) -> Any:
    """The clip with each frame's duration from `path`: one line per frame, its
    duration in seconds as "numerator denominator"."""
    table = [
        tuple(int(part) for part in line.split())
        for line in Path(path).read_text(encoding="utf-8").splitlines()
    ]
    if len(table) != clip.num_frames:
        raise ValueError(
            f"set_durations: {len(table)} durations for {clip.num_frames} frames."
        )

    def put(n: int, f: Any) -> Any:
        f = f.copy()
        f.props["_DurationNum"], f.props["_DurationDen"] = table[n]
        return f

    return clip.std.ModifyFrame(clip, put)


# The variable that names the file of an evaluation's durations (runner.py's
# DURATIONS_VARIABLE, which the worker sets on the vspipe it reads).
DURATIONS_VARIABLE = "CHAINNER_VS_DURATIONS"


def record_durations(clip: Any, varies: bool) -> Any:
    """The clip; when its rate varies (`varies`, or a clip frame rate of 0), each frame
    it renders appends "n numerator denominator" (0 0 for a frame without a duration),
    before the frame is given, to the file the evaluation's DURATIONS_VARIABLE names:
    one file per evaluation that a reader follows. Frames rendered out of order, by
    several threads or ahead of the reader, append in any order. An evaluation without
    the variable (vsview, Save Script's script) and a clip of a constant rate are
    returned as they are, at no cost."""
    path = os.environ.get(DURATIONS_VARIABLE)
    if not path or (not varies and clip.fps.numerator):
        return clip
    file = open(path, "w", encoding="utf-8")
    lock = threading.Lock()

    def record(n: int, f: Any) -> Any:
        props = f.props
        num = props.get("_DurationNum", 0)
        den = props.get("_DurationDen", 0)
        with lock:
            file.write(f"{n} {num} {den}\n")
            file.flush()
        return f

    return clip.std.ModifyFrame(clip, record)
