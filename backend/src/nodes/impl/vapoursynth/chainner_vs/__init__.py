"""chaiNNer's helpers for the VapourSynth scripts it writes. The scripts import this
package from chaiNNer's backend/src (the prologue's sys.path line), in their own vspipe
or vsview process; chaiNNer's worker never imports it."""

from __future__ import annotations

from typing import Any

from .deinterlace import detelecine
from .denoise import bm3d, degrain_median
from .durations import record_durations, set_durations
from .glsl import glsl_shader, placebo_shader_class
from .grain import poisson_grain
from .images import NotFiniteError, image_clip, save_frame
from .ranges import range_fix
from .resize import scale_by
from .upscale import upscale

__all__ = [
    "NotFiniteError",
    "bm3d",
    "degrain_median",
    "detelecine",
    "glsl_shader",
    "image_clip",
    "poisson_grain",
    "range_fix",
    "record_durations",
    "save_frame",
    "scale_by",
    "set_durations",
    "upscale",
]


def __getattr__(name: str) -> Any:
    # The scale node's PlaceboShader subclasses vs-jetpack's, which only its scripts
    # import.
    if name == "PlaceboShader":
        return placebo_shader_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
