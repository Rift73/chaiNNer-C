"""A process's first VOSR restoration through a session of compiled stages: the GPU kernels
of its small steps are readied while its engines load.

The GPU driver readies each kernel the first time a process uses it. The steps run in the
capture turn (capture_lock): a synchronization or a kernel of theirs inside another
thread's CUDA graph capture would end it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from torch.nn import functional

from .. import background_work
from ..gpu_setup import capture_lock
from .vosr2_trt_pipeline import FullSession
from .vosr2_trt_restore import gpu_colour

_readied: set[torch.device] = set()
_SIZE = 32


def ready_small_steps(device: torch.device) -> None:
    """Once per device, on a thread, for a run that uses a FullSession's steps."""
    if device.type == "cuda" and device not in _readied:
        _readied.add(device)
        background_work.start("VOSR GPU warm-up", lambda: _ready(device))


@torch.inference_mode()
def _ready(device: torch.device) -> None:
    with capture_lock:
        image = np.full((_SIZE, _SIZE, 3), 0.5, np.float32)
        tensor = torch.from_numpy(image).to(device).permute(2, 0, 1)[None]
        constants: dict[str, torch.Tensor] = {}

        def constant(key: str, value: torch.Tensor) -> torch.Tensor:
            return constants.setdefault(key, value.to(device))

        gpu_colour(
            cast(
                FullSession,
                SimpleNamespace(device=device, constants=constants, constant=constant),
            ),
            tensor * 2 - 1,
            image,
        )
        conditioning = functional.interpolate(
            tensor, size=(448, 448), mode="bicubic", align_corners=False
        ).clamp_(0, 1)
        torch.isfinite(conditioning).all()
        torch.cuda.synchronize(device)
