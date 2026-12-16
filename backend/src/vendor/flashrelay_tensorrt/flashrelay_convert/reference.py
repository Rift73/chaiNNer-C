"""Self-check reference: run the checkpoint's PyTorch FP32 model on CPU
on a seeded test image and compare against the built TensorRT engine."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import math
import os
from pathlib import Path
import platform

import numpy as np

from .checkpoint import read_state
from .sizes import ALIGNMENT
from .vendor import flashrelay_arch as arch

# Estimated CPU peak memory (GiB) and wall-time for FlashRelay (PU2 trunk @ C=128, 48 blocks).
BASE_GIB = 1.8
TRUNK_GIB = 28.0
OUTPUT_GIB = 0.35
TRUNK_SECONDS = 3.0e-4

# Engine runs FP16 Tensor Core body with FP32 I/O; allow margin for FP16 rounding across sizes.
BASE_MPX = 0.0655
EXPECTED_AT_BASE = 0.0025
EXPECTED_PER_DOUBLING = 0.0010
LIMIT_FACTOR = 4.0
RANGE_SECONDS = 45


def check_input(size: tuple[int, int], seed: int = 0) -> np.ndarray:
    """Seeded [1, 3, H, W] FP32 image in [0, 1] covering flat, stripe, noise, and wave regions."""
    height, width = size
    rng = np.random.default_rng(seed)
    y, x = np.meshgrid(
        np.linspace(0, 1, height, dtype=np.float64),
        np.linspace(0, 1, width, dtype=np.float64),
        indexing="ij",
    )
    channels = []
    for _ in range(3):
        wave = np.zeros_like(x)
        for fy, fx, phase in rng.uniform(0, 4 * np.pi, (4, 3)):
            wave += np.sin(fy * y + fx * x + phase)
        channels.append(0.5 + wave / 8.0)
    image = np.stack(channels)
    top, left = height // 2, width // 2
    image[:, :top, :left] = 0.1
    image[:, :top, left:] = 0.5 + 0.4 * np.sin(np.arange(left, width) * 0.8)
    image[:, top:, :left] = rng.uniform(0.25, 0.75, (3, height - top, left))
    return image[None].astype(np.float32)


def reference_output(
    checkpoint: Path,
    scale: int,
    x: np.ndarray,
    *,
    state_key: str | None,
    slow_gains_folded: bool,
    wn_folded: bool,
    arch_version: int = 1,
) -> np.ndarray:
    """Compute the PyTorch FP32 reference output for `x` on CPU."""
    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    with torch.device("cpu"):
        model = arch.flashrelay(scale=scale, arch_version=arch_version)
    model.eval().requires_grad_(False)
    if slow_gains_folded:
        model.fold_for_export()
    if wn_folded:
        model.fold_weight_norms()
    model.load_state_dict(read_state(checkpoint, state_key)[0], strict=True)
    model.prepare_for_export()
    with torch.inference_mode():
        return model(torch.from_numpy(x)).numpy()


def cost(scale: int, size: tuple[int, int]) -> tuple[float, float]:
    """Estimated peak RAM (GiB) and CPU seconds at `(height, width)`."""
    height, width = size
    trunk = (height // 2) * (width // 2) / 1e6
    output = height * width * scale * scale / 1e6
    memory = BASE_GIB + TRUNK_GIB * trunk + OUTPUT_GIB * output
    seconds = TRUNK_SECONDS * 1e6 * trunk
    return memory, seconds


def free_gib() -> float:
    """Available physical RAM in GiB (Windows & Linux)."""
    if platform.system() == "Windows":
        class _Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("available_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended", ctypes.c_ulonglong),
            ]

        st = _Status()
        st.length = ctypes.sizeof(_Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise ctypes.WinError()
        return st.available / (1 << 30)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1 << 20)
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        return (pages * page_sz) / (1 << 30)
    except Exception:
        return 16.0


def fits(memory: float, free: float) -> bool:
    return memory * 1.25 + 1.0 <= free


def check_size(
    wanted: tuple[int, int],
    smallest: tuple[int, int],
    fit: Callable[[tuple[int, int]], bool],
) -> tuple[int, int] | None:
    height, width = wanted
    # 1. Aspect-preserving height sweep from wanted down to smallest[0].
    for candidate in range(height, smallest[0] - 1, -ALIGNMENT):
        across = round(width * candidate / height / ALIGNMENT) * ALIGNMENT
        size = (candidate, max(smallest[1], min(across, width)))
        if fit(size):
            return size
    # 2. Width sweep at minimum height (handles wide profiles like min=512x512, opt=1920x512).
    for across in range(width, smallest[1] - 1, -ALIGNMENT):
        size = (smallest[0], across)
        if fit(size):
            return size
    # 3. Always try the profile minimum directly before giving up.
    return smallest if fit(smallest) else None


def limit(size: tuple[int, int]) -> float:
    height, width = size
    doublings = max(0.0, math.log2(max(height * width / 1e6, 1e-6) / BASE_MPX))
    return LIMIT_FACTOR * (EXPECTED_AT_BASE + EXPECTED_PER_DOUBLING * doublings)


def relative_l2(output: np.ndarray, reference: np.ndarray) -> float:
    diff = output.astype(np.float64) - reference.astype(np.float64)
    denom = float(np.linalg.norm(reference.astype(np.float64)))
    if denom == 0.0:
        return float(np.linalg.norm(diff))
    return float(np.linalg.norm(diff) / denom)


def psnr_db(output: np.ndarray, reference: np.ndarray) -> float:
    diff = output.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-16:
        return 120.0
    return float(-10.0 * math.log10(mse))
