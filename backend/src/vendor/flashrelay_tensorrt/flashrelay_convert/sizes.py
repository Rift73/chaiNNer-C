"""Input sizes: parsing WIDTHxHEIGHT and validating fixed sizes or size ranges."""

from __future__ import annotations

import argparse

ALIGNMENT = 4
RANGE_OPTIONS = ("--min", "--opt", "--max")
MIN_SIDE = 32  # 16x16 PU2 token grid minimum


def parse_size(text: str) -> tuple[int, int]:
    """Parse WIDTHxHEIGHT into (height, width), both multiples of ALIGNMENT >= MIN_SIDE."""
    parts = text.lower().split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a size: write WIDTHxHEIGHT, e.g. 576x576 or 960x540"
        )
    width, height = (int(part) for part in parts)
    for name, value in (("width", width), ("height", height)):
        if value < MIN_SIDE or value % ALIGNMENT:
            raise argparse.ArgumentTypeError(
                f"{text}: the {name} {value} must be at least {MIN_SIDE} and a multiple of {ALIGNMENT}"
            )
    return height, width


def size_text(size: tuple[int, int]) -> str:
    height, width = size
    return f"{width}x{height}"


def padded(size: tuple[int, int]) -> tuple[int, int]:
    """Round (height, width) up to multiples of ALIGNMENT (at least MIN_SIDE)."""
    height, width = size
    h = max(MIN_SIDE, -(-height // ALIGNMENT) * ALIGNMENT)
    w = max(MIN_SIDE, -(-width // ALIGNMENT) * ALIGNMENT)
    return h, w


def check_order(profile: tuple[tuple[int, int], ...]) -> None:
    """Validate --min <= --opt <= --max in both width and height."""
    for axis, name in ((1, "width"), (0, "height")):
        for (low_opt, low), (high_opt, high) in zip(
            zip(RANGE_OPTIONS, profile), zip(RANGE_OPTIONS[1:], profile[1:])
        ):
            if low[axis] > high[axis]:
                raise ValueError(
                    f"the {name} of {low_opt} {size_text(low)} is larger than the "
                    f"{name} of {high_opt} {size_text(high)}: the range needs "
                    "--min <= --opt <= --max in width and in height"
                )


def check_indexing(option: str, size: tuple[int, int]) -> None:
    """Verify tensor indexing (< 2^31) and CUDA grid Y/Z launch bounds (<= 65535)."""
    height, width = size
    elements = (height // 2) * (width // 2) * 448
    if elements >= 2**31:
        raise ValueError(
            f"{option} {size_text(size)} is too large for FlashRelay's 32-bit kernel indexing: "
            f"({width // 2} x {height // 2} x 448 = {elements} >= 2^31); choose a smaller {option}"
        )
    max_axis_grid = 65535
    if (width // 2 + 1) // 2 > max_axis_grid or (height // 2 + 1) // 2 > max_axis_grid:
        raise ValueError(
            f"{option} {size_text(size)} exceeds CUDA grid launch limits (max side {max_axis_grid * 4} px); "
            f"choose a smaller {option}"
        )
