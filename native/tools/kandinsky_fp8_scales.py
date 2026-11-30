"""Measure the Kandinsky ImageSR 2.0 FP8 table of scales that the application ships.

    python native/tools/kandinsky_fp8_scales.py <model folder> <picture> [<picture> ...]
        [--video <file> --frames <n> [<n> ...]] [--memory-gb 28] [--output <table>]

The pictures (and the video's frames, decoded in memory) are cut into tiles as
`kandinsky_sr.upscale_tiles` cuts them at scales 1, 2 and 4; each tile is encoded with
the VAE as the node encodes it, and the transformer runs on it at every creativity row of
its scale under `kandinsky_sr_fp8.capture_scales`. The table goes to
backend/src/nodes/impl/pytorch/kandinsky_sr_fp8_scales.json unless --output names
another file; commit it with the application. Needs an NVIDIA GPU and the real model;
the process's GPU memory is capped at --memory-gb (decimal GB) of the card's total.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from vendor.kandinsky_sr.transformer import KandinskyImageSRTransformer
    from vendor.kandinsky_sr.vae import AutoencoderKL

BACKEND = Path(__file__).resolve().parents[2] / "backend" / "src"
SCALE_FACTORS = (1, 2, 4)
MEMORY_GB = 28.0


def read_picture(path: Path) -> torch.Tensor:
    """An image file as (1, 3, H, W) RGB in [0, 1]; 8 or 16 bits, any path."""
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise ValueError(f"Cannot read the picture {path}.")
    if data.ndim == 2:
        data = cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    if data.shape[2] == 4:
        data = data[:, :, :3]
    scale = 65535.0 if data.dtype == np.uint16 else 255.0
    rgb = np.ascontiguousarray(data[:, :, ::-1]).astype(np.float32) / scale
    return torch.from_numpy(rgb).permute(2, 0, 1)[None]


def read_frames(path: Path, frames: list[int]) -> list[torch.Tensor]:
    """The video's frames numbered `frames` (from 0, in decoding order), decoded in
    memory, each as (1, 3, H, W) RGB in [0, 1]."""
    import av

    wanted = set(frames)
    found: dict[int, torch.Tensor] = {}
    with av.open(str(path)) as container:
        for number, frame in enumerate(container.decode(video=0)):
            if number in wanted:
                rgb = frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0
                found[number] = torch.from_numpy(rgb).permute(2, 0, 1)[None]
            if len(found) == len(wanted):
                break
    missing = sorted(wanted - found.keys())
    if missing:
        raise ValueError(f"{path} has no frames {missing}.")
    return [found[number] for number in frames]


def picture_tiles(
    picture: torch.Tensor, scale: int, tile_size: int, device: torch.device
) -> list[torch.Tensor]:
    """The enlarged tiles that `upscale_tiles` passes to its tile computation for this
    picture at `scale`, in its order."""
    from nodes.impl.pytorch.kandinsky_sr import (
        checked_pixels,
        enlarged_tile,
        pad_to_min_tile,
        tile_grid,
    )

    padded = pad_to_min_tile(checked_pixels(picture, device), tile_size // scale)
    grid = tile_grid(padded, scale, tile_size)
    return [
        enlarged_tile(padded, grid, row, col, tile_size) for row, col in grid.cells()
    ]


def creativity_rows(baked_timesteps: tuple[float, ...], scale: int) -> list[int]:
    """The table rows that the node's creativity levels 0..8 select at `scale`."""
    from nodes.impl.pytorch.kandinsky_sr import CREATIVITY_TIMESTEPS, timestep_index

    return sorted(
        {
            timestep_index(baked_timesteps, timestep)
            for timestep in CREATIVITY_TIMESTEPS[scale]
        }
    )


def samples(
    transformer: KandinskyImageSRTransformer,
    vae: AutoencoderKL,
    pictures: list[torch.Tensor],
    rows: dict[int, list[int]],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    """The transformer's inputs for every tile of every picture at each scale of `rows`
    and each of that scale's table rows: (latent in the module layout, row index), and
    the number of tiles. Encoded as `kandinsky_sr.tile_function` encodes, without
    autocast."""
    from nodes.impl.pytorch.kandinsky_sr import encode_tile

    device = transformer.visual_embeddings.in_layer.weight.device
    tile_size = transformer.baked_latent_size * 8
    result = []
    tiles = 0
    with torch.inference_mode():
        for scale, indices in rows.items():
            for picture in pictures:
                for tile in picture_tiles(picture, scale, tile_size, device):
                    tiles += 1
                    latent = encode_tile(vae, tile).permute(0, 2, 3, 1).unsqueeze(1)
                    result += [
                        (latent, torch.tensor([row], device=device)) for row in indices
                    ]
    return result, tiles


def measure(
    transformer: KandinskyImageSRTransformer,
    vae: AutoencoderKL,
    pictures: list[torch.Tensor],
    rows: dict[int, list[int]],
    output: Path,
) -> tuple[int, int]:
    """Write the table measured on `pictures` (see `samples`) to `output`; returns the
    tile and the transformer-call counts."""
    from nodes.impl.pytorch.kandinsky_sr_fp8 import capture_scales
    from nodes.impl.pytorch.kandinsky_sr_official import REVISION

    inputs, tiles = samples(transformer, vae, pictures, rows)
    table = capture_scales(transformer, inputs, REVISION)
    output.write_text(
        json.dumps(table, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return tiles, len(inputs)


def memory_fraction(limit_gb: float, total_bytes: int) -> float:
    """The share of the card's memory that leaves the process `limit_gb`."""
    if limit_gb <= 0:
        raise ValueError("The GPU memory limit must be positive.")
    return min(1.0, limit_gb * 1e9 / total_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure the Kandinsky ImageSR 2.0 FP8 table of scales."
    )
    parser.add_argument("model", type=Path, help="the downloaded model folder")
    parser.add_argument("pictures", type=Path, nargs="*")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", default=[])
    parser.add_argument("--memory-gb", type=float, default=MEMORY_GB)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.video is None) != (not args.frames):
        parser.error("--video and --frames go together.")
    if not args.pictures and args.video is None:
        parser.error("Name at least one picture or a video with frames.")
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    from nodes.impl.pytorch.kandinsky_sr import BundlePaths, load_bundle
    from nodes.impl.pytorch.kandinsky_sr_engine_cache import SCALES

    # The memory cap needs the device's index; a bare "cuda" device has none.
    device = torch.device("cuda", torch.cuda.current_device())
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(
        memory_fraction(args.memory_gb, total), device
    )
    pictures = [read_picture(path) for path in args.pictures]
    if args.video is not None:
        pictures += read_frames(args.video, args.frames)
    transformer, vae = load_bundle(BundlePaths(args.model), device)
    output = SCALES if args.output is None else args.output
    rows = {
        scale: creativity_rows(transformer.baked_timesteps, scale)
        for scale in SCALE_FACTORS
    }
    tiles, calls = measure(transformer, vae, pictures, rows, output)
    print(
        f"{len(pictures)} pictures, {tiles} tiles, {calls} transformer calls "
        f"(tile and creativity row pairs); peak GPU memory "
        f"{torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB; table: {output}"
    )


if __name__ == "__main__":
    main()
