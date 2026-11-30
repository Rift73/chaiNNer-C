# Modified for chaiNNer-C; see vendor/kandinsky_sr/NOTICE.md. Copyright (c) 2026
# kandinskylab and gen-ai-team (MIT, vendor/kandinsky_sr/LICENSE-MIT.txt).
#
# tile_positions, pad_to_min_tile, boundary_aware_window, the creativity table,
# autocast, timestep_index and the per-tile arithmetic of upscale are adapted from
# kandinsky_image_sr/tiling.py, pipeline.py and baked_transformer.py.
"""Direct Kandinsky ImageSR 2.0 inference. No Diffusers, hub code, or implicit downloads."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional

from vendor.kandinsky_sr.transformer import KandinskyImageSRTransformer
from vendor.kandinsky_sr.vae import AutoencoderKL

from .kandinsky_sr_fast import accelerated

# The official per-scale presets for creativity 0..8. The official pipeline uses
# older x1 presets only for bundles whose x1 default is 0.025; the published
# bundle's is 0.05 (`one_step_t_by_factor`, checked by read_configs).
CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_CREATIVITY = 4
OVERLAP = 0.25
SCALING_FACTOR = 0.3611
TIMESTEP_TOLERANCE = 1e-6

PIPELINE_CONFIG = {
    "_class_name": "KandinskyImageSRPipeline",
    "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
    "upscale_factors": [1, 2, 4],
    "one_step_t_by_factor": {"2": 0.15, "4": 0.244, "1": 0.05},
    "tile_size": 1024,
    "overlap": OVERLAP,
    "text_sequence_length": 4,
    "scale_factor": [1.0, 1.0, 1.0],
}
TRANSFORMER_CONFIG: dict[str, Any] = {
    "_class_name": "KandinskyImageSRBakedTransformer3DModel",
    "attention_type": "regular",
    "axes_dims": [32, 48, 48],
    "baked_latent_size": 128,
    "baked_timesteps": [
        0.005,
        0.01,
        0.015,
        0.02,
        0.025,
        0.035,
        0.05,
        0.07,
        0.086,
        0.1,
        0.118,
        0.134,
        0.15,
        0.17,
        0.18,
        0.1885,
        0.207,
        0.21,
        0.2255,
        0.244,
        0.27,
        0.278,
        0.3,
        0.312,
        0.346,
        0.38,
    ],
    "ff_dim": 10240,
    "in_visual_dim": 16,
    "model_dim": 2560,
    "num_visual_blocks": 50,
    "out_visual_dim": 16,
    "patch_size": [1, 2, 2],
    "time_dim": 512,
    "visual_cond": False,
    "baked_visual_modulation": True,
}
VAE_CONFIG = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "in_channels": 3,
    "latent_channels": 16,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "scaling_factor": SCALING_FACTOR,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}


@dataclass(frozen=True)
class BundlePaths:
    root: Path

    @property
    def model_index(self) -> Path:
        return self.root / "model_index.json"

    @property
    def transformer_config(self) -> Path:
        return self.root / "transformer/config.json"

    @property
    def transformer(self) -> Path:
        return self.root / "transformer/diffusion_pytorch_model.safetensors"

    @property
    def vae_config(self) -> Path:
        return self.root / "vae/config.json"

    @property
    def vae(self) -> Path:
        return self.root / "vae/diffusion_pytorch_model.safetensors"

    def files(self) -> tuple[Path, ...]:
        return (
            self.model_index,
            self.transformer_config,
            self.transformer,
            self.vae_config,
            self.vae,
        )


def read_configs(paths: BundlePaths) -> tuple[dict, dict, dict]:
    """The pipeline, transformer and VAE configurations, checked against the one
    layout this code implements."""
    for path in paths.files():
        if not path.is_file():
            raise ValueError(
                f"Missing Kandinsky ImageSR model file: {path}. Run Upscale Image "
                "(Kandinsky) again to download it."
            )
    documents = []
    for path in (paths.model_index, paths.transformer_config, paths.vae_config):
        try:
            documents.append(json.loads(path.read_text(encoding="utf-8")))
        except ValueError as error:  # not JSON or not UTF-8: incomplete or foreign
            raise ValueError(
                f"The Kandinsky ImageSR file {path} is damaged or incomplete ({error}). "
                "Delete it and run Upscale Image (Kandinsky) again to download it."
            ) from error
    for document, expected, part in zip(
        documents,
        (PIPELINE_CONFIG, TRANSFORMER_CONFIG, VAE_CONFIG),
        ("pipeline", "transformer", "VAE"),
        strict=True,
    ):
        if not isinstance(document, dict):
            raise ValueError(
                f"The Kandinsky ImageSR {part} configuration must be a JSON object."
            )
        for name, value in expected.items():
            if document.get(name) != value:
                raise ValueError(
                    f"Unsupported Kandinsky ImageSR {part} configuration: "
                    f"{name} must be {value!r}."
                )
    pipeline, transformer, vae = documents
    return pipeline, transformer, vae


def build_transformer(config: dict) -> KandinskyImageSRTransformer:
    """Without memory: every tensor stays on the meta device until loaded."""
    with torch.device("meta"):
        return KandinskyImageSRTransformer(
            in_visual_dim=config["in_visual_dim"],
            out_visual_dim=config["out_visual_dim"],
            time_dim=config["time_dim"],
            patch_size=tuple(config["patch_size"]),
            model_dim=config["model_dim"],
            ff_dim=config["ff_dim"],
            num_visual_blocks=config["num_visual_blocks"],
            axes_dims=tuple(config["axes_dims"]),
            baked_timesteps=tuple(float(value) for value in config["baked_timesteps"]),
            baked_latent_size=config["baked_latent_size"],
        )


def build_vae(config: dict) -> AutoencoderKL:
    """Without memory: every tensor stays on the meta device until loaded."""
    with torch.device("meta"):
        return AutoencoderKL(
            in_channels=config["in_channels"],
            out_channels=config["out_channels"],
            latent_channels=config["latent_channels"],
            block_out_channels=tuple(config["block_out_channels"]),
            layers_per_block=config["layers_per_block"],
            norm_num_groups=config["norm_num_groups"],
        )


def load_weights(model: nn.Module, path: Path, device: torch.device) -> None:
    """Load onto `device` in the file's own dtypes, every name and shape required."""
    state = load_file(str(path), device=str(device))
    expected = {
        name: tuple(tensor.shape) for name, tensor in model.state_dict().items()
    }
    found = {name: tuple(tensor.shape) for name, tensor in state.items()}
    if found != expected:
        missing = sorted(expected.keys() - found.keys())
        unexpected = sorted(found.keys() - expected.keys())
        reshaped = sorted(
            name
            for name in expected.keys() & found.keys()
            if expected[name] != found[name]
        )
        raise ValueError(
            f"{path} does not match the model: missing {missing[:5]}, "
            f"unexpected {unexpected[:5]}, other shapes {reshaped[:5]}."
        )
    model.load_state_dict(state, strict=True, assign=True)
    # The rotary angles are computed, not stored; they move with the module.
    model.to(device)
    model.eval().requires_grad_(False)
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise ValueError(f"Checkpoint did not materialize every tensor: {path}")


def load_bundle(
    paths: BundlePaths, device: torch.device
) -> tuple[KandinskyImageSRTransformer, AutoencoderKL]:
    _, transformer_config, vae_config = read_configs(paths)
    transformer = build_transformer(transformer_config)
    vae = build_vae(vae_config)
    load_weights(transformer, paths.transformer, device)
    try:
        load_weights(vae, paths.vae, device)
    except BaseException:
        # The error's traceback would keep the loaded transformer: free it first.
        transformer.to_empty(device="meta")
        vae.to_empty(device="meta")
        raise
    return transformer, vae


def creativity_timestep(scale: int, creativity: int) -> float:
    if scale not in CREATIVITY_TIMESTEPS:
        raise ValueError(f"Kandinsky ImageSR scale must be 1, 2 or 4, got {scale}.")
    if type(creativity) is not int or not 0 <= creativity <= 8:
        raise ValueError(
            f"Creativity must be an integer from 0 to 8, got {creativity!r}."
        )
    return CREATIVITY_TIMESTEPS[scale][creativity]


def timestep_index(baked_timesteps: tuple[float, ...], timestep: float) -> int:
    """The row of `timestep` in the baked tables, with the official tolerance."""
    if not any(
        abs(timestep - value) <= TIMESTEP_TOLERANCE for value in baked_timesteps
    ):
        raise ValueError(
            f"Timestep {timestep} is not baked into this model; available values: "
            f"{list(baked_timesteps)}."
        )
    requested = torch.tensor([timestep * 1000.0], dtype=torch.float32) / 1000.0
    available = torch.tensor(baked_timesteps, dtype=torch.float32)
    distance, indices = (requested[:, None] - available[None]).abs().min(dim=1)
    # Not implied by the float64 test above: in float32, some values that test
    # accepted, within a few 1e-8 of the tolerance, are farther than it.
    if bool((distance > TIMESTEP_TOLERANCE).any()):
        raise ValueError(f"Timestep {timestep} is not baked into this model.")
    return int(indices[0])


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int) -> torch.Tensor:
    """Replicate padding at the bottom and right up to one tile."""
    height, width = image.shape[-2:]
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image
    return functional.pad(image, (0, pad_w, 0, pad_h), mode="replicate")


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device,
) -> torch.Tensor:
    """A Hann window whose halves at the picture's borders are flat."""
    wy = 0.5 - 0.5 * torch.cos(
        2 * math.pi * torch.arange(height, device=device) / height
    )
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def autocast(device: torch.device, dtype: torch.dtype) -> AbstractContextManager:
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


# One tile's computation: enlarged pixels (1, 3, T, T) in [0, 1] and the timestep's
# row in the baked tables (int64, (1,)) in, the restored tile (1, 3, T, T), float32 in
# [0, 1] on the same device, out. A result may be borrowed until the next call.
TileFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def encode_tile(vae: AutoencoderKL, tile: torch.Tensor) -> torch.Tensor:
    """The scaled latent (1, 16, T / 8, T / 8), float32, of an enlarged tile in [0, 1],
    encoded without autocast."""
    vae_dtype = vae.encoder.conv_in.weight.dtype
    return vae.encode((tile * 2.0 - 1.0).to(dtype=vae_dtype)).float() * SCALING_FACTOR


def tile_function(
    transformer: KandinskyImageSRTransformer, vae: AutoencoderKL, timestep: float
) -> TileFunction:
    """The PyTorch computation of one tile at `timestep`, the value of the row passed."""
    weight = transformer.visual_embeddings.in_layer.weight
    device, model_dtype = weight.device, weight.dtype
    vae_dtype = vae.encoder.conv_in.weight.dtype

    def run(tile: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        lq = encode_tile(vae, tile)
        latent = lq.permute(0, 2, 3, 1).unsqueeze(1)
        with autocast(device, model_dtype):
            prediction = transformer(latent.to(dtype=model_dtype), indices)
        prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()
        corrected = lq - timestep * prediction
        # An accelerated VAE (kandinsky_sr_fast) decodes as it encodes, without autocast.
        with nullcontext() if accelerated(vae) else autocast(device, vae_dtype):
            decoded = vae.decode((corrected / SCALING_FACTOR).to(dtype=vae_dtype))
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5

    return run


def checked_pixels(image: torch.Tensor, device: torch.device) -> torch.Tensor:
    """A (1, 3, H, W) RGB image as float32 on `device`, clamped to [0, 1]."""
    if image.ndim != 4 or image.shape[:2] != (1, 3) or min(image.shape[2:]) < 1:
        raise ValueError("Kandinsky ImageSR requires one non-empty RGB image.")
    pixels = image.to(device=device, dtype=torch.float32)
    if not torch.isfinite(pixels).all():
        raise ValueError("Kandinsky ImageSR input contains non-finite values.")
    return pixels.clamp(0.0, 1.0)


@dataclass(frozen=True)
class TileGrid:
    """Where the tiles of a padded picture lie, in input pixels."""

    tops: list[int]
    lefts: list[int]
    lq_tile: int

    def cells(self) -> list[tuple[int, int]]:
        return [
            (row, col)
            for row in range(len(self.tops))
            for col in range(len(self.lefts))
        ]


def tile_grid(padded: torch.Tensor, scale: int, tile_size: int) -> TileGrid:
    lq_tile = tile_size // scale
    stride = max(1, int(lq_tile * (1.0 - OVERLAP)))
    return TileGrid(
        tile_positions(padded.shape[-2], lq_tile, stride),
        tile_positions(padded.shape[-1], lq_tile, stride),
        lq_tile,
    )


def enlarged_tile(
    padded: torch.Tensor, grid: TileGrid, row: int, col: int, tile_size: int
) -> torch.Tensor:
    """The tile at (row, col), enlarged to `tile_size` and clamped to [0, 1]."""
    top, left = grid.tops[row], grid.lefts[col]
    tile = padded[:, :, top : top + grid.lq_tile, left : left + grid.lq_tile]
    if grid.lq_tile != tile_size:
        tile = functional.interpolate(
            tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False
        )
    return tile.clamp(0.0, 1.0)


@torch.inference_mode()
def upscale_tiles(
    image: torch.Tensor,
    run_tile: TileFunction,
    scale: int,
    index: int,
    tile_size: int,
    device: torch.device,
    check: Callable[[float], None],
    backend: str = "PyTorch",
) -> torch.Tensor:
    """Enlarge a (1, 3, H, W) RGB image in [0, 1] by `scale`, one `run_tile` call per
    tile at table row `index`. Tiles are cut, enlarged and blended on `device`; `check`
    gets the finished fraction after each tile and may raise to cancel. A picture with
    a value that is not finite is an error naming `backend`: one reduction over the
    finished picture on `device`, which reads it once (100 MB for a 4K output),
    not one per tile."""
    pixels = checked_pixels(image, device)
    height, width = pixels.shape[-2:]
    padded = pad_to_min_tile(pixels, tile_size // scale)
    grid = tile_grid(padded, scale, tile_size)
    indices = torch.tensor([index], device=device)
    accumulator = torch.zeros(
        1, 3, padded.shape[-2] * scale, padded.shape[-1] * scale, device=device
    )
    weights = torch.zeros(1, 1, *accumulator.shape[-2:], device=device)
    cells = grid.cells()
    for done, (row, col) in enumerate(cells, start=1):
        result = run_tile(enlarged_tile(padded, grid, row, col, tile_size), indices)
        window = boundary_aware_window(
            tile_size,
            tile_size,
            top=row == 0,
            bottom=row == len(grid.tops) - 1,
            left=col == 0,
            right=col == len(grid.lefts) - 1,
            device=device,
        )[None, None]
        top_hr, left_hr = grid.tops[row] * scale, grid.lefts[col] * scale
        accumulator[
            :, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size
        ] += result * window
        weights[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += (
            window
        )
        check(done / len(cells))
    # In place: the end of a run holds one full-size picture, not two.
    accumulator.div_(weights.clamp_min_(1e-6))
    if not bool(torch.isfinite(accumulator).all()):
        raise RuntimeError(
            f"Kandinsky ImageSR ({backend}) computed values that are not finite (NaN "
            "or infinity) for this picture."
        )
    return accumulator[:, :, : height * scale, : width * scale]


def upscale(
    image: torch.Tensor,
    transformer: KandinskyImageSRTransformer,
    vae: AutoencoderKL,
    scale: int,
    creativity: int,
    check: Callable[[float], None],
) -> torch.Tensor:
    """`upscale_tiles` with the PyTorch tile computation on the models' device."""
    timestep = creativity_timestep(scale, creativity)
    index = timestep_index(transformer.baked_timesteps, timestep)
    return upscale_tiles(
        image,
        tile_function(transformer, vae, timestep),
        scale,
        index,
        transformer.baked_latent_size * 8,
        transformer.visual_embeddings.in_layer.weight.device,
        check,
    )
