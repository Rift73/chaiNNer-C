from __future__ import annotations

from enum import Enum
from importlib import import_module
from importlib.util import find_spec

import numpy as np
import torch

from api import NodeContext
from nodes.impl.pytorch.kandinsky_sr import (
    DEFAULT_CREATIVITY,
    TRANSFORMER_CONFIG,
    BundlePaths,
    creativity_timestep,
    timestep_index,
    upscale,
    upscale_tiles,
)
from nodes.impl.pytorch.kandinsky_sr_cache import lease_models, release_models
from nodes.impl.pytorch.kandinsky_sr_download import ensure_model
from nodes.impl.pytorch.kandinsky_sr_engine_cache import ensure_tile_engine
from nodes.impl.pytorch.kandinsky_sr_trt_execution import (
    lease_tile_session,
    release_tile_session,
)
from nodes.impl.pytorch.resource_cache import allow_model_reuse
from nodes.impl.pytorch.utils import np2tensor, safe_cuda_cache_empty, tensor2np
from nodes.properties.inputs import EnumInput, ImageInput, SliderInput
from nodes.properties.outputs import ImageOutput

from ...settings import get_settings
from .. import processing_group


class KandinskyScale(Enum):
    ONE = 1
    TWO = 2
    FOUR = 4


class KandinskyBackend(Enum):
    PYTORCH = "pytorch"
    TENSORRT = "tensorrt"
    TENSORRT_FP8 = "tensorrt_fp8"


@processing_group.register(
    schema_id="chainner:pytorch:upscale_image_kandinsky",
    name="Upscale Image (Kandinsky)",
    description=[
        "Upscales an RGB image using the Kandinsky ImageSR 2.0 generative super-resolution model.",
        "The image is restored in overlapping 1024-pixel tiles, so the time grows with the size of the output. Scale 1x cleans a picture at its own size.",
        "The first use downloads the official model (about 8.1 GB) from Hugging Face into the backend's storage folder; later runs reuse it. It needs an NVIDIA GPU.",
    ],
    icon="PyTorch",
    inputs=[
        ImageInput(channels=3),
        EnumInput(
            KandinskyScale,
            "Scale",
            default=KandinskyScale.FOUR,
            option_labels={
                KandinskyScale.ONE: "1x (Enhance)",
                KandinskyScale.TWO: "2x",
                KandinskyScale.FOUR: "4x",
            },
        ),
        SliderInput("Creativity", min=0, max=8, default=DEFAULT_CREATIVITY).with_docs(
            "How much detail the model may invent. Lower values keep fine text and small details closer to the input.",
            hint=True,
        ),
        EnumInput(
            KandinskyBackend,
            "Backend",
            default=KandinskyBackend.PYTORCH,
            option_labels={
                KandinskyBackend.PYTORCH: "PyTorch",
                KandinskyBackend.TENSORRT: "TensorRT",
                KandinskyBackend.TENSORRT_FP8: "TensorRT FP8",
            },
        ).with_docs(
            "TensorRT needs the TensorRT package. It compiles an engine for this GPU on the first use, which takes minutes, and reuses it afterwards; compiling needs 13 GB of free GPU memory (a GPU with more than 13 GB) and about 23 GB of free PC memory (17 GB for FP8). TensorRT FP8 computes the transformer's linear layers and its attention in 8-bit floating point (the encoder and decoder stay 16-bit) and can change fine detail; it needs an RTX 40 series or newer GPU.",
            hint=True,
        ),
    ],
    outputs=[
        ImageOutput(
            image_type="""
                let scale = match Input1 {
                    KandinskyScale::One => 1,
                    KandinskyScale::Two => 2,
                    KandinskyScale::Four => 4,
                };
                Image { width: Input0.width * scale, height: Input0.height * scale }
            """,
            channels=3,
        )
    ],
    limited_to_8bpc=True,
    node_context=True,
)
def upscale_image_kandinsky_node(
    context: NodeContext,
    img: np.ndarray,
    scale: KandinskyScale,
    creativity: int,
    backend: KandinskyBackend,
) -> np.ndarray:
    settings = get_settings(context)
    device = settings.device
    check_device(device)
    if backend != KandinskyBackend.PYTORCH:
        check_tensorrt()
    folder = ensure_model(context)
    context.add_cleanup(
        safe_cuda_cache_empty, after="node" if settings.force_cache_wipe else "chain"
    )
    reuse = allow_model_reuse(
        device.type, settings.budget_limit, settings.force_cache_wipe
    )

    def check(fraction: float) -> None:
        context.set_progress(fraction)
        context.suspend()

    paths = BundlePaths(folder)
    if backend == KandinskyBackend.PYTORCH:
        # What the TensorRT backends kept leaves the GPU first.
        release_tile_session(context.node_id)
        with lease_models(context, paths, device, reuse=reuse) as models:
            result = upscale(
                np2tensor(img),
                models.transformer,
                models.vae,
                scale.value,
                creativity,
                check,
            )
        return tensor2np(result, change_range=False, imtype=np.float32)
    release_models(context.node_id)
    index = timestep_index(
        tuple(TRANSFORMER_CONFIG["baked_timesteps"]),
        creativity_timestep(scale.value, creativity),
    )
    engine = ensure_tile_engine(
        context, paths, device, fp8=backend == KandinskyBackend.TENSORRT_FP8
    )
    with lease_tile_session(context, engine, device, reuse=reuse) as session:
        result = upscale_tiles(
            np2tensor(img),
            session,
            scale.value,
            index,
            TRANSFORMER_CONFIG["baked_latent_size"] * 8,
            device,
            check,
            "TensorRT FP8" if backend == KandinskyBackend.TENSORRT_FP8 else "TensorRT",
        )
    return tensor2np(result, change_range=False, imtype=np.float32)


def check_device(device: torch.device) -> None:
    if device.type != "cuda" or torch.version.hip:
        raise ValueError(
            "Upscale Image (Kandinsky) needs an NVIDIA GPU. Turn off CPU mode in the PyTorch settings."
        )
    with torch.cuda.device(device):
        # Emulated BF16 (cards before RTX 30) would pass and then run very slowly.
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("Upscale Image (Kandinsky) needs a GPU with BF16 support.")


def check_tensorrt() -> None:
    """The TensorRT package, installed and loadable: one whose libraries fail to load
    gets the message of a missing one."""
    message = "Upscale Image (Kandinsky) TensorRT needs the TensorRT package. Install TensorRT in the dependency manager or select the PyTorch backend."
    if find_spec("tensorrt") is None:
        raise ValueError(message)
    try:
        import_module("tensorrt")
    except (ImportError, OSError) as error:
        raise ValueError(message) from error
