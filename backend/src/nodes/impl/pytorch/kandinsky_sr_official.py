"""The official Kandinsky ImageSR 2.0 model: its pinned kandinskylab revision and files.

Upscale Image (Kandinsky) downloads and verifies them (kandinsky_sr_download.ensure_model).
Importing this module loads nothing else.
"""

from __future__ import annotations

REVISION = "44f95143faaac940723baba66e82ad01e8f0cba7"
# Remote name, local name, size, SHA-256 (official kandinskylab/Kandinsky-ImageSR-2.0
# revision above).
FILES = (
    (
        "model_index.json",
        "model_index.json",
        477,
        "30b0f0c5820935680b243b3b1e388cc57db06f2cfa2d41f091ebcb99b29bbab7",
    ),
    (
        "transformer/config.json",
        "transformer/config.json",
        737,
        "6ea93df1a9e2279ca858862bbe1b03b1c3fa4568c1c26961022005b0b550bf9f",
    ),
    (
        "transformer/diffusion_pytorch_model.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
        7929931224,
        "ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af",
    ),
    (
        "vae/config.json",
        "vae/config.json",
        824,
        "d37d708148a6d63f00080f2e9ab67904de8a52cb75b2601b1ca9dbd3674850a1",
    ),
    (
        "vae/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        167666902,
        "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
    ),
)
