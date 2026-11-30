"""Pinned download of the official Kandinsky ImageSR 2.0 model, with the machinery of
the VOSR download (vosr2_download)."""

from __future__ import annotations

from pathlib import Path

from api import NodeContext

from .kandinsky_sr_official import FILES, REVISION
from .vosr2_download import fetch_files, pinned_files
from .vosr2_engine_cache import forget_hash, stored_hash

MODEL_HOST = "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/"


def model_folder(storage_dir: Path) -> Path:
    return storage_dir / "kandinsky-sr-model" / REVISION


def ensure_model(context: NodeContext) -> Path:
    """The official Kandinsky ImageSR 2.0 model's folder: downloaded on first use, then
    verified once. Present files are hashed once and remembered while unchanged
    (stored_hash)."""
    folder = model_folder(context.storage_dir)
    folder.mkdir(parents=True, exist_ok=True)
    fetch_files(
        context,
        folder,
        pinned_files(MODEL_HOST, REVISION, FILES),
        lambda path: stored_hash(path, folder.parent),
        lambda path: forget_hash(path, folder.parent),
        "the Kandinsky ImageSR 2.0 model",
    )
    return folder
