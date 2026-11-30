"""Kandinsky ImageSR models survive chain completion; the normal node-cache clear frees them."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from api import Aborted, NodeContext, NodeId
from nodes.impl.tensorrt.cache import SharedCache, _clear_failed_frames
from vendor.kandinsky_sr.transformer import KandinskyImageSRTransformer
from vendor.kandinsky_sr.vae import AutoencoderKL

from .kandinsky_sr import BundlePaths, load_bundle
from .kandinsky_sr_fast import accelerate
from .utils import safe_cuda_cache_empty


@dataclass
class KandinskyModels:
    transformer: KandinskyImageSRTransformer
    vae: AutoencoderKL

    def release(self) -> None:
        """Free the weights at once, wherever they are; the models cannot be used after."""
        self.transformer.to_empty(device="meta")
        self.vae.to_empty(device="meta")
        safe_cuda_cache_empty()


_MODELS: SharedCache[KandinskyModels] = SharedCache(KandinskyModels.release)


def release_models(node_id: NodeId) -> None:
    _MODELS.release_node(node_id)


@contextmanager
def lease_models(
    context: NodeContext,
    paths: BundlePaths,
    device: torch.device,
    *,
    reuse: bool,
) -> Iterator[KandinskyModels]:
    """With `reuse`, the models stay on `device` between runs until the node's cache is
    cleared; without, they are loaded for this run and freed at its end."""

    def create() -> KandinskyModels:
        transformer, vae = load_bundle(paths, device)
        # The models this backend keeps run their faster forms on CUDA; the node
        # accepts only CUDA with BF16.
        if device.type == "cuda":
            accelerate(transformer, vae)
        return KandinskyModels(transformer, vae)

    if not reuse:
        release_models(context.node_id)
        models = create()
        try:
            yield models
        finally:
            models.release()
        return

    # A stop leaves the models as they were (they keep no state between calls): the
    # cache, which closes a value after any other error, never sees it. As on that
    # path, the stopped frames let go of the run's tensors first.
    stopped: Aborted | None = None
    with _MODELS.use((str(paths.root), str(device)), context.node_id, create) as models:
        try:
            yield models
        except Aborted as error:
            _clear_failed_frames(error)
            stopped = error
    if stopped is not None:
        raise stopped
