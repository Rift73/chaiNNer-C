"""PyTorch model calls of fixed shapes, replayed as CUDA graphs.

A DiT prediction issues about 3,400 small GPU operations from Python, and issuing them
took 58 of its 60 ms (RTX 5090). A graph holds the same kernels, so the same
bits, and starts them all with one call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from sanic.log import logger

from nodes.impl.gpu_setup import capture_lock, gpu_setup_lock


@dataclass
class _Captured:
    inputs: tuple[torch.Tensor, ...]
    graph: torch.cuda.CUDAGraph
    output: torch.Tensor


class Replays:
    """`function` of tensors, one graph per set of input shapes.

    A shape's first call runs plainly, which also readies cuBLAS and cuDNN for it; its
    second is captured. A capture that runs out of memory (a graph's tensors take blocks of
    their own) leaves that shape plain. Inputs may be on any device; an output is borrowed
    until the next call with these shapes. A graph holds the addresses of the weights `function`
    uses: drop this object before they move.

    A capture that CUDA rejects leaves the process's GPU libraries unusable, so a file at
    `no_graphs` then keeps later launches from trying again, and this one must restart.
    AMD GPUs (ROCm's PyTorch) always run plainly. `model` names the model in messages.

    With `check_first`, the first graph captured is replayed once and compared with a
    plain call on the same input (one more call): a graph that differs is not used,
    and the file at `no_graphs` keeps later launches plain. `checked` says whether that
    comparison passed.
    """

    def __init__(
        self,
        function: Callable[..., torch.Tensor],
        device: torch.device,
        no_graphs: Path,
        model: str = "VOSR",
        check_first: bool = False,
    ):
        self.function = function
        self.model = model
        self.check_first = check_first
        self.checked = False
        self.device = device
        self.no_graphs = no_graphs
        self.plain = bool(torch.version.hip) or no_graphs.exists()
        # A graph's outputs stay allocated; its other tensors may share their memory with
        # those of graphs that never run at the same time.
        self.pool = None if self.plain else torch.cuda.graph_pool_handle()
        self.seen: set[tuple[torch.Size, ...]] = set()
        self.uncaptured: set[tuple[torch.Size, ...]] = set()
        self.captured: dict[tuple[torch.Size, ...], _Captured] = {}
        self.stream = None if self.plain else torch.cuda.Stream(device=device)

    def _plain(self, values: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return self.function(*(value.to(self.device) for value in values))

    def _capture(self, values: tuple[torch.Tensor, ...]) -> _Captured | None:
        inputs = tuple(
            torch.empty(value.shape, device=self.device, dtype=value.dtype)
            for value in values
        )
        # What torch.cuda.graph does, without its garbage collection. A graph's tensors take
        # new blocks: emptying the cache gives its unused ones back to the budget.
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        try:
            # Only this thread's calls can spoil the capture, and not while TensorRT makes
            # or frees a context or the warm-up runs (the turns).
            with capture_lock, gpu_setup_lock, torch.cuda.stream(self.stream):
                graph.capture_begin(self.pool, capture_error_mode="thread_local")
                try:
                    output = self.function(*inputs)
                finally:
                    graph.capture_end()
        except torch.OutOfMemoryError:
            # Raised by the allocator before CUDA sees the allocation: the process is fine.
            logger.info(
                "%s runs without a CUDA graph: its capture found no memory.", self.model
            )
            del graph
            torch.cuda.empty_cache()
            return None
        except RuntimeError as error:
            logger.exception(
                "%s could not capture a CUDA graph on this GPU.", self.model
            )
            self.no_graphs.touch()
            raise RuntimeError(
                f"{self.model} could not capture a CUDA graph on this GPU. Restart "
                f"chaiNNer-C: it will then run {self.model} without one."
            ) from error
        return _Captured(inputs, graph, output)

    def close(self) -> None:
        """Free the graphs now, not when the garbage collector finds them."""
        self.captured.clear()

    def __call__(self, *values: torch.Tensor) -> torch.Tensor:
        key = tuple(value.shape for value in values)
        if self.plain or key not in self.seen or key in self.uncaptured:
            self.seen.add(key)
            return self._plain(values)
        entry = self.captured.get(key)
        if entry is None:
            entry = self._capture(values)
            if entry is None:
                self.uncaptured.add(key)
                return self._plain(values)
            self.captured[key] = entry
        for target, value in zip(entry.inputs, values, strict=True):
            target.copy_(value)
        entry.graph.replay()
        if self.check_first and not self.checked:
            return self._check(entry, values)
        return entry.output

    def _check(
        self, entry: _Captured, values: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """The replayed result against a plain call on the same input; the plain one
        is returned (the output of a call may be borrowed, so it is copied first)."""
        replayed = entry.output.clone()
        plain = self._plain(values)
        if torch.equal(replayed, plain):
            self.checked = True
            return plain
        logger.warning(
            "%s's CUDA graph gave another result than the plain call on the same input;"
            " it runs without CUDA graphs from now on.",
            self.model,
        )
        self.no_graphs.touch()
        self.plain = True
        self.captured.clear()
        return plain
