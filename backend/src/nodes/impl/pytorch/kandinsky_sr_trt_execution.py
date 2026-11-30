"""The Kandinsky ImageSR 2.0 tile engine at run time: one plan, one execution context,
buffers bound once by address, and the node's session lease."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from sanic.log import logger

from api import Aborted, NodeContext, NodeId
from nodes.impl.gpu_setup import capture_lock, gpu_setup_lock
from nodes.impl.tensorrt.cache import SharedCache, _clear_failed_frames

from .kandinsky_sr import TRANSFORMER_CONFIG, TileFunction
from .kandinsky_sr_trt_models import inputs, output_shape
from .vosr2_plan_file import compressed, plan_reader
from .vosr2_replay import Replays

if TYPE_CHECKING:
    import tensorrt as trt

# The one engine of a set: the fused tile graph
NAME = "tile"


class EngineMemoryError(RuntimeError):
    """Too little free GPU memory for the engine's weights and working memory: unlike
    the session's other errors, one that may pass once memory is free."""


class TileSession:
    """The tile engine with every weight on the device and one execution context. Its
    inputs and output are buffers of its own, bound by address once: TensorRT reads
    them where they were bound, so they keep their address as long as the context
    lives. A call (`kandinsky_sr.TileFunction`) copies the tile in, runs on the
    session's stream after the caller's, and returns the output buffer, borrowed
    until the next call."""

    def __init__(self, plan: Path, device: torch.device, latent_size: int):
        import tensorrt as trt

        from nodes.impl.tensorrt.trt_logger import TRT_LOGGER

        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            self.stream = torch.cuda.Stream(device=self.device)
        self.runtime: trt.Runtime | None = trt.Runtime(TRT_LOGGER)
        self.engine: trt.ICudaEngine | None = None
        self.context: trt.IExecutionContext | None = None
        self.memory: torch.Tensor | None = None
        self.buffers: dict[str, torch.Tensor] = {}
        # Whether a CUDA graph of its call has matched the plain call (Replays)
        self.replay_checked = False
        try:
            self.engine = self._load(plan)
            self._check_interface(latent_size)
            self._activate()
        except BaseException:
            self.close()
            raise

    def _load(self, plan: Path) -> trt.ICudaEngine:
        """The plan reaches TensorRT a frame at a time (plan_reader): the 6.3 GB BF16
        plan, decompressed whole, held about 12.6 GB of host memory."""
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("The Kandinsky ImageSR TensorRT session is closed.")
        with plan_reader(plan) as reader, torch.cuda.device(self.device):
            engine = runtime.deserialize_cuda_engine(reader)
        if engine is None:
            raise RuntimeError(f"Unable to deserialize the Kandinsky ImageSR {plan}.")
        return engine

    def _check_interface(self, latent_size: int) -> None:
        import tensorrt as trt

        engine = self.engine
        if engine is None:
            raise RuntimeError("The Kandinsky ImageSR TensorRT session is closed.")
        expected = {
            **{
                name: (
                    trt.TensorIOMode.INPUT,
                    trt.DataType.INT64 if name == "index" else trt.float32,
                    shape,
                )
                for name, shape in inputs(NAME, latent_size).items()
            },
            "result": (
                trt.TensorIOMode.OUTPUT,
                trt.float32,
                output_shape(NAME, latent_size),
            ),
        }
        actual = {
            name: (
                engine.get_tensor_mode(name),
                engine.get_tensor_dtype(name),
                tuple(engine.get_tensor_shape(name)),
            )
            for name in (
                engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
            )
        }
        if actual != expected:
            raise RuntimeError(
                f"Invalid Kandinsky ImageSR engine interface: {actual}, expected "
                f"{expected}."
            )

    def _activate(self) -> None:
        """Every weight resident: the weight-streaming budget is set before the context
        exists, since TensorRT cannot change it while one lives."""
        import tensorrt as trt

        engine = self.engine
        if engine is None:
            raise RuntimeError("The Kandinsky ImageSR TensorRT session is closed.")
        size = engine.streamable_weights_size
        if size:
            engine.weight_streaming_budget_v2 = size
            if engine.weight_streaming_budget_v2 != size:
                raise RuntimeError(
                    "TensorRT rejected the Kandinsky ImageSR weight residency."
                )
        # The context copies the weights to the device; its activations follow.
        needed = size + engine.device_memory_size_v2
        with gpu_setup_lock, torch.cuda.device(self.device):
            # What PyTorch keeps cached but unused (an earlier session's activations)
            # is free for the engine once given back, as Replays does before a capture.
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(self.device)
            context = (
                engine.create_execution_context(
                    trt.ExecutionContextAllocationStrategy.USER_MANAGED
                )
                if free >= needed
                else None
            )
        if context is None:
            raise EngineMemoryError(
                "Not enough GPU memory for the Kandinsky ImageSR TensorRT engine: "
                f"{free / 1e9:.1f} GB free, and the engine needs {needed / 1e9:.1f} GB "
                f"({size / 1e9:.1f} GB of weights, {engine.device_memory_size_v2 / 1e9:.1f}"
                " GB of working memory). Close other GPU workloads or select the "
                "PyTorch backend."
            )
        self.context = context
        # The shapes and dtypes _check_interface verified
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            dtype = torch.int64 if name == "index" else torch.float32
            shape = tuple(engine.get_tensor_shape(name))
            self.buffers[name] = torch.empty(shape, device=self.device, dtype=dtype)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if not context.set_input_shape(name, shape):
                    raise ValueError(
                        f"Kandinsky ImageSR does not support {name} shape {shape}."
                    )
        memory = context.update_device_memory_size_for_shapes()
        if memory < 0:
            raise RuntimeError("Invalid Kandinsky ImageSR activation size.")
        self.memory = torch.empty(max(1, memory), device=self.device, dtype=torch.uint8)
        context.set_device_memory(self.memory.data_ptr(), self.memory.numel())
        for name, value in self.buffers.items():
            if not context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"TensorRT rejected the Kandinsky ImageSR {name}.")

    def __call__(self, pixels: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        context = self.context
        if context is None:
            raise RuntimeError("The Kandinsky ImageSR TensorRT session is closed.")
        current = torch.cuda.current_stream(self.device)
        # The last result was read on the caller's stream before this call.
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.buffers["pixels"].copy_(pixels)
            self.buffers["index"].copy_(indices)
            if not context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("The Kandinsky ImageSR tile engine failed.")
        current.wait_stream(self.stream)
        return self.buffers["result"]

    def close(self) -> None:
        """Free the context, its buffers and the weights. The context's destruction
        synchronizes the device: it waits for the capture turn (gpu_setup.py)."""
        with capture_lock:
            self.stream.synchronize()
            self.context = None
            self.buffers.clear()
            self.memory = None
            engine = self.engine
            if engine is not None and engine.streamable_weights_size:
                engine.weight_streaming_budget_v2 = 0
                # TensorRT refuses the change while an execution context lives, as
                # when an error's traceback still holds one.
                kept = engine.weight_streaming_budget_v2
                if kept != 0:
                    logger.warning(
                        "TensorRT kept %d MiB of Kandinsky ImageSR weights on the GPU:"
                        " an execution context is still alive.",
                        kept // 1024**2,
                    )
            self.engine = None
            self.runtime = None


_SESSIONS: SharedCache[TileSession] = SharedCache(TileSession.close)


def release_tile_session(node_id: NodeId) -> None:
    _SESSIONS.release_node(node_id)


# Where a CUDA graph capture that CUDA rejected leaves its mark (Replays)
NO_GRAPHS = "kandinsky-sr-no-cuda-graphs"


@contextmanager
def lease_tile_session(
    context: NodeContext,
    directory: Path,
    device: torch.device,
    *,
    reuse: bool,
) -> Iterator[TileFunction]:
    """The session over the published set in `directory`: with `reuse`, kept on the
    device between runs until the node's cache is cleared (the freeing events of
    `kandinsky_sr_cache`); without, made for this run and closed at its end. Its calls
    replay as a CUDA graph from the second on (Replays, freed at the lease's end): a
    tile's 821 kernels then start without launch gaps (on an RTX 5090 the GPU was idle
    0.12 % of a picture instead of 0.63 %). Where a graph cannot be captured, the call
    runs plainly, as Replays decides. A session's first replay is compared once with
    the plain engine call on the same tile (one more tile: about 290 ms BF16, 200 ms
    FP8 on an RTX 5090), and a graph that differs is not used."""
    with _lease(context, directory, device, reuse=reuse) as session:
        replays = Replays(
            session,
            device,
            context.storage_dir / NO_GRAPHS,
            model="Kandinsky ImageSR",
            check_first=not session.replay_checked,
        )
        try:
            yield replays
        finally:
            session.replay_checked = session.replay_checked or replays.checked
            replays.close()


@contextmanager
def _lease(
    context: NodeContext, directory: Path, device: torch.device, *, reuse: bool
) -> Iterator[TileSession]:
    plan = compressed(directory, NAME)

    def create() -> TileSession:
        return TileSession(plan, device, TRANSFORMER_CONFIG["baked_latent_size"])

    if not reuse:
        release_tile_session(context.node_id)
        session = create()
        try:
            yield session
        finally:
            session.close()
        return
    status = plan.stat()
    key = (str(plan), status.st_size, status.st_mtime_ns, str(device))
    # A stop comes between tile calls (the progress check), which leaves the context
    # and its bound buffers as they were: the session stays, as the kept PyTorch
    # models do (kandinsky_sr_cache). Any other error closes it in the cache. As on
    # that path, the stopped frames let go of the run's tensors first.
    stopped: Aborted | None = None
    with _SESSIONS.use(key, context.node_id, create) as session:
        try:
            yield session
        except Aborted as error:
            _clear_failed_frames(error)
            stopped = error
    if stopped is not None:
        raise stopped
