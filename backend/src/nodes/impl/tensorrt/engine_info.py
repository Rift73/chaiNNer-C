"""Read the metadata of a serialized TensorRT engine."""

from __future__ import annotations

from typing import Literal

import tensorrt as trt
from cuda.bindings import runtime as cudart
from sanic.log import logger

from ..gpu_setup import gpu_setup_lock
from . import drft, flashrelay
from .dual import input_alignment
from .memory import check_cuda, get_cuda_compute_capability
from .model import DeserializedEngine, TensorRTEngineInfo
from .rdual_engine_set import engine_set, is_engine_set
from .trt_logger import TRT_LOGGER


def _dims(shape: trt.Dims) -> tuple[int, int, int, int]:
    n, c, h, w = (int(d) for d in shape)
    return n, c, h, w


def deserialize_engine(engine_bytes: bytes, gpu_index: int) -> DeserializedEngine:
    """Deserialize an engine on a GPU, kept together with its runtime. A video model's
    engine set is refused: its parts are deserialized by the session that runs them."""
    if is_engine_set(engine_bytes):
        temporal = engine_set(engine_bytes).info.temporal
        assert temporal is not None  # engine_set checks it
        raise ValueError(
            f"This TensorRT engine is an {temporal.architecture} engine set (a video"
            " model's engines for one frame size), which runs only as a whole, not as"
            " an image engine."
        )
    check_cuda(cudart.cudaSetDevice(gpu_index))
    trt.init_libnvinfer_plugins(TRT_LOGGER, "")
    drft.load_plugins()
    flashrelay.load_plugins()
    runtime = trt.Runtime(TRT_LOGGER)
    with gpu_setup_lock:
        engine = runtime.deserialize_cuda_engine(engine_bytes)
    if engine is None:
        if flashrelay.ENGINE_MARK in engine_bytes:
            # A FlashRelay engine fails here without its plugins: say why, if so.
            flashrelay.require_plugins()
        raise RuntimeError(
            "Failed to deserialize the TensorRT engine. It may have been built with"
            f" another TensorRT version than this chaiNNer-C's ({trt.__version__}) or"
            " for a different GPU architecture: build it again from its ONNX model with"
            " the Build Engine node."
        )
    return DeserializedEngine(runtime, engine, gpu_index)


def read_engine_info(loaded: DeserializedEngine) -> TensorRTEngineInfo:
    """Describe a deserialized engine's I/O, profile and upscale factor."""
    check_cuda(cudart.cudaSetDevice(loaded.gpu_index))
    major, minor = get_cuda_compute_capability(loaded.gpu_index)
    engine = loaded.engine

    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outputs = [n for n in names if n not in inputs]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            f"Expected one input and one output tensor, got {inputs} and {outputs}."
        )
    input_name, output_name = inputs[0], outputs[0]

    input_shape = engine.get_tensor_shape(input_name)
    if len(input_shape) != 4:
        raise ValueError(f"Expected an NCHW input tensor, got {input_shape}.")
    min_shape, opt_shape, max_shape = (
        _dims(s) for s in engine.get_tensor_profile_shape(input_name, 0)
    )

    # The scale comes from TensorRT's shape inference at the profile's minimum
    # shape; a user-managed context allocates no activation memory for this.
    with gpu_setup_lock:
        probe = engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
    if probe is None or not probe.set_input_shape(input_name, min_shape):
        raise RuntimeError("Failed to infer the TensorRT engine's output shape.")
    output_shape = _dims(probe.get_tensor_shape(output_name))
    with gpu_setup_lock:
        del probe
    logger.info("TensorRT engine: %s -> %s", min_shape, output_shape)

    in_h, in_w = min_shape[2], min_shape[3]
    out_h, out_w = output_shape[2], output_shape[3]
    if out_h % in_h or out_w % in_w or out_h // in_h != out_w // in_w:
        raise ValueError(
            f"Input {min_shape} -> output {output_shape} is not a uniform integer upscale."
        )

    output_dtype = engine.get_tensor_dtype(output_name)
    precision: Literal["fp32", "fp16", "bf16", "mixed"] = "fp32"
    if input_alignment(input_name) is not None:  # DUAL's, DRFT's or FlashRelay's
        precision = "mixed"
    elif output_dtype == trt.DataType.HALF:
        precision = "fp16"
    elif output_dtype == trt.DataType.BF16:
        precision = "bf16"

    return TensorRTEngineInfo(
        precision=precision,
        input_channels=int(input_shape[1]),
        output_channels=output_shape[1],
        scale=out_h // in_h,
        gpu_architecture=f"sm_{major}{minor}",
        tensorrt_version=trt.__version__,
        has_dynamic_shapes=min_shape != max_shape,
        min_shape=min_shape,
        opt_shape=opt_shape,
        max_shape=max_shape,
    )
