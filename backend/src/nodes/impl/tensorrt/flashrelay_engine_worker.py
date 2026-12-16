"""Build a FlashRelay TensorRT engine in a child process (flashrelay.py runs it from
backend/src): the ONNX's plugin nodes come from the converter's plugin library, loaded
into this process's plugin registry. The engine does not carry the library (TensorRT
would register it again at every load and refuse the second); processes that load the
engine register it once (flashrelay.load_plugins). The builder settings are the
converter's (its engine.py): a strongly typed network (the ONNX's tensor types give
FP16 inside and FP32 input and output; no precision flag), optimization level 5, no
auxiliary streams, direct I/O where TensorRT has it, one input and one output; the
workspace is Build Engine's (GiB; 0 is the converter's 8).
A dynamic ONNX takes one optimization profile of batch 1, minimum, optimum and maximum
input sizes given as HxW; a fixed one keeps its own size. The input keeps the ONNX's
name (input_aligned_4), which marks the engine as mixed precision when it is loaded and
which Upscale Image's tiler pads to.

    python -m nodes.impl.tensorrt.flashrelay_engine_worker ONNX ENGINE GPU_INDEX
        LIBRARY WORKSPACE_GIB [MIN OPT MAX]
"""

from __future__ import annotations

import sys

from ..pytorch.vosr2_process import end_with_parent


def main(
    onnx_path: str,
    engine_path: str,
    gpu_index: str,
    library: str,
    workspace_gib: str,
    *profile: str,
) -> None:
    import tensorrt as trt
    from cuda.bindings import runtime as cudart

    from vendor.flashrelay_tensorrt.flashrelay_convert.engine import (
        OPTIMIZATION_LEVEL,
        WORKSPACE_GIB,
    )

    (error,) = cudart.cudaSetDevice(int(gpu_index))
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaSetDevice({gpu_index}) failed: {error}")
    # The plugins' creators, which the ONNX parser finds by the nodes' op types
    if trt.get_plugin_registry().load_library(library) is None:
        raise RuntimeError(
            f"TensorRT could not load the FlashRelay plugin library {library}"
        )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise RuntimeError(
            "A FlashRelay ONNX has 1 input and 1 output, this one"
            f" {network.num_inputs} and {network.num_outputs}"
        )
    config = builder.create_builder_config()
    config.builder_optimization_level = OPTIMIZATION_LEVEL
    config.max_aux_streams = 0
    workspace = float(workspace_gib) or WORKSPACE_GIB
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(workspace * (1 << 30))
    )
    if hasattr(trt.BuilderFlag, "DIRECT_IO"):
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
    if profile:
        image = network.get_input(0)
        sizes = [tuple(int(v) for v in size.split("x")) for size in profile]
        optimization = builder.create_optimization_profile()
        optimization.set_shape(image.name, *((1, 3, h, w) for h, w in sizes))
        # TensorRT 11's set_shape returns nothing; a profile it refused is invalid.
        if config.add_optimization_profile(optimization) < 0:
            raise RuntimeError(f"TensorRT refused the profile {' '.join(profile)}")
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT failed to build the FlashRelay engine")
    with open(engine_path, "wb") as file:
        file.write(engine)


if __name__ == "__main__":
    end_with_parent()
    main(*sys.argv[1:])
