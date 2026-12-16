"""Build a self-contained TensorRT engine from a FlashRelay TensorRT-only ONNX.

The bundled CUDA plugin library (`flashrelay_trt_plugins.dll` on Windows,
`libflashrelay_trt_plugins.so` on Linux) is loaded during engine build and embedded
inside the serialized `.engine` via `config.plugins_to_serialize`. Any TensorRT
runtime on the same TensorRT version can then deserialize and execute the engine
with no external plugin file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .onnx_export import INPUT_NAME, OUTPUT_NAME
from .plugins import plugin_library_path

if TYPE_CHECKING:
    import tensorrt as trt

WORKSPACE_GIB = 8
OPTIMIZATION_LEVEL = 5
OUTPUT = OUTPUT_NAME


def input_name(spec: dict[str, Any]) -> str:
    return str(spec.get("input_name", INPUT_NAME))


def logger(verbose: bool) -> trt.ILogger:
    """TensorRT's messages: errors always, warnings and info with `verbose`."""
    import tensorrt as trt

    shown = trt.ILogger.Severity.INFO if verbose else trt.ILogger.Severity.ERROR

    class _Logger(trt.ILogger):
        def __init__(self) -> None:
            super().__init__()

        def log(self, severity: trt.ILogger.Severity, message: str) -> None:
            if severity <= shown:
                print(f"TensorRT {severity.name.lower()}: {message}", flush=True)

    return _Logger()


def _set_device(gpu: int) -> None:
    try:
        from cuda.bindings import runtime as cudart

        (err,) = cudart.cudaSetDevice(gpu)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"GPU {gpu} cannot be used: {err}")
    except ImportError:
        import torch

        if not torch.cuda.is_available() or gpu < 0 or gpu >= torch.cuda.device_count():
            raise RuntimeError(f"GPU {gpu} cannot be used.")
        torch.cuda.set_device(gpu)


def build_engine(
    onnx_bytes: bytes,
    manifest: dict[str, Any],
    gpu: int,
    profile: tuple[tuple[int, int], ...] | None,
    *,
    verbose: bool,
    plugin_lib: str | Path | None = None,
) -> bytes:
    """Build and serialize a self-contained TensorRT engine with embedded CUDA plugins."""
    import tensorrt as trt

    spec = manifest["specialization"]
    dynamic = bool(spec.get("dynamic", False))
    if dynamic != (profile is not None):
        raise ValueError("Only a dynamic FlashRelay ONNX takes a size profile.")

    _set_device(gpu)
    lib_path = plugin_library_path(plugin_lib)

    log = logger(verbose)
    builder = trt.Builder(log)
    reg = builder.get_plugin_registry()
    if reg.load_library(str(lib_path)) is None:
        raise RuntimeError(f"TensorRT could not load plugin library: {lib_path}")

    network_flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        else 0
    )
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, log)
    if not parser.parse(onnx_bytes):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT could not read the ONNX:\n" + "\n".join(errors))
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise RuntimeError(
            f"Expected 1 input and 1 output in FlashRelay ONNX, got {network.num_inputs} and {network.num_outputs}."
        )

    config = builder.create_builder_config()
    config.builder_optimization_level = OPTIMIZATION_LEVEL
    config.max_aux_streams = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_GIB << 30)
    if hasattr(trt.BuilderFlag, "DIRECT_IO"):
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
    config.plugins_to_serialize = [str(lib_path)]

    image = network.get_input(0)
    image.name = input_name(spec)
    if profile is not None:
        opt_profile = builder.create_optimization_profile()
        # TensorRT 11.4+ returns None on success (TRT 10.x returns bool True); only False indicates rejection.
        if opt_profile.set_shape(image.name, *((1, 3, h, w) for h, w in profile)) is False:
            raise RuntimeError("TensorRT rejected the optimization profile shape range.")
        if config.add_optimization_profile(opt_profile) < 0:
            raise RuntimeError("TensorRT failed to register the optimization profile.")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build the engine (see its errors above).")
    return bytes(serialized)


def gpu_names() -> list[str]:
    """The names of the NVIDIA GPUs CUDA sees, in index order."""
    try:
        from cuda.bindings import runtime as cudart

        error, count = cudart.cudaGetDeviceCount()
        if error != cudart.cudaError_t.cudaSuccess:
            return []
        return [gpu_name(i) for i in range(count)]
    except ImportError:
        import torch

        if not torch.cuda.is_available():
            return []
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def gpu_name(gpu: int) -> str:
    try:
        from cuda.bindings import runtime as cudart

        error, props = cudart.cudaGetDeviceProperties(gpu)
        if error != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"GPU {gpu} cannot be read: {error}")
        return props.name.split(b"\0", 1)[0].decode()
    except ImportError:
        import torch

        return str(torch.cuda.get_device_name(gpu))
