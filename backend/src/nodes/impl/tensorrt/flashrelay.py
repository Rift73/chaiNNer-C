"""FlashRelay's TensorRT path: the converter vendored from the FlashRelay repository
(vendor/flashrelay_tensorrt, see its README.md) exports the TensorRT-only ONNX in a child
process (flashrelay_export_worker.py), and Build Engine builds it in another
(flashrelay_engine_worker.py) with the converter's plugin library
(flashrelay_trt_plugins.dll, on Linux libflashrelay_trt_plugins.so). Engines do not carry
the library: an engine that carries one registers it at every load, and TensorRT refuses
the second registration in a process. Every process that loads engines registers the
library once (load_plugins), as for DRFT's. A system that cannot load the library (on
Linux it needs glibc LINUX_GLIBC, newer than the package's floor) keeps every other
engine; Build Engine and a FlashRelay engine's load then refuse with the reason
(require_plugins), and Use TensorRT Engine runs the model on PyTorch, saying why."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sanic.log import logger

from vendor.flashrelay_tensorrt.flashrelay_convert.sizes import (
    ALIGNMENT,
    MIN_SIDE,
    check_indexing,
)

from . import dual

if TYPE_CHECKING:
    import onnx

    from api import NodeContext

# The converter's package (backend/src/vendor/flashrelay_tensorrt/flashrelay_convert)
VENDOR = dual.SOURCE / "vendor" / "flashrelay_tensorrt" / "flashrelay_convert"
# The converter's manifest key (its onnx_export.MANIFEST_KEY), in the ONNX's metadata.
METADATA_KEY = "flashrelay.tensorrt.export"
# The architecture's int32 marker in a version 2 state: [version, slow gains folded,
# weight norms folded]
SCHEMA_KEY = "_flashrelay_schema"
# The converter's prebuilt plugin library
PLUGIN_LIBRARY = (
    VENDOR
    / "plugins"
    / "bin"
    / (
        "flashrelay_trt_plugins.dll"
        if sys.platform == "win32"
        else "libflashrelay_trt_plugins.so"
    )
)
# The oldest glibc the Linux library loads with (native/tools/check_glibc.py)
LINUX_GLIBC = (2, 34)
# A plugin every FlashRelay engine runs (the tail's), named in the engine's bytes
ENGINE_MARK = b"RelayRefineTailOutSource_TRT"


def export_manifest(model: bytes | onnx.ModelProto) -> dict[str, Any] | None:
    """The converter's manifest of a FlashRelay TensorRT ONNX (its bytes or the parsed
    model); None for any other model."""
    import onnx

    if isinstance(model, bytes):
        model = onnx.load_from_string(model)
    for entry in model.metadata_props:
        if entry.key == METADATA_KEY:
            return json.loads(entry.value)
    return None


def plugin_library() -> Path:
    """The plugin library an engine build loads, or an error that says it is missing."""
    if not PLUGIN_LIBRARY.is_file():
        raise RuntimeError(
            f"The FlashRelay TensorRT plugin library {PLUGIN_LIBRARY} is missing: this"
            " build was made without it. Use the PyTorch backend."
        )
    return PLUGIN_LIBRARY


@lru_cache(maxsize=1)
def load_plugins() -> str | None:
    """Register the plugin library's creators in this process's TensorRT plugin
    registry, once, before any engine is deserialized (engine_info.deserialize_engine,
    runner.load_tensorrt). A build without the library registers nothing; FlashRelay
    engines then fail to deserialize, other engines are unaffected. A library this
    system cannot load is left out the same way: returns why (logged once as a
    warning), None otherwise."""
    import tensorrt

    if not PLUGIN_LIBRARY.is_file():
        return None
    # TensorRT returns None for a library it cannot load, and says nothing of why.
    if tensorrt.get_plugin_registry().load_library(str(PLUGIN_LIBRARY)) is not None:
        return None
    reason = unloadable_reason()
    logger.warning(
        "The FlashRelay TensorRT plugin library %s cannot be loaded (%s): FlashRelay"
        " engines run only on the PyTorch backend here; other engines are unaffected.",
        PLUGIN_LIBRARY,
        reason,
    )
    return reason


def unloadable_reason() -> str:
    """Why the system cannot load the plugin library: an older glibc than the Linux
    library needs, else the system loader's own message."""
    if sys.platform == "linux":
        # "glibc 2.31"; None on a C library other than glibc
        libc = os.confstr("CS_GNU_LIBC_VERSION")
        if libc is not None:
            version = libc.split()[-1]
            if tuple(int(v) for v in version.split(".")[:2]) < LINUX_GLIBC:
                need = ".".join(map(str, LINUX_GLIBC))
                return f"it needs glibc {need} or newer, this system has {version}"
    try:
        ctypes.CDLL(str(PLUGIN_LIBRARY))
    except OSError as error:
        return str(error)
    return "TensorRT could not register it"


def require_plugins() -> None:
    """Refuse a FlashRelay engine's build or load where the plugin library cannot be
    loaded, with the reason."""
    reason = load_plugins()
    if reason is not None:
        raise RuntimeError(
            "On this system the FlashRelay TensorRT library cannot be loaded"
            f" ({reason}). Run the model on PyTorch instead."
        )


Size = tuple[int, int]


def export_onnx(
    state_dict: dict[str, Any],
    size: Size | None,
    *,
    context: NodeContext | None = None,
) -> bytes:
    """The TensorRT-only ONNX of a loaded FlashRelay x2 model's state dict (the model
    library prepares it for export: slow gains and weight norms folded), by the vendored
    converter's export_onnx in flashrelay_export_worker.py (a child process on the CPU),
    with its manifest (METADATA_KEY) in the metadata: for one input size (height,
    width), or for every size (None). The architecture version is the state's
    SCHEMA_KEY marker's (version 2 has one; a state without one is version 1)."""
    from safetensors.torch import save_file

    if any(key.endswith(".wn_gain") for key in state_dict):
        raise ValueError(
            "This FlashRelay state dict has unfolded weight norms (.wn_gain): it is not"
            " the state of a loaded FlashRelay model prepared for export."
        )
    arch_version = 1
    if SCHEMA_KEY in state_dict:
        # [version, slow gains folded, weight norms folded]
        version, *folded = (int(v) for v in state_dict[SCHEMA_KEY].reshape(-1))
        if version not in (1, 2) or folded != [1, 1]:
            raise ValueError(
                f"This FlashRelay state dict's marker {SCHEMA_KEY} says version"
                f" {version}, folded {folded}: it is not the state of a loaded"
                " FlashRelay model prepared for export."
            )
        arch_version = version
    if size is not None:
        check_profile(size, size, size)
    with tempfile.TemporaryDirectory(prefix="chaiNNer-flashrelay-export-") as temporary:
        checkpoint = Path(temporary) / "model.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in state_dict.items()},
            str(checkpoint),
        )
        output = Path(temporary) / "model.onnx"
        dual.run_child(
            [
                "-m",
                "nodes.impl.tensorrt.flashrelay_export_worker",
                str(checkpoint),
                str(output),
                str(arch_version),
                *(() if size is None else (f"{size[0]}x{size[1]}",)),
            ],
            "FlashRelay export",
            dual.SOURCE,
            context,
            cpu_only=True,
        )
        return output.read_bytes()


def check_profile(low: Size, opt: Size, high: Size) -> None:
    """Refuse a FlashRelay (height, width) profile, or one size three times for a fixed
    export, that the converter does not take: sizes must be multiples of 4 px, at least
    32 px on each side, within the plugins' 32-bit indexing and CUDA grid limits (its
    sizes.py), and ordered. A fixed ONNX's engine keeps the ONNX's size."""
    for name, (h, w) in (("minimum", low), ("optimal", opt), ("maximum", high)):
        what = f"A FlashRelay engine's {name} size"
        if h % ALIGNMENT or w % ALIGNMENT:
            raise ValueError(
                f"{what} must be a multiple of {ALIGNMENT} px (got {h}x{w})."
            )
        if h < MIN_SIDE or w < MIN_SIDE:
            raise ValueError(
                f"{what} must be at least {MIN_SIDE} px on each side (got {h}x{w})."
            )
        check_indexing(f"The {name} size", (h, w))
    if not (low[0] <= opt[0] <= high[0] and low[1] <= opt[1] <= high[1]):
        raise ValueError(
            "A dynamic FlashRelay engine needs minimum <= optimal <= maximum sizes."
        )


def build_engine(
    onnx_bytes: bytes,
    gpu_index: int,
    profile: tuple[Size, Size, Size] | None,
    *,
    workspace_gib: float,
    context: NodeContext | None = None,
) -> bytes:
    """A TensorRT engine of a FlashRelay ONNX, for a (minimum, optimal, maximum)
    (height, width) profile of a dynamic ONNX (see check_profile) or None for a fixed
    one, referencing the plugin library's plugins, built in flashrelay_engine_worker.py
    (a child process: the library's plugins register there, never in this process) with
    the converter's builder settings and a workspace of `workspace_gib` (0: the
    converter's)."""
    library = plugin_library()
    require_plugins()
    sizes = [] if profile is None else [f"{h}x{w}" for h, w in profile]
    with tempfile.TemporaryDirectory(prefix="chainner-flashrelay-engine-") as temporary:
        model = Path(temporary) / "model.onnx"
        model.write_bytes(onnx_bytes)
        engine = Path(temporary) / "model.engine"
        dual.run_child(
            [
                "-m",
                "nodes.impl.tensorrt.flashrelay_engine_worker",
                str(model),
                str(engine),
                str(gpu_index),
                str(library),
                str(workspace_gib),
                *sizes,
            ],
            "FlashRelay engine build",
            dual.SOURCE,
            context,
        )
        return engine.read_bytes()


__all__ = [
    "METADATA_KEY",
    "PLUGIN_LIBRARY",
    "SCHEMA_KEY",
    "build_engine",
    "check_profile",
    "export_manifest",
    "export_onnx",
    "load_plugins",
    "plugin_library",
    "require_plugins",
    "unloadable_reason",
]
