"""Locate and validate the unified FlashRelay SM75..SM120 pure-CUDA TensorRT plugin library."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform

BIN_DIR = Path(__file__).resolve().parent / "bin"
SRC_DIR = Path(__file__).resolve().parent / "src"


def plugin_library_path(explicit: str | Path | None = None) -> Path:
    """Return the platform-appropriate unified FlashRelay TensorRT plugin library (.dll / .so)."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Plugin library not found: {p}")
        return p
    name = "flashrelay_trt_plugins.dll" if platform.system() == "Windows" else "libflashrelay_trt_plugins.so"
    p = (BIN_DIR / name).resolve()
    if not p.is_file():
        raise FileNotFoundError(
            f"Prebuilt plugin library {p} is missing. Rebuild it with:\n"
            f"  python \"{SRC_DIR / 'build_plugins.py'}\" --trt-include <tensorrt-include-dir>"
        )
    return p


def count_exported_creators(lib_path: Path) -> int:
    """Verify the plugin library loads cleanly and returns its TensorRT IPluginCreatorV3One count."""
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.getCreators
    fn.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    fn.restype = ctypes.c_void_p
    nb = ctypes.c_int32(0)
    ptr = fn(ctypes.byref(nb))
    if not ptr or nb.value <= 0:
        raise RuntimeError(f"{lib_path.name} loaded but exported no TensorRT plugin creators.")
    return int(nb.value)
