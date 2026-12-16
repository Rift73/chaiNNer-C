"""Build Engine's engines, kept so that a build of the same inputs is not run again
(a build takes minutes).

An engine is keyed by the SHA-256 of everything its build reads: the ONNX model's
bytes, every build setting, the GPU's name and compute capability, the TensorRT
version and, for a DUAL, DRFT or FlashRelay engine, its plugins' code; and by FORMAT_VERSION, the version
of the record a file holds (a record of another version is never read). Up to
MEMORY_ENGINES engines and `memory_budget()` bytes are kept in memory, the least
recently used dropped first; an engine above the budget is not kept. With the TensorRT "Engine Cache" setting on, they
are also kept as files named `<key>.chainner-c.engine` in its folder, written
atomically (the temporary file of a crashed write goes with the key's next build), up to DISK_BYTES in total, the least recently used removed first (only
files of that name are removed). A file holds the info the build returned (JSON) and
the SHA-256 of the engine before the engine itself, so a hit returns what the build
did; a damaged file is removed and the engine built again, as one that cannot be read.
An RDUAL engine set (rdual_engine_set.py) is one entry under one key, its container kept
in Zstandard.

This module must not import TensorRT (the tests have none).
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from functools import cache
from pathlib import Path
from threading import Lock

import psutil
from compression import zstd
from sanic.log import logger

from ..compressed_file import Compression, compress, decompress
from ..onnx.model import OnnxModel, content_digest
from . import drft, dual, flashrelay
from .model import TensorRTEngine
from .rdual_engine_set import info_from_dict

MEMORY_ENGINES = 4
DISK_BYTES = 16 * 1024**3
SUFFIX = ".chainner-c.engine"
# The record a file holds (_encode): a new layout takes the next version.
FORMAT_VERSION = 1
# The code a DUAL engine's plugins are built from (dual.build_engine's worker), and the
# vendored exporter and model source its graph comes from (dual.export_onnx): an engine
# kept for a model's weights was built from that graph.
_DUAL_PLUGIN_SOURCES = (
    Path(__file__).with_name("dual_aot.py"),
    Path(__file__).with_name("dual_chain_kernels.py"),
    Path(__file__).with_name("dual_dynamic_kernels.py"),
    Path(__file__).with_name("dual_na_kernel.py"),
    Path(__file__).with_name("dual_local_na_kernel.py"),
    Path(__file__).with_name("dual_retrieval_na_kernel.py"),
    Path(__file__).with_name("dual_box_mean_kernel.py"),
    Path(__file__).with_name("dual_row_sum_kernel.py"),
    Path(__file__).with_name("dual_engine_worker.py"),
    dual.VENDOR / "scripts" / "dual_tensorrt" / "kernels.py",
    *(
        dual.VENDOR / "scripts" / "dual_tensorrt" / name
        for name in ("dynamic.py", "export.py", "graph.py", "spec.py")
    ),
    dual.VENDOR / "traiNNer" / "archs" / "dual_arch.py",
)
# What a DRFT engine's build runs besides TensorRT (drft.build_engine's worker)
_DRFT_PLUGIN_SOURCES = (
    drft.PLUGIN_LIBRARY,
    Path(__file__).with_name("drft_engine_worker.py"),
)
# What a FlashRelay engine's build runs besides TensorRT (flashrelay.build_engine's
# worker, and the vendored converter it imports): the plugin library and every Python
# file of the converter
_FLASHRELAY_PLUGIN_SOURCES = (
    flashrelay.PLUGIN_LIBRARY,
    Path(__file__).with_name("flashrelay_engine_worker.py"),
    *sorted(flashrelay.VENDOR.rglob("*.py")),
)


def memory_budget() -> int:
    """The bytes of engines kept in memory: 2 GiB, or a tenth of the RAM if less."""
    return min(2 * 1024**3, psutil.virtual_memory().total // 10)


@cache
def dual_plugin_identity() -> str:
    """The SHA-256 of DUAL's plugin code, its exporter and the Triton that compiles its
    kernels."""
    digest = hashlib.sha256()
    for source in _DUAL_PLUGIN_SOURCES:
        digest.update(source.read_bytes())
    try:
        digest.update(importlib.metadata.version("triton").encode())
    except importlib.metadata.PackageNotFoundError:
        # The DUAL build reports the missing Triton itself.
        pass
    return digest.hexdigest()


@cache
def drft_plugin_identity() -> str:
    """The SHA-256 of DRFT's plugin library and the worker that builds with it."""
    digest = hashlib.sha256()
    for source in _DRFT_PLUGIN_SOURCES:
        # A build without the library fails (drft.plugin_library), so no engine is
        # kept under the identity of a missing one.
        if source.is_file():
            digest.update(source.read_bytes())
    return digest.hexdigest()


@cache
def flashrelay_plugin_identity() -> str:
    """The SHA-256 of FlashRelay's plugin library, its vendored converter and the worker
    that builds with them."""
    digest = hashlib.sha256()
    for source in _FLASHRELAY_PLUGIN_SOURCES:
        # A build without the library fails (flashrelay.plugin_library), so no engine
        # is kept under the identity of a missing one.
        if source.is_file():
            digest.update(source.read_bytes())
    return digest.hexdigest()


def engine_key(
    model: OnnxModel,
    settings: tuple[object, ...],
    gpu_name: str,
    compute_capability: tuple[int, int],
    tensorrt_version: str,
    plugins: str | None,
) -> str:
    """The key of an engine of `model` built with `settings` (every build input) on a
    GPU, by a TensorRT version, with DUAL's, DRFT's or FlashRelay's `plugins` identity (None
    otherwise)."""
    digest = hashlib.sha256(content_digest(model))
    digest.update(
        repr(
            (
                FORMAT_VERSION,
                settings,
                gpu_name,
                tuple(compute_capability),
                tensorrt_version,
                plugins,
            )
        ).encode()
    )
    return digest.hexdigest()


_lock = Lock()
_memory: OrderedDict[str, TensorRTEngine] = OrderedDict()


class _Building:
    """A key's lock, while a call for the key runs or waits: concurrent builds of one
    key build it once."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.calls = 0


_building: dict[str, _Building] = {}


def _remember(key: str, engine: TensorRTEngine) -> None:
    """Keep `engine` in memory, dropping the least recently used beyond the limits."""
    budget = memory_budget()
    with _lock:
        _memory.pop(key, None)
        if len(engine.bytes) > budget:
            return
        _memory[key] = engine
        used = sum(len(e.bytes) for e in _memory.values())
        while len(_memory) > MEMORY_ENGINES or used > budget:
            _, dropped = _memory.popitem(last=False)
            used -= len(dropped.bytes)


def _recalled(key: str) -> TensorRTEngine | None:
    with _lock:
        engine = _memory.get(key)
        if engine is not None:
            _memory.move_to_end(key)
        return engine


def cached_engine(
    key: str, build: Callable[[], TensorRTEngine], directory: str | None
) -> TensorRTEngine:
    """The engine of `key`: kept in memory, read from the Engine Cache `directory`
    (None: off), or built (then kept in both)."""
    with _lock:
        building = _building.setdefault(key, _Building())
        building.calls += 1
    try:
        with building.lock:
            return _cached_engine(key, build, directory)
    finally:
        with _lock:
            building.calls -= 1
            if building.calls == 0:
                del _building[key]


def _cached_engine(
    key: str, build: Callable[[], TensorRTEngine], directory: str | None
) -> TensorRTEngine:
    engine = _recalled(key)
    if engine is not None:
        logger.info("Build Engine: the same build ran before; reusing its engine.")
        return engine
    if directory is not None:
        engine = _read(Path(directory), key)
        if engine is not None:
            logger.info("Build Engine: reusing the engine from the Engine Cache.")
            _remember(key, engine)
            return engine
    engine = build()
    _remember(key, engine)
    if directory is not None:
        _store(Path(directory), key, engine)
    return engine


def forget_engine(key: str, directory: str) -> None:
    """Drop the engine of `key`, whose whole record TensorRT cannot start (a driver update,
    say): its next use builds it again. A file that cannot go is logged."""
    with _lock:
        _memory.pop(key, None)
    path = Path(directory) / f"{key}{SUFFIX}"
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Engine Cache: could not remove %s.", path, exc_info=True)


def _magic() -> bytes:
    return f"chaiNNer-C engine cache {FORMAT_VERSION}\n".encode()


def _encode(engine: TensorRTEngine) -> bytes:
    """The record of an engine: an engine set's container (rdual_engine_set.py) is
    kept in Zstandard; an image engine's info has no `temporal` entry, as before."""
    info = dataclasses.asdict(engine.info)
    if info["temporal"] is None:
        del info["temporal"]
        compression = None
    else:
        compression = Compression.ZSTD
    header = json.dumps(
        {
            "info": info,
            "sha256": hashlib.sha256(engine.bytes).hexdigest(),
            **({} if compression is None else {"compression": compression.value}),
        }
    ).encode()
    body = compress(engine.bytes, compression)
    return _magic() + len(header).to_bytes(8, "little") + header + body


def _decode(data: bytes) -> TensorRTEngine | None:
    """The engine `_encode` wrote, or None for a damaged file."""
    magic = _magic()
    if not data.startswith(magic):
        return None
    start = len(magic) + 8
    end = start + int.from_bytes(data[len(magic) : start], "little")
    try:
        header = json.loads(data[start:end])
        body = data[end:]
        if "compression" in header:
            if header["compression"] != Compression.ZSTD.value:
                return None
            body = decompress(body)
            if body is None:
                return None
        engine = TensorRTEngine(body, info_from_dict(header["info"]))
        digest = header["sha256"]
    except (ValueError, KeyError, TypeError, zstd.ZstdError):
        return None
    if hashlib.sha256(engine.bytes).hexdigest() != digest:
        return None
    return engine


def _read(directory: Path, key: str) -> TensorRTEngine | None:
    path = directory / f"{key}{SUFFIX}"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        # Another program may hold it; the engine written after the build replaces it.
        logger.warning(
            "Engine Cache: could not read %s; building it again.", path, exc_info=True
        )
        return None
    engine = _decode(data)
    if engine is None:
        logger.warning("Engine Cache: %s is damaged; building it again.", path)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Engine Cache: could not remove %s.", path, exc_info=True)
        return None
    try:
        os.utime(path)  # its last use, for the eviction
    except OSError:
        logger.warning(
            "Engine Cache: could not mark %s used; it may be removed first.",
            path,
            exc_info=True,
        )
    return engine


def _store(directory: Path, key: str, engine: TensorRTEngine) -> None:
    """Write `engine` atomically, then remove the least recently used files beyond
    DISK_BYTES. A failure is logged: the build itself succeeded."""
    path = directory / f"{key}{SUFFIX}"
    # A process that crashed while writing this key left its temporary file. One
    # build of a key runs at a time here; another process's write in progress
    # then fails to rename, and is logged there.
    for stray in directory.glob(f"{key}.*.tmp"):
        try:
            stray.unlink()
        except OSError:
            logger.warning("Engine Cache: could not remove %s.", stray, exc_info=True)
    try:
        output = tempfile.NamedTemporaryFile(
            dir=directory, prefix=f"{key}.", suffix=".tmp", delete=False
        )
        temporary = Path(output.name)
        try:
            with output:
                output.write(_encode(engine))
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    except OSError:
        logger.warning("Engine Cache: could not keep %s.", path, exc_info=True)
        return
    try:
        _evict(directory, keep=path)
    except OSError:
        logger.warning("Engine Cache: could not trim %s.", directory, exc_info=True)


def _evict(directory: Path, keep: Path) -> None:
    files = sorted(
        ((p.stat(), p) for p in directory.glob(f"*{SUFFIX}") if p.is_file()),
        key=lambda item: item[0].st_mtime_ns,
    )
    used = sum(stat.st_size for stat, _ in files)
    for stat, path in files:
        if used <= DISK_BYTES:
            break
        if path != keep:
            path.unlink(missing_ok=True)
            used -= stat.st_size
