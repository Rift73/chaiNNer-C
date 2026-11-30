"""Persistent Kandinsky ImageSR 2.0 tile engines: one per precision and identity, built
in an isolated process on first use and published only after its check passed, with
VOSR's engine-set protocol (vosr2_engine_cache.ensure_engine_set)."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from importlib import metadata
from pathlib import Path
from typing import NoReturn

import psutil
import torch
from sanic.log import logger

from api import NodeContext
from nodes.impl.tensorrt.cache import SharedCache

from . import kandinsky_sr
from .kandinsky_sr import (
    SCALING_FACTOR,
    TRANSFORMER_CONFIG,
    VAE_CONFIG,
    BundlePaths,
    read_configs,
)
from .kandinsky_sr_cache import release_models
from .kandinsky_sr_fp8 import FORMAT as FP8_FORMAT
from .kandinsky_sr_fp8 import read_scales
from .kandinsky_sr_official import FILES, REVISION
from .kandinsky_sr_trt_build import FAILURE
from .kandinsky_sr_trt_execution import NAME, release_tile_session
from .vosr2_engine_cache import (
    compile_worker,
    ensure_engine_set,
    file_hash,
    file_lock,
    identity_key,
    remove_unused_sets,
    write_json,
)
from .vosr2_fp8 import FP8_CAPABILITY
from .vosr2_plan_file import plain

# The model's name in the shared engine-cache messages
MODEL = "Kandinsky ImageSR"
# Raised by hand when what decides an engine changes outside the files hashed below.
FORMAT = 1
ROOTS = {"bf16": "kandinsky-sr-tensorrt-bf16", "fp8": "kandinsky-sr-tensorrt-fp8"}
# In an identity's folder: a build of that identity failed in a way that repeats
# (kandinsky_sr_trt_build.LastingFailure), {"identity": ..., "reason": text}.
FAILED = "failed.json"
# The FP8 table of activation maxima, measured once per checkpoint by
# native/tools/kandinsky_fp8_scales.py and shipped with the application.
SCALES = Path(__file__).with_name("kandinsky_sr_fp8_scales.json")
# The build child's PyTorch allocator cap, in GB (kandinsky_sr_trt_build --memory-cap-gb).
# Uncapped, the allocator keeps freed blocks and the export took the card 15.4 GB above
# its idle use; capped, it gives them back first. Measured (RTX 5090, torch 2.14.1): with
# caps of 13 and 12 GB the export, compile and check pass with the card at most 12.0 GB
# above idle (export 12.0, compile 9.3, check 11.0); with 11.5 GB the export runs out of
# memory. 13 keeps 1.5 GB above the failing cap.
BUILD_MEMORY_CAP_GB = 13
# The GPU memory a build needs free before it starts: the cap, which bounds the export
# and the check (the engine's TensorRT memory, 10.5 GB, is below it).
BUILD_FREE_BYTES = 13_000_000_000
# The PC memory a build needs free before it starts: the build child's peak, measured
# with an RTX 5090 (BF16 23.0 GiB, FP8 17.0 GiB).
BUILD_HOST_BYTES = {"bf16": 23 << 30, "fp8": 17 << 30}
# The disk space a build needs free in the cache's folder: the exported graph's weights
# (BF16, about the BF16 plan's 8.1 GB; not measured) and the plain plan together at the
# end of the compilation (8.1 GB BF16, 4.2 GB FP8), then the plain plan and its
# compressed copy (6.3 GB, 3.4 GB) while it is stored; with 10 % to spare.
BUILD_DISK_BYTES = {"bf16": 18_000_000_000, "fp8": 14_000_000_000}
# The build's time limit, export and check included. Measured on an RTX 5090 with the
# timing cache of an earlier build: BF16 89 s, FP8 117 s. Without that cache VOSR's
# build took 1.7 times as long (163 against 94 s), so about 200 s here; 1200 s leaves
# six times that for a card a few times slower than the 5090 (the 16 GB cards that can
# build) and a slower processor or disk.
BUILD_SECONDS = 1200
# How long a second build of the same precision waits for the first: the whole build
# limit, then 10 minutes for its publication (compressing and hashing the 8.1 GB BF16
# plan, seconds at the measured 1 to 3 GB/s), so a healthy build never times its
# waiter out.
LOCK_SECONDS = BUILD_SECONDS + 600
SOURCE_ROOT = Path(__file__).resolve().parents[3]
# Of kandinsky_sr.py, what reaches an engine or its check: the modules' construction
# and loading, and the tile computation the check compares against. Tiling, blending and
# the node's messages do not.
MODEL_CODE = (
    kandinsky_sr.build_transformer,
    kandinsky_sr.build_vae,
    kandinsky_sr.load_weights,
    kandinsky_sr.load_bundle,
    kandinsky_sr.autocast,
    kandinsky_sr.encode_tile,
    kandinsky_sr.tile_function,
)


def engine_sources(precision: str) -> list[Path]:
    """Every file whose change changes the engine: the vendored model, the export, the
    build (with the builder settings it imports) and, for FP8, the graph edit."""
    here = Path(__file__)
    names = [
        "kandinsky_sr_trt_models.py",
        "kandinsky_sr_trt_build.py",
        "vosr2_trt_compile.py",
    ]
    if precision == "fp8":
        names.append("kandinsky_sr_fp8.py")
    return [
        *sorted((SOURCE_ROOT / "vendor/kandinsky_sr").glob("*.py")),
        *(here.with_name(name) for name in names),
    ]


def model_code() -> str:
    """The SHA-256 of MODEL_CODE's source and of the configuration it is checked
    against."""
    source = "".join(inspect.getsource(code) for code in MODEL_CODE)
    configuration = json.dumps(
        {
            "transformer": TRANSFORMER_CONFIG,
            "vae": VAE_CONFIG,
            "scaling_factor": SCALING_FACTOR,
        },
        sort_keys=True,
    )
    return hashlib.sha256((source + configuration).encode()).hexdigest()


def environment(device: torch.device) -> dict:
    """The versions and the GPU that decide an engine; the driver and torch's CUDA build
    do not."""
    import tensorrt as trt

    properties = torch.cuda.get_device_properties(device)
    return {
        "torch": str(torch.__version__),
        "onnx": metadata.version("onnx"),
        "tensorrt": trt.__version__,
        "gpu": properties.name,
        "capability": [properties.major, properties.minor],
    }


def tile_identity(
    precision: str, environment: dict, scales_sha256: str | None = None
) -> dict:
    """What decides a tile engine of `precision` ("bf16" or "fp8", which takes the
    table's SHA-256), as a JSON value that reads back equal."""
    if precision not in ROOTS or (scales_sha256 is None) != (precision == "bf16"):
        raise ValueError(f"Invalid Kandinsky ImageSR engine precision {precision}.")
    identity = {
        "format": FORMAT,
        "precision": precision,
        "sources": {
            path.relative_to(SOURCE_ROOT).as_posix(): file_hash(path)
            for path in engine_sources(precision)
        },
        "model_code": model_code(),
        # The official files' pins: the node verified them on download.
        "checkpoints": {local: digest for _, local, _, digest in FILES},
        **environment,
    }
    if scales_sha256 is not None:
        identity["fp8"] = {"format": FP8_FORMAT, "scales": scales_sha256}
    return json.loads(json.dumps(identity))


def shipped_scales() -> str:
    """The SHA-256 of the shipped FP8 table, once it is read and checked."""
    if not SCALES.is_file():
        raise RuntimeError(
            "TensorRT FP8 for Kandinsky ImageSR needs its table of scales, "
            f"{SCALES}, which this installation does not have. Select the TensorRT "
            "backend."
        )
    try:
        document = json.loads(SCALES.read_text(encoding="utf-8"))
    except ValueError as error:
        raise RuntimeError(
            f"The Kandinsky ImageSR FP8 table {SCALES} is damaged ({error})."
        ) from error
    read_scales(document, TRANSFORMER_CONFIG["num_visual_blocks"], REVISION)
    return file_hash(SCALES)


def require_disk(root: Path, needed: int, purpose: str) -> None:
    free = shutil.disk_usage(root).free
    if free < needed:
        raise RuntimeError(
            f"Kandinsky ImageSR needs {needed / 1e9:.1f} GB of free disk space for "
            f"{purpose} in {root}; {free / 1e9:.1f} GB is free. Free some space and run "
            "again, or select the PyTorch backend."
        )


def forget_failure(mark: Path) -> None:
    mark.unlink(missing_ok=True)


# The failure marks each node was told of, per precision: the node's Clear action (and
# its leaving the chain) releases its mark, which forgets the failure.
_FAILURES = {precision: SharedCache(forget_failure) for precision in ROOTS}


def remembered_failure(mark: Path, identity: dict) -> str | None:
    """The reason a build of `identity` failed in a way that repeats, if one did."""
    try:
        record = json.loads(mark.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as error:
        logger.warning("Ignoring the damaged build failure mark %s: %s", mark, error)
        mark.unlink(missing_ok=True)
        return None
    if record.get("identity") != identity:
        return None
    return str(record["reason"])


def refuse(
    context: NodeContext,
    precision: str,
    mark: Path,
    label: str,
    reason: str,
    cause: BaseException | None = None,
) -> NoReturn:
    """Report a remembered failure, which the node's Clear action now forgets."""
    with _FAILURES[precision].use(str(mark), context.node_id, lambda: mark):
        pass
    raise RuntimeError(
        f"The Kandinsky ImageSR {label} engine cannot be used on this GPU: {reason}\n"
        "This is remembered for this GPU and this version, so later runs say so at "
        "once instead of building again; the node's Clear action forgets it. The "
        "PyTorch backend still works: select it."
    ) from cause


def ensure_tile_engine(
    context: NodeContext, paths: BundlePaths, device: torch.device, *, fp8: bool
) -> Path:
    """The published set of the tile engine for this GPU, built on first use."""
    read_configs(paths)
    precision = "fp8" if fp8 else "bf16"
    if fp8:
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) < FP8_CAPABILITY:
            raise ValueError(
                "TensorRT FP8 requires an NVIDIA GPU with FP8 support (RTX 40 series "
                f"or newer); {properties.name} does not have it. Select the TensorRT "
                "backend."
            )
    label = f"TensorRT {precision.upper()}"
    root = context.storage_dir / ROOTS[precision]
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(
        root / "compile.lock",
        context,
        "the Kandinsky ImageSR engine cache lock",
        LOCK_SECONDS,
    ):
        identity = tile_identity(
            precision, environment(device), shipped_scales() if fp8 else None
        )
        mark = root / identity_key(identity) / FAILED
        reason = remembered_failure(mark, identity)
        if reason is not None:
            refuse(context, precision, mark, label, reason)

        def compile_into(directory: Path) -> None:
            # The build runs its engine and then the PyTorch models on this GPU: the
            # node's kept engine and models leave it first.
            release_tile_session(context.node_id)
            release_models(context.node_id)
            torch.cuda.empty_cache()
            card = torch.cuda.get_device_properties(device).total_memory
            if card < BUILD_FREE_BYTES:
                raise RuntimeError(
                    f"This GPU has {card / 1e9:.1f} GB of memory, and building the "
                    f"Kandinsky ImageSR {label} engine needs "
                    f"{BUILD_FREE_BYTES / 1e9:.0f} GB of it free: this GPU cannot "
                    "build it. The PyTorch backend still works: select it."
                )
            require_disk(
                root, BUILD_DISK_BYTES[precision], f"building the {label} engine"
            )
            available = psutil.virtual_memory().available
            if available < BUILD_HOST_BYTES[precision]:
                raise RuntimeError(
                    f"Building the Kandinsky ImageSR {label} engine needs about "
                    f"{BUILD_HOST_BYTES[precision] / 2**30:.0f} GiB of free PC memory; "
                    f"{available / 2**30:.1f} GiB is free. Close other programs and "
                    "run again, or select the PyTorch backend."
                )
            try:
                compile_worker(
                    context,
                    "kandinsky_sr_trt_build.py",
                    paths.root,
                    directory,
                    device,
                    label=label,
                    limit=BUILD_SECONDS,
                    arguments=(
                        "--memory-cap-gb",
                        str(BUILD_MEMORY_CAP_GB),
                        *(("--scales", str(SCALES)) if fp8 else ()),
                    ),
                    model=MODEL,
                    free_bytes=BUILD_FREE_BYTES,
                )
            except RuntimeError as error:
                failure = directory / FAILURE
                if not failure.is_file():
                    raise  # it may pass next time: memory, a stop, the time limit
                reason = json.loads(failure.read_text(encoding="utf-8"))["reason"]
                write_json(mark, {"identity": identity, "reason": reason})
                refuse(context, precision, mark, label, reason, error)
            # The compressed plan is written beside the plain one, and is smaller.
            plan = plain(directory, NAME).stat().st_size
            require_disk(root, plan, f"storing the {label} engine")

        try:
            engine = ensure_engine_set(
                context,
                root,
                identity,
                label,
                compile_into,
                stages=(NAME,),
                model=MODEL,
            )
        except BaseException:
            # A plan whose storing failed (a full disk) leaves no part behind.
            for part in mark.parent.glob("*.part"):
                part.unlink(missing_ok=True)
            raise
        remove_unused_sets(root, engine, identity, MODEL)
        return engine
