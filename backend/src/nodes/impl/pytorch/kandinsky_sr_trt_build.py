"""Isolated export, compilation and check of the Kandinsky ImageSR 2.0 tile engine.

One engine per precision: the fused `tile` graph of `kandinsky_sr_trt_models` (BF16),
or that graph with `kandinsky_sr_fp8`'s pairs (FP8, given a table of scales). Run as
`<bundle> <directory> <gpu> <cache> [--scales <table>]` by
`kandinsky_sr_engine_cache.ensure_tile_engine`; it writes `tile.plan` and
`validation.json` into `directory`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tensorrt as trt
    import torch

    from nodes.impl.pytorch.kandinsky_sr_trt_execution import TileSession

# The check tile's seed, as VOSR's stage checks use
SEED = 937
# The check catches a broken engine, not the rounding of another GPU's kernels, so its
# bounds are multiples of the BF16 rounding floor of its input: PyTorch against itself
# with 3000 of the seeded tile's values moved by one BF16 step gives 0.0455 (RTX 5090).
# The BF16 engine against the PyTorch tile on the same GPU: measured 0.0578 on an RTX
# 5090 with TensorRT 11.4 (1.27 times the floor; real tiles 0.008 to 0.021, 1.2 to 1.3
# times their floors). Other GPUs run other kernels; the bound is about three times the
# floor, 2.4 times the measured value.
BF16_RELATIVE_L2 = 0.14
# The FP8 engine against the PyTorch BF16 tile, on the same seeded tile: measured
# 0.138 (RTX 5090, TensorRT 11.4, the shipped table; 3.0 times the floor). FP8 rounds
# far more coarsely, and how much depends on the GPU's FP8 kernels: the bound is about
# six times the floor, twice the measured value. A GPU that still exceeds a bound is
# told so at once on later runs (LastingFailure), not rebuilt.
FP8_RELATIVE_L2 = 0.27
# Written into the build directory when the build fails in a way that repeats on this
# GPU with this version (LastingFailure): {"reason": text}.
FAILURE = "failure.json"
# The fused graph holds the whole VAE at 1024 pixels: VOSR's large VAE stages needed
# 12 GiB of builder workspace ("Could not find any implementation" with 2 GiB).
WORKSPACE = 12 << 30


class LastingFailure(RuntimeError):
    """A build failure that a new build on this GPU with this version would repeat: the
    engine failing its check, TensorRT refusing the graph or this GPU unable to run the
    engine. Not one that may pass next time (memory, a stop, the time limit)."""


ONNX_LAYER = re.compile(r"\[ONNX Layer: ([^\]]+)\]")


def attention_fusion(softmaxes: list[str], layers: list[dict], blocks: int) -> dict:
    """Which attentions of the compiled graph TensorRT fused, as a record: `softmaxes`
    are the graph's Softmax nodes (one per attention), `layers` the engine inspector's
    layers at DETAILED verbosity, whose Metadata names the ONNX nodes each layer
    computes. Recording only: the check decides whether the engine is accurate.

    An attention is fused when the layer that computes its Softmax also computes both
    of its MatMuls (the scores and the product with the value): one kernel, which keeps
    the scores in float32 inside. On an RTX 5090 with TensorRT 11.4 the transformer's
    50 are: a `kgen` layer `_gemm_mha_v2_myl0_<n>`, tactic `_gemm_mha_v2_0x<hash>`,
    holding MatMul, Mul (the scale), Softmax and MatMul. The VAE's two are not: a BF16
    scores GEMM, a softmax layer of its own (`__myl_MulMaxrSubExpSumDiv`, BF16 in and
    out) and a BF16 product GEMM.
    """
    transformer = [name for name in softmaxes if name.startswith("/transformer/")]
    vae = [name for name in softmaxes if not name.startswith("/transformer/")]
    if len(transformer) != blocks or len(vae) != 2:
        raise LastingFailure(
            f"Expected {blocks} transformer and 2 VAE attentions in the graph, found "
            f"{len(transformer)} and {len(vae)}."
        )
    holders = {}
    for layer in layers:
        for node in ONNX_LAYER.findall(str(layer.get("Metadata", ""))):
            holders[node] = layer
    tactics: dict[str, int] = {}

    def fused(softmax: str) -> bool:
        layer = holders.get(softmax)
        if layer is None:
            raise LastingFailure(f"No engine layer computes {softmax}.")
        scope = softmax.rsplit("/", 1)[0] + "/"
        # The attention's own MatMuls, not those of its projections (to_q/MatMul)
        products = [
            node
            for node in ONNX_LAYER.findall(str(layer["Metadata"]))
            if node.startswith(scope)
            and "/" not in node[len(scope) :]
            and node[len(scope) :].startswith("MatMul")
        ]
        if len(products) < 2:
            return False
        # The kernel family, without the hash of its variant
        tactic = str(layer.get("TacticName", layer.get("Name", ""))).split("_0x")[0]
        tactics[tactic] = tactics.get(tactic, 0) + 1
        return True

    transformer_fused = sum(fused(name) for name in transformer)
    vae_fused = sum(fused(name) for name in vae)
    return {
        "transformer_fused": transformer_fused,
        "transformer_unfused": len(transformer) - transformer_fused,
        "vae_fused": vae_fused,
        "vae_unfused": len(vae) - vae_fused,
        "fused_tactics": tactics,
    }


@dataclass
class Attempt:
    """One exported, compiled and checked form of the VAE's attention: its fusion
    record, its check records, and the check's verdict (None when it passed)."""

    vae_attention: str
    fusion: dict
    records: list[dict]
    failure: LastingFailure | None


def choose_form(attempt: Callable[[str], Attempt], forms: tuple[str, ...]) -> Attempt:
    """The engine to publish. The approved form, BF16 scores, is built once; only when
    its check fails while TensorRT left a VAE attention unfused (BF16 scores and softmax
    between two GEMMs) is it built again with float32 VAE scores. A failure of both
    names both; a failed check with every VAE attention fused fails as it is. `forms`
    are kandinsky_sr_trt_models.VAE_ATTENTION."""
    first = attempt(forms[0])
    report_fusion(first)
    if first.failure is None:
        return first
    if not first.fusion["vae_unfused"]:
        raise first.failure
    print(
        "The BF16-scores engine failed its check with the VAE's attention unfused: "
        "building it again with float32 VAE scores.",
        flush=True,
    )
    second = attempt(forms[1])
    report_fusion(second)
    if second.failure is None:
        return second
    raise LastingFailure(
        f"With BF16 scores: {first.failure} With float32 scores: {second.failure}"
    ) from second.failure


def report_fusion(attempt: Attempt) -> None:
    """The attempt's fusion record into the build log, and a line when TensorRT left a
    transformer attention unfused."""
    record = {"vae_attention": attempt.vae_attention, "attention": attempt.fusion}
    print(json.dumps(record), flush=True)
    unfused = attempt.fusion["transformer_unfused"]
    if unfused:
        print(
            f"TensorRT left {unfused} of the transformer's attentions unfused: the "
            "engine will be slower than measured; its check decides its accuracy.",
            flush=True,
        )


def inspected_layers(session: TileSession, trt: ModuleType) -> list[dict]:
    """The engine inspector's layers of the session's engine (DETAILED verbosity),
    without keeping a reference to the engine."""
    engine = session.engine
    if engine is None:
        raise RuntimeError("The Kandinsky ImageSR check session is closed.")
    information = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    return json.loads(information)["Layers"]


def compile_tile(
    graph: Path, plan: Path, logger: trt.ILogger, timing: Path, errors: list[str]
) -> None:
    """Strongly typed: the graph's own types and Q/DQ pairs decide every precision. VOSR's
    builder settings (vosr2_trt_compile.compile_stage) for one static graph: every input
    has a fixed shape, so the network's own profile is its only one. `errors` holds the
    errors `logger` has logged."""
    import tensorrt as trt

    from nodes.impl.pytorch.vosr2_trt_compile import (
        store_timing_cache,
        use_timing_cache,
    )

    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    reader = trt.OnnxParser(network, logger)
    if not reader.parse_from_file(str(graph)):
        raise LastingFailure(
            "TensorRT could not read the exported graph: "
            + "\n".join(reader.get_error(i).desc() for i in range(reader.num_errors))
        )
    config = builder.create_builder_config()
    cache = use_timing_cache(config, timing)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE)
    config.builder_optimization_level = 3
    config.max_aux_streams = 0
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
    # The ONNX nodes behind each engine layer, which attention_fusion reads. It names
    # layers in the plan; the kernels stay as they are (the profiled plan of this
    # setting gave the product build's relative L2, 0.05780414, on an RTX 5090).
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        message = "TensorRT could not build the engine: " + "; ".join(errors)
        # Memory may be free next time; anything else TensorRT refuses again.
        if any("memory" in error.lower() for error in errors):
            raise RuntimeError(message)
        raise LastingFailure(message)
    # Written from TensorRT's buffer: a copy of a plan this size would double the
    # process's memory.
    with plan.open("wb") as file:
        file.write(memoryview(serialized))
    del serialized
    # Kept after the build, so that a failed check keeps what it measured.
    store_timing_cache(cache, timing)


def check_tile(
    size: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """A seeded tile as `upscale_tiles` passes one at 4x: a quarter-size picture of
    noise, enlarged bicubically and clamped, so that it is smooth like an enlargement."""
    import torch
    from torch.nn import functional

    small = torch.rand((1, 3, size // 4, size // 4), generator=generator)
    tile = functional.interpolate(
        small, size=(size, size), mode="bicubic", align_corners=False
    )
    return tile.clamp(0.0, 1.0).to(device)


def check_rows(timesteps: tuple[float, ...]) -> list[tuple[int, float]]:
    """The table rows the check compares, (index, timestep): the default creativity at
    4x, and the largest timestep, the row farthest from it."""
    from nodes.impl.pytorch.kandinsky_sr import (
        DEFAULT_CREATIVITY,
        creativity_timestep,
        timestep_index,
    )

    rows: list[tuple[int, float]] = []
    for timestep in (creativity_timestep(4, DEFAULT_CREATIVITY), max(timesteps)):
        index = timestep_index(timesteps, timestep)
        if index not in (row for row, _ in rows):
            rows.append((index, timestep))
    return rows


def cap_memory(device: torch.device, gigabytes: float) -> None:
    """Cap PyTorch's allocator in this process at `gigabytes` (1e9 bytes): it then gives
    its cached free blocks back before an allocation fails, so the smallest cap at which
    a build passes is what the build needs. TensorRT's own allocations are not counted."""
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    fraction = gigabytes * 1e9 / total
    if not 0 < fraction <= 1:
        raise ValueError(
            f"Invalid build memory cap {gigabytes} GB for a {total / 1e9:.1f} GB GPU."
        )
    torch.cuda.set_per_process_memory_fraction(fraction, device)


def verify(
    actual: torch.Tensor,
    repeated: torch.Tensor,
    relative: float,
    precision: str,
    bound: float,
) -> None:
    """The check's verdict on the engine's tile, its repeat and its relative L2 against
    PyTorch: finite, repeatable and within `bound`."""
    import torch

    if not bool(torch.isfinite(actual).all()):
        raise LastingFailure(f"The Kandinsky ImageSR {precision} engine is not finite.")
    if not torch.equal(actual, repeated):
        raise LastingFailure(
            f"The Kandinsky ImageSR {precision} engine gave two results for one tile."
        )
    if relative > bound:
        raise LastingFailure(
            f"Kandinsky ImageSR {precision} numerical check failed: relative L2 "
            f"{relative} against PyTorch, above {bound}."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("gpu", type=int)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--scales", type=Path)
    # For measuring what a build needs: PyTorch's share of the GPU, in GB, capped
    # (cap_memory).
    parser.add_argument("--memory-cap-gb", type=float)
    args = parser.parse_args()
    try:
        build(args)
    except LastingFailure as failure:
        (args.directory / FAILURE).write_text(
            json.dumps({"reason": str(failure)}), encoding="utf-8"
        )
        raise


def build(args: argparse.Namespace) -> None:
    """The export, the compilation and the check that main's arguments name."""
    if os.name == "nt":
        ctypes.WinDLL("C:/Windows/System32/msvcp140.dll")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from nodes.impl.pytorch.vosr2_process import end_with_parent

    end_with_parent()
    import onnx
    import tensorrt as trt
    import torch

    from nodes.impl.pytorch.kandinsky_sr import (
        BundlePaths,
        load_bundle,
        read_configs,
        tile_function,
    )
    from nodes.impl.pytorch.kandinsky_sr_fp8 import (
        quantize_graph,
        read_scales,
        weight_maxima,
    )
    from nodes.impl.pytorch.kandinsky_sr_official import REVISION
    from nodes.impl.pytorch.kandinsky_sr_trt_execution import (
        NAME,
        EngineMemoryError,
        TileSession,
    )
    from nodes.impl.pytorch.kandinsky_sr_trt_models import (
        VAE_ATTENTION,
        declare_export_process,
        export_graph,
    )
    from nodes.impl.pytorch.vosr2_plan_file import plain
    from nodes.impl.pytorch.vosr2_trt_compile import report_stage, timing_cache
    from vendor.kandinsky_sr.transformer import KandinskyImageSRTransformer
    from vendor.kandinsky_sr.vae import AutoencoderKL

    # This process runs only the export, the build and the check.
    declare_export_process()
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    if args.memory_cap_gb is not None:
        cap_memory(device, args.memory_cap_gb)
    timing = timing_cache(args.cache, device)
    errors: list[str] = []

    class Logger(trt.ILogger):
        """TensorRT's warnings and errors into the build log; its errors also kept,
        for the verdict on a failed build."""

        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, severity: trt.ILogger.Severity, msg: str) -> None:
            if severity in (trt.ILogger.INTERNAL_ERROR, trt.ILogger.ERROR):
                errors.append(msg)
            if severity in (
                trt.ILogger.INTERNAL_ERROR,
                trt.ILogger.ERROR,
                trt.ILogger.WARNING,
            ):
                print(f"[TensorRT] {msg}", flush=True)

    logger = Logger()
    paths = BundlePaths(args.bundle)
    _, config, _ = read_configs(paths)
    precision = "BF16" if args.scales is None else "FP8"
    total = 3 if args.scales is None else 4
    step = 1

    report_stage(step, total, "Exporting the BF16 tile graph")
    maxima = (
        None
        if args.scales is None
        else read_scales(
            json.loads(args.scales.read_text(encoding="utf-8")),
            config["num_visual_blocks"],
            REVISION,
        )
    )
    # One copy of the weights, loaded from the checkpoint onto the GPU and converted
    # there for the export, which traces on the GPU and writes the graph's weights to
    # tile.onnx.data a tensor at a time.
    transformer, vae = load_bundle(paths, device)
    # The check's reference, computed first: the export converts the modules in place,
    # and the check then needs no second load of the models.
    size = config["baked_latent_size"] * 8
    rows = check_rows(tuple(config["baked_timesteps"]))
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    pixels = check_tile(size, generator, device)
    with torch.inference_mode():
        expected = [
            tile_function(transformer, vae, timestep)(
                pixels, torch.tensor([index], device=device)
            )
            for index, timestep in rows
        ]
    torch.cuda.empty_cache()
    graph = args.directory / f"{NAME}.onnx"
    data = graph.with_name(graph.name + ".data")
    plan = plain(args.directory, NAME)
    models: tuple[KandinskyImageSRTransformer, AutoencoderKL] | None = (
        transformer,
        vae,
    )
    del transformer, vae
    bound = BF16_RELATIVE_L2 if args.scales is None else FP8_RELATIVE_L2

    def attempt(vae_attention: str) -> Attempt:
        """Export, compile and check the tile with the VAE's attention in this form."""
        nonlocal models
        if models is None:
            report_stage(1, total, "Exporting again, the VAE's scores in float32")
            models = load_bundle(paths, device)
        try:
            # Before the export, which a weight FP8 cannot scale would waste.
            channel_maxima = None if maxima is None else weight_maxima(models[0])
        except ValueError as error:
            raise LastingFailure(str(error)) from error
        export_graph(NAME, *models, torch.bfloat16, graph, vae_attention)
        # The PyTorch copy leaves the GPU before TensorRT builds.
        models = None
        torch.cuda.empty_cache()
        compiled = graph
        graphs = [graph]
        step = 1
        if maxima is not None and channel_maxima is not None:
            step += 1
            report_stage(step, total, "Inserting the FP8 scales")
            # The edit reads the graph's structure only; its weights stay in their
            # file, which the FP8 graph names too.
            model = onnx.load(graph, load_external_data=False)
            quantize_graph(model, maxima, channel_maxima)
            compiled = args.directory / f"{NAME}-fp8.onnx"
            onnx.save_model(model, compiled)
            graphs.append(compiled)
            del model

        step += 1
        report_stage(step, total, f"Compiling the {precision} tile engine")
        compile_tile(compiled, plan, logger, timing, errors)
        softmaxes = [
            node.name
            for node in onnx.load(compiled, load_external_data=False).graph.node
            if node.op_type == "Softmax"
        ]
        for path in (*graphs, data):
            path.unlink()
        torch.cuda.empty_cache()

        report_stage(
            total, total, f"Checking the {precision} tile engine against PyTorch"
        )
        try:
            session = TileSession(plan, device, config["baked_latent_size"])
        except (EngineMemoryError, torch.OutOfMemoryError):
            raise
        except RuntimeError as error:
            # The engine just built does not load or run here.
            raise LastingFailure(
                f"This GPU cannot run the {precision} engine built for it: {error}"
            ) from error
        try:
            # No name holds the engine past the session: its weights stay in host
            # memory while it lives (8.1 GB BF16), which a second export would add to.
            layers = inspected_layers(session, trt)
            fusion = attention_fusion(softmaxes, layers, config["num_visual_blocks"])
            results = []
            with torch.inference_mode():
                for index, _ in rows:
                    indices = torch.tensor([index], device=device)
                    actual = session(pixels, indices).clone()
                    repeated = session(pixels, indices).clone()
                    results.append((actual, repeated))
                torch.cuda.synchronize(device)
        finally:
            session.close()
        torch.cuda.empty_cache()
        records = []
        failure = None
        for (index, _), reference, (actual, repeated) in zip(
            rows, expected, results, strict=True
        ):
            relative = float(
                torch.linalg.vector_norm(actual - reference)
                / torch.linalg.vector_norm(reference).clamp_min(1e-9)
            )
            record = {
                "engine": NAME,
                "precision": precision.lower(),
                "relative_l2": relative,
                "bound": bound,
                "reference": "pytorch-bf16",
                "seed": SEED,
                "index": index,
                "vae_attention": vae_attention,
                "attention": fusion,
            }
            print(json.dumps(record), flush=True)
            records.append(record)
            try:
                verify(actual, repeated, relative, precision, bound)
            except LastingFailure as error:
                failure = failure or error
        return Attempt(vae_attention, fusion, records, failure)

    records = choose_form(attempt, VAE_ATTENTION).records
    with plan.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    (args.directory / "validation.json").write_text(
        json.dumps({"engines": {NAME: digest}, "checks": records}, indent=2),
        encoding="utf-8",
    )
    print(f"The Kandinsky ImageSR {precision} tile engine passed its check", flush=True)


if __name__ == "__main__":
    main()
