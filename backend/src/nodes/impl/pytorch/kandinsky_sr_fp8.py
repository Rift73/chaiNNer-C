"""8-bit float (E4M3) for the Kandinsky ImageSR 2.0 transformer graph.

A small table of activation maxima, captured once per checkpoint, turns the BF16
`transformer` or `tile` graph of `kandinsky_sr_trt_models` into an FP8 graph:
quantize/dequantize pairs on both operands of the matrix product of each block's
six learned linear layers and of its two attention products. Everything else (patch
embedding, output layer, norms, tables, the VAE) keeps its precision. Scales map the
maximum to the largest E4M3 value: one scalar per activation from the table, one per
output channel for weights, computed from the weights themselves on their device
before export (`weight_maxima`), so that the edit never loads a graph's weights.

Measured on an RTX 5090 (TensorRT 11.4): the attention in FP8 stays one fused kernel
per block, 7 % off the tile against FP8 on the linear layers alone, with relative L2
against PyTorch 1.06 to 1.14 times theirs on real tiles. The decoder's convolutions
in FP8 were 8 % faster but cost 0.8 to 4.5 dB on 4x pictures, and stay BF16.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager

import ml_dtypes
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import functional
from torch.utils.hooks import RemovableHandle

from vendor.kandinsky_sr.transformer import KandinskyImageSRTransformer

from .kandinsky_sr import autocast

# 2: the table also holds the attention operands.
FORMAT = 2
FP8_MAX = 448.0
# The smallest maximum whose scale (maximum / 448) is a normal BF16 value: below it the
# scale rounds towards zero and its quantized values to infinity or NaN.
SMALLEST_MAXIMUM = FP8_MAX * float(torch.finfo(torch.bfloat16).tiny)
OPSET = 21
LAYERS = (
    "self_attention.to_query",
    "self_attention.to_key",
    "self_attention.to_value",
    "self_attention.out_layer",
    "feed_forward.in_layer",
    "feed_forward.out_layer",
)


# The operands of each block's two attention products with a maximum in the table: the
# query and the key after their norm and rotary step, and the value. The attention
# weights between the products are a softmax, at most 1.
ATTENTION_OPERANDS = ("attention_query", "attention_key", "attention_value")
SOFTMAX_MAXIMUM = 1.0


def layer_names(blocks: int) -> list[str]:
    """The quantized linear layers."""
    return [
        f"visual_transformer_blocks.{block}.{layer}"
        for block in range(blocks)
        for layer in LAYERS
    ]


def table_names(blocks: int) -> list[str]:
    """Every maximum of the table: the linear layers' inputs, then the attention
    operands."""
    return layer_names(blocks) + [
        f"visual_transformer_blocks.{block}.self_attention.{operand}"
        for block in range(blocks)
        for operand in ATTENTION_OPERANDS
    ]


@contextmanager
def input_maxima(modules: dict[str, nn.Module]) -> Iterator[dict[str, float]]:
    """The maximum absolute first input of each module while the block runs, by name;
    the hooks are removed afterwards, also on failure."""
    maxima: dict[str, float] = {}

    def recorder(name: str):
        def record(_: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            _record(maxima, name, args[0])

        return record

    handles: list[RemovableHandle] = [
        module.register_forward_pre_hook(recorder(name))
        for name, module in modules.items()
    ]
    try:
        yield maxima
    finally:
        for handle in handles:
            handle.remove()


def _record(maxima: dict[str, float], name: str, tensor: torch.Tensor) -> None:
    value = float(tensor.detach().abs().amax().float())
    if not math.isfinite(value):
        raise ValueError(f"The input of {name} is not finite.")
    maxima[name] = max(maxima.get(name, value), value)


@contextmanager
def _attention_maxima(
    transformer: KandinskyImageSRTransformer, maxima: dict[str, float]
) -> Iterator[None]:
    """Records the query, key and value that each block's attention receives: the
    attention function is replaced process-wide for the block, as the export's forms
    replace it (kandinsky_sr_trt_models.export_forms)."""
    product = functional.scaled_dot_product_attention
    current: list[str] = []

    def enter(prefix: str):
        def hook(_: nn.Module, __: tuple[torch.Tensor, ...]) -> None:
            current[:] = [prefix]

        return hook

    # Attention outside the blocks (the VAE's) passes through unrecorded.
    def leave(_: nn.Module, __: tuple[torch.Tensor, ...], ___: torch.Tensor) -> None:
        current.clear()

    # The model calls attention with its three operands only (both its own and the
    # VAE's); any other argument fails here rather than being dropped.
    def attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        for prefix in current:
            for operand, tensor in zip(ATTENTION_OPERANDS, (query, key, value)):
                _record(maxima, f"{prefix}.{operand}", tensor)
        return product(query, key, value)

    handles = []
    for index in range(len(transformer.visual_transformer_blocks)):
        prefix = f"visual_transformer_blocks.{index}.self_attention"
        module = transformer.get_submodule(prefix)
        handles.append(module.register_forward_pre_hook(enter(prefix)))
        handles.append(module.register_forward_hook(leave))
    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = product
        for handle in handles:
            handle.remove()


def capture_scales(
    transformer: KandinskyImageSRTransformer,
    samples: Iterable[tuple[torch.Tensor, torch.Tensor]],
    revision: str,
) -> dict:
    """The maximum absolute input of every quantized layer and attention operand over
    `samples`, as the transformer sees them in `upscale`: (latent shaped
    (1, 1, H, W, 16), row index), evaluated under the same autocast. Returns a
    JSON-serializable table."""
    blocks = len(transformer.visual_transformer_blocks)
    names = table_names(blocks)
    linear = {name: transformer.get_submodule(name) for name in layer_names(blocks)}
    weight = transformer.visual_embeddings.in_layer.weight
    with ExitStack() as stack:
        maxima = stack.enter_context(input_maxima(linear))
        stack.enter_context(_attention_maxima(transformer, maxima))
        with torch.inference_mode(), autocast(weight.device, weight.dtype):
            for latent, index in samples:
                transformer(latent.to(dtype=weight.dtype), index)
    table = {
        "format": FORMAT,
        "revision": revision,
        "layers": len(names),
        "maxima": {name: maxima[name] for name in names if name in maxima},
    }
    read_scales(table, blocks, revision)
    return table


def read_scales(document: object, blocks: int, revision: str) -> dict[str, float]:
    """The maxima of a table made by `capture_scales` for this model, checked."""
    names = table_names(blocks)
    if not isinstance(document, dict):
        raise ValueError("A Kandinsky ImageSR FP8 table must be a JSON object.")
    header = {"format": FORMAT, "revision": revision, "layers": len(names)}
    for key, expected in header.items():
        if document.get(key) != expected:
            raise ValueError(
                f"Kandinsky ImageSR FP8 table: {key} is {document.get(key)!r}, "
                f"expected {expected!r}."
            )
    maxima = document.get("maxima")
    if not isinstance(maxima, dict):
        raise ValueError("Kandinsky ImageSR FP8 table: maxima must be an object.")
    missing = sorted(set(names) - maxima.keys())
    unknown = sorted(maxima.keys() - set(names))
    if missing or unknown:
        raise ValueError(
            f"Kandinsky ImageSR FP8 table: missing layers {missing[:5]}, "
            f"unknown layers {unknown[:5]}."
        )
    for name in names:
        value = maxima[name]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < SMALLEST_MAXIMUM
        ):
            raise ValueError(
                f"Kandinsky ImageSR FP8 table: {name} has maximum {value!r}; "
                f"it must be a positive finite number of at least "
                f"{SMALLEST_MAXIMUM:.3g}."
            )
    return {name: float(maxima[name]) for name in names}


def weight_maxima(transformer: KandinskyImageSRTransformer) -> dict[str, np.ndarray]:
    """Each quantized layer's largest absolute weight per output channel, float32, as
    the exported graph holds the weight: the checkpoint's BF16 weights, which the
    export keeps, so the build calls it before the export. An output channel whose
    maximum is zero, below SMALLEST_MAXIMUM or not finite is refused, its layer
    named."""
    names = layer_names(len(transformer.visual_transformer_blocks))
    result = {}
    for name in names:
        layer = transformer.get_submodule(name)
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"{name} is not a linear layer.")
        weight = layer.weight.detach()
        maximum = weight.abs().amax(dim=1).float().cpu().numpy()
        bad = np.flatnonzero(~np.isfinite(maximum) | (maximum < SMALLEST_MAXIMUM))
        if bad.size:
            raise ValueError(
                f"Kandinsky ImageSR FP8: output channel {bad[0]} of {name} has weight "
                f"maximum {maximum[bad[0]]!r} ({bad.size} such channels); FP8 needs "
                f"finite maxima of at least {SMALLEST_MAXIMUM:.3g}."
            )
        result[name] = maximum
    return result


def _scale(maximum: np.ndarray, dtype: int) -> np.ndarray:
    """max / 448 in float32, stored in the quantized tensor's dtype."""
    if not np.isfinite(maximum).all() or (maximum <= 0).any():
        raise ValueError("FP8 scales must come from positive finite maxima.")
    scale = maximum.astype(np.float32) / np.float32(FP8_MAX)
    return scale.astype(
        ml_dtypes.bfloat16 if dtype == TensorProto.BFLOAT16 else np.float32
    )


def _pair(
    prefix: str, tensor: str, scale: np.ndarray, axis: int | None
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], str]:
    zero = numpy_helper.from_array(
        np.zeros(scale.shape, dtype=ml_dtypes.float8_e4m3fn), prefix + "_zero"
    )
    nodes = [
        helper.make_node(
            "QuantizeLinear",
            [tensor, prefix + "_scale", prefix + "_zero"],
            [prefix + "_quantized"],
            name=prefix + "_Q",
        ),
        helper.make_node(
            "DequantizeLinear",
            [prefix + "_quantized", prefix + "_scale", prefix + "_zero"],
            [prefix + "_dequantized"],
            name=prefix + "_DQ",
        ),
    ]
    if axis is not None:
        for node in nodes:
            node.attribute.append(helper.make_attribute("axis", axis))
    return (
        nodes,
        [numpy_helper.from_array(scale, prefix + "_scale"), zero],
        prefix + "_dequantized",
    )


def _attention_products(
    graph: onnx.GraphProto, block: int
) -> tuple[onnx.NodeProto, onnx.NodeProto]:
    """Block `block`'s two attention MatMuls in the exported form
    (kandinsky_sr_trt_models.attention): MatMul(query, key transposed), Mul by the
    scale, Softmax, MatMul(weights, value)."""
    scope = f"/visual_transformer_blocks.{block}/self_attention/"
    producer = {value: node for node in graph.node for value in node.output}
    softmaxes = [n for n in graph.node if n.op_type == "Softmax" and scope in n.name]
    if len(softmaxes) != 1:
        raise ValueError(f"Expected one Softmax in {scope}, got {len(softmaxes)}.")
    (softmax,) = softmaxes
    second = [n for n in graph.node if softmax.output[0] in n.input]
    scale = producer.get(softmax.input[0])
    first = None if scale is None else producer.get(scale.input[0])
    if (
        len(second) != 1
        or second[0].op_type != "MatMul"
        or second[0].input[0] != softmax.output[0]
        or scale is None
        or scale.op_type != "Mul"
        or first is None
        or first.op_type != "MatMul"
    ):
        raise ValueError(f"{scope} is not MatMul, Mul, Softmax, MatMul.")
    return first, second[0]


def quantize_graph(
    model: onnx.ModelProto,
    maxima: dict[str, float],
    channel_maxima: dict[str, np.ndarray],
) -> None:
    """Insert the FP8 pairs into an exported `transformer` or `tile` graph, in
    place. `maxima` comes from `read_scales`, `channel_maxima` from `weight_maxima`; the
    graph's weights may stay in their external file."""
    graph = model.graph
    if any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in graph.node):
        raise ValueError("The graph is already quantized.")
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    operands = [
        name for name in maxima if name.rsplit(".", 1)[-1] in ATTENTION_OPERANDS
    ]
    weights = {}
    for name in maxima:
        if name in operands:
            continue
        found = [
            key
            for key in initializers
            if key == f"{name}.weight" or key.endswith(f".{name}.weight")
        ]
        if len(found) != 1:
            raise ValueError(
                f"Expected one weight of {name} in the graph, got {found}."
            )
        weights[found[0]] = name
    # Layers of the quantized kinds that the table does not name.
    for key in initializers:
        for layer in LAYERS:
            if key.endswith(f".{layer}.weight") and key not in weights:
                raise ValueError(f"The graph has {key}, which the table lacks.")
    users: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for value in node.input:
            users.setdefault(value, []).append(node)
    order = {node.name: position for position, node in enumerate(graph.node)}
    layers = []
    for key, name in weights.items():
        consumers = users.get(key, [])
        if len(consumers) != 1 or consumers[0].op_type != "MatMul":
            raise ValueError(f"{key} must feed exactly one MatMul.")
        (matmul,) = consumers
        if matmul.input[1] != key:
            raise ValueError(f"{key} must be the right operand of {matmul.name}.")
        layers.append((order[matmul.name], matmul, key, name))
    # In graph order, so that a shared activation pair precedes all its readers.
    layers.sort(key=lambda layer: layer[0])
    edits: dict[str, list[onnx.NodeProto]] = {}
    tensors: list[onnx.TensorProto] = []
    # One activation pair per input tensor, shared by every quantized layer that
    # reads it (queries, keys and values), as the measured VOSR graphs have it.
    shared: dict[str, tuple[str, str]] = {}
    for _, matmul, key, name in layers:
        weight = initializers[key]
        if weight.data_type not in (TensorProto.FLOAT, TensorProto.BFLOAT16):
            raise ValueError(f"{key} is neither float32 nor BF16.")
        if name not in channel_maxima:
            raise ValueError(f"No weight maxima for {name}.")
        if len(weight.dims) != 2 or channel_maxima[name].shape != (weight.dims[1],):
            raise ValueError(
                f"{key} must be a [in, out] matrix with one weight maximum per "
                "output channel."
            )
        inserted = edits.setdefault(matmul.name, [])
        source = matmul.input[0]
        if source in shared:
            first, activation = shared[source]
            if maxima[first] != maxima[name]:
                raise ValueError(
                    f"{first} and {name} read one tensor with different maxima "
                    f"{maxima[first]} and {maxima[name]}."
                )
        else:
            nodes, pair_tensors, activation = _pair(
                f"fp8.{name}.input",
                source,
                _scale(np.array(maxima[name], dtype=np.float32), weight.data_type),
                None,
            )
            inserted += nodes
            tensors += pair_tensors
            shared[source] = (name, activation)
        nodes, pair_tensors, dequantized = _pair(
            f"fp8.{name}.weight",
            key,
            _scale(channel_maxima[name], weight.data_type),
            1,
        )
        inserted += nodes
        tensors += pair_tensors
        matmul.input[:] = [activation, dequantized]
    # Every block whose layers are quantized has its attention products quantized.
    blocks = sorted({int(name.split(".")[1]) for name in weights.values()})
    for block in blocks:
        prefix = f"visual_transformer_blocks.{block}.self_attention"
        missing = [o for o in ATTENTION_OPERANDS if f"{prefix}.{o}" not in maxima]
        if missing:
            raise ValueError(f"The table lacks {prefix} {missing}.")
        # The scales' dtype follows the block's tensors, as the layers' pairs do.
        (dtype,) = {
            initializers[key].data_type
            for key, name in weights.items()
            if name == f"{prefix}.to_query"
        }
        first, second = _attention_products(graph, block)
        query, key, value = (maxima[f"{prefix}.{o}"] for o in ATTENTION_OPERANDS)
        for product, pairs in (
            (first, (("query", query), ("key", key))),
            (second, (("weights", SOFTMAX_MAXIMUM), ("value", value))),
        ):
            inserted = edits.setdefault(product.name, [])
            inputs = []
            for position, (operand, maximum) in enumerate(pairs):
                nodes, pair_tensors, dequantized = _pair(
                    f"fp8.{prefix}.attention_{operand}",
                    product.input[position],
                    _scale(np.array(maximum, dtype=np.float32), dtype),
                    None,
                )
                inserted += nodes
                tensors += pair_tensors
                inputs.append(dequantized)
            product.input[:] = inputs
    nodes = list(graph.node)
    del graph.node[:]
    for node in nodes:
        graph.node.extend(edits.get(node.name, []))
        graph.node.append(node)
    graph.initializer.extend(tensors)
    for version in model.opset_import:
        if version.domain in ("", "ai.onnx"):
            version.version = max(OPSET, version.version)
