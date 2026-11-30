"""Static-shape Kandinsky ImageSR 2.0 graphs for TensorRT, one tile per call.

Each graph is the per-tile arithmetic of `kandinsky_sr.upscale` around the product
modules: pixels of one enlarged tile and the timestep's row in the baked tables in,
float32 tensors at every boundary. The BF16 form keeps the published checkpoint's
dtypes and computes in float32 exactly where `upscale` does on CUDA: the modules'
own float32 casts, and where autocast decides (the decoder's group norms and the
SiLU after them in float32, the output modulation's linear layer in BF16). Every
attention is exported with BF16 scores (`attention`); the transformer's TensorRT fuses
into a kernel that keeps them in float32 inside. The float32 form runs the same graphs
on CPU for numerical checks. The product builds only the BF16 `tile` graph; `encoder`,
`transformer` and `decoder` alone serve the tests and maintainers' diagnosis
(native/KANDINSKY.md).
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import onnx
import torch
from onnx import TensorProto
from torch import nn
from torch.nn import functional
from torch.onnx import symbolic_helper
from torch.onnx._internal.torchscript_exporter import jit_utils
from torch.onnx._internal.torchscript_exporter.utils import (
    register_custom_op_symbolic,
    unregister_custom_op_symbolic,
)

from vendor.kandinsky_sr.transformer import KandinskyImageSRTransformer, RoPE3D
from vendor.kandinsky_sr.vae import (
    Attention,
    AutoencoderKL,
    ResnetBlock2D,
    Upsample2D,
)

from .kandinsky_sr import SCALING_FACTOR

GRAPHS = ("encoder", "transformer", "decoder", "tile")
# The forms of the VAE's attention in a BF16 graph: "bf16-scores", the transformer's
# form, the one built first and approved; "float32-scores", explicit float32 scores and
# softmax (Float32Scores), built only when the first fails its check while TensorRT left
# a VAE attention unfused (kandinsky_sr_trt_build.choose_form).
VAE_ATTENTION = ("bf16-scores", "float32-scores")
OPSET = 20
# The transformer's float32 tables. The checkpoint's other float32 tensors (the
# output modulation's linear layer) run in BF16 under autocast; every other
# tensor and the whole VAE are BF16.
FLOAT32_TENSORS = ("xattn_bias_table", "time_embed_table")
MODULATION = "out_layer.modulation.out_layer"


class Autocast(nn.Module):
    """A module evaluated as CUDA autocast evaluates it inside `upscale`: its input
    cast to `dtype`, its result left in the dtype it computes in."""

    def __init__(self, module: nn.Module, dtype: torch.dtype):
        super().__init__()
        self.module = module.to(dtype=dtype)
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x.to(self.dtype))


class Float32Norm(nn.Module):
    """A group norm as PyTorch computes one on BF16 input without autocast:
    statistics, scale and shift in float32, rounded once to the input's dtype."""

    def __init__(self, module: nn.GroupNorm):
        super().__init__()
        self.module = module.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x.float()).to(x.dtype)


def _phase_taps(weight: torch.Tensor, phase: int, axis: int) -> torch.Tensor:
    """The two taps along `axis` of a 3x3 kernel for one output phase of a nearest 2x
    enlargement: phase 0 reads source pixels i - 1 (tap 0) and i (taps 1 and 2), phase
    1 reads i (taps 0 and 1) and i + 1 (tap 2)."""
    first, middle, last = weight.unbind(axis)
    pair = (first, middle + last) if phase == 0 else (first + middle, last)
    return torch.stack(pair, axis)


class PhaseUpsample(nn.Module):
    """`Upsample2D` (nearest 2x, then a 3x3 convolution padded by one enlarged pixel)
    computed on the small picture: one 2x2 convolution per output phase (a, b), padded
    by one source pixel, whose kernel sums the 3x3 taps that fall on the same source
    pixel (in float32, then stored in the layer's dtype), and a depth-to-space step.
    Equal in real arithmetic, borders included: a tap beyond the enlarged picture's
    edge falls on the source picture's zero padding. 16 multiply-adds per source pixel
    in place of 36; on an RTX 5090 the tile was 1.7 % faster, within 1.31 times the
    one-BF16-step floor on every test input."""

    def __init__(self, upsample: Upsample2D):
        super().__init__()
        conv = upsample.conv
        weight = conv.weight.detach().float()
        kernels = [
            _phase_taps(_phase_taps(weight, a, 2), b, 3) for a in (0, 1) for b in (0, 1)
        ]
        self.channels = conv.out_channels
        self.conv = nn.Conv2d(
            conv.in_channels, 4 * self.channels, kernel_size=2, padding=1
        ).to(device=conv.weight.device, dtype=conv.weight.dtype)
        bias = self.conv.bias
        with torch.no_grad():
            self.conv.weight.copy_(torch.cat(kernels).to(conv.weight.dtype))
            if conv.bias is None or bias is None:
                raise ValueError("The Kandinsky ImageSR upsamplers have a bias.")
            bias.copy_(conv.bias.repeat(4))
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        phases = self.conv(x)
        # Phase (a, b) is the (a, b)-shifted window of its channels.
        windows = [
            phases[
                :,
                index * self.channels : (index + 1) * self.channels,
                a : a + height,
                b : b + width,
            ]
            for index, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1)))
        ]
        stacked = torch.stack(windows, dim=2).unflatten(2, (2, 2))
        # (N, C, a, b, H, W) -> (N, C, H, a, W, b): output pixel (2i + a, 2j + b)
        return stacked.permute(0, 1, 4, 2, 5, 3).reshape(
            x.shape[0], self.channels, 2 * height, 2 * width
        )


class Float32Scores:
    """Whether the attention being exported is the VAE's in a BF16 graph exported with
    float32 scores: set by hooks on its modules (`vae_for_export`) while their forward
    runs."""

    active = False


def _float32_scores_on(_: nn.Module, __: tuple[torch.Tensor, ...]) -> None:
    Float32Scores.active = True


def _float32_scores_off(
    _: nn.Module, __: tuple[torch.Tensor, ...], ___: torch.Tensor
) -> None:
    Float32Scores.active = False


class FixedRope(nn.Module):
    """The rotary table of the one tile shape, computed once by the product module
    in float32, so that the graph holds it as a constant."""

    table: torch.Tensor

    def __init__(self, rope: RoPE3D, shape: tuple[int, int, int, int]):
        super().__init__()
        self.shape = shape
        with torch.inference_mode():
            self.table = nn.Buffer(rope(torch.Size(shape)).clone())

    def forward(self, shape: torch.Size) -> torch.Tensor:
        if tuple(shape) != self.shape:
            raise ValueError(f"Expected tokens {self.shape}, got {tuple(shape)}")
        return self.table


def transformer_for_export(
    transformer: KandinskyImageSRTransformer, dtype: torch.dtype
) -> KandinskyImageSRTransformer:
    """`transformer` prepared for export in `dtype`, in place: a module made for the
    export, never one that also runs (a copy of the checkpoint costs its size)."""
    result = transformer.eval().requires_grad_(False)
    size = transformer.baked_latent_size
    _, height, width = transformer.visual_embeddings.patch_size
    result.set_submodule(
        "visual_rope_embeddings",
        FixedRope(
            transformer.visual_rope_embeddings, (1, 1, size // height, size // width)
        ),
    )
    if dtype == torch.float32:
        return result.float()
    for name, tensor in (*result.named_parameters(), *result.named_buffers()):
        # The rotary table stays float32, as the product module computes it.
        if name.startswith("visual_rope_embeddings."):
            continue
        tensor.data = tensor.data.to(
            torch.float32
            if name.rsplit(".", 1)[-1] in FLOAT32_TENSORS
            else torch.bfloat16
        )
    # Its weights are float32 in the checkpoint; autocast runs it in BF16.
    result.set_submodule(
        MODULATION, Autocast(result.get_submodule(MODULATION), torch.bfloat16)
    )
    return result


def vae_for_export(
    vae: AutoencoderKL, dtype: torch.dtype, vae_attention: str = "bf16-scores"
) -> AutoencoderKL:
    """`vae` prepared for export in `dtype`, in place, as `transformer_for_export`.
    Each decoder upsampler becomes its phase convolutions (PhaseUpsample). Its
    attention takes the form `vae_attention` names (VAE_ATTENTION)."""
    if vae_attention not in VAE_ATTENTION:
        raise ValueError(f"Unknown VAE attention form {vae_attention}.")
    result = vae.eval().requires_grad_(False).to(dtype=dtype)
    upsamplers = result.decoder
    for name in [
        name
        for name, module in upsamplers.named_modules()
        if isinstance(module, Upsample2D)
    ]:
        upsample = upsamplers.get_submodule(name)
        if not isinstance(upsample, Upsample2D):
            raise TypeError(name)
        upsamplers.set_submodule(name, PhaseUpsample(upsample))
    if dtype == torch.bfloat16:
        # `upscale` encodes without autocast: BF16 throughout, each group norm
        # computing in float32 inside and rounding once, so the SiLU after it is
        # BF16.
        encoder = result.encoder
        for name in [
            name
            for name, module in encoder.named_modules()
            if isinstance(module, nn.GroupNorm)
        ]:
            norm = encoder.get_submodule(name)
            if not isinstance(norm, nn.GroupNorm):
                raise TypeError(name)
            encoder.set_submodule(name, Float32Norm(norm))
        # It decodes under autocast: group norms and the SiLU after them in
        # float32, the BF16 convolution or linear layer reading them casting its
        # input.
        decoder = result.decoder
        names = [
            name
            for name, module in decoder.named_modules()
            if isinstance(module, nn.GroupNorm)
        ]
        for name, module in decoder.named_modules():
            if isinstance(module, ResnetBlock2D):
                names += [f"{name}.conv1", f"{name}.conv2"]
            elif isinstance(module, Attention):
                names += [f"{name}.to_q", f"{name}.to_k", f"{name}.to_v"]
        names.append("conv_out")
        for name in names:
            module = decoder.get_submodule(name)
            decoder.set_submodule(
                name,
                Autocast(
                    module,
                    torch.float32
                    if isinstance(module, nn.GroupNorm)
                    else torch.bfloat16,
                ),
            )
        if vae_attention == "float32-scores":
            for module in result.modules():
                if isinstance(module, Attention):
                    module.register_forward_pre_hook(_float32_scores_on)
                    module.register_forward_hook(_float32_scores_off)
    return result


class Encoder(nn.Module):
    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        dtype = self.vae.encoder.conv_in.weight.dtype
        tile = pixels.clamp(0.0, 1.0)
        return self.vae.encode((tile * 2.0 - 1.0).to(dtype=dtype)).float() * (
            SCALING_FACTOR
        )


class Transformer(nn.Module):
    def __init__(self, transformer: KandinskyImageSRTransformer):
        super().__init__()
        self.transformer = transformer

    def forward(self, latent: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        dtype = self.transformer.visual_embeddings.in_layer.weight.dtype
        tokens = latent.permute(0, 2, 3, 1).unsqueeze(1).to(dtype=dtype)
        # `[:, 0]` is `upscale`'s squeeze(1); the exporter turns squeeze into a
        # runtime condition when it cannot prove the dimension is 1.
        return self.transformer(tokens, index)[:, 0].permute(0, 3, 1, 2).float()


class Decoder(nn.Module):
    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        dtype = self.vae.decoder.conv_in.weight.dtype
        decoded = self.vae.decode((latent / SCALING_FACTOR).to(dtype=dtype))
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5


class Tile(nn.Module):
    timesteps: torch.Tensor

    def __init__(
        self,
        encoder: Encoder,
        transformer: Transformer,
        decoder: Decoder,
        timesteps: tuple[float, ...],
    ):
        super().__init__()
        self.encoder = encoder
        self.transformer = transformer
        self.decoder = decoder
        device = encoder.vae.encoder.conv_in.weight.device
        self.timesteps = nn.Buffer(
            torch.tensor(timesteps, dtype=torch.float32, device=device)
        )

    def forward(self, pixels: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(pixels)
        prediction = self.transformer(latent, index)
        timestep = self.timesteps.index_select(0, index)
        return self.decoder(latent - timestep * prediction)


def export_model(
    name: str,
    transformer: KandinskyImageSRTransformer,
    vae: AutoencoderKL,
    dtype: torch.dtype,
    vae_attention: str = "bf16-scores",
) -> nn.Module:
    """The graph `name` over the modules in `dtype` (BF16 or float32), which it
    converts in place (`transformer_for_export`, `vae_for_export`)."""
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Kandinsky ImageSR graphs are BF16 or float32, not {dtype}.")
    if name not in GRAPHS:
        raise ValueError(name)
    if name == "transformer":
        return Transformer(transformer_for_export(transformer, dtype)).eval()
    model = vae_for_export(vae, dtype, vae_attention)
    if name == "encoder":
        return Encoder(model).eval()
    if name == "decoder":
        return Decoder(model).eval()
    return Tile(
        Encoder(model),
        Transformer(transformer_for_export(transformer, dtype)),
        Decoder(model),
        transformer.baked_timesteps,
    ).eval()


def inputs(name: str, latent_size: int) -> dict[str, tuple[int, ...]]:
    """Input names and static shapes; `index` is int64, everything else float32."""
    pixels = (1, 3, latent_size * 8, latent_size * 8)
    latent = (1, 16, latent_size, latent_size)
    if name == "encoder":
        return {"pixels": pixels}
    if name == "transformer":
        return {"latent": latent, "index": (1,)}
    if name == "decoder":
        return {"latent": latent}
    if name == "tile":
        return {"pixels": pixels, "index": (1,)}
    raise ValueError(name)


def output_shape(name: str, latent_size: int) -> tuple[int, ...]:
    """The float32 result's static shape."""
    if name in ("encoder", "transformer"):
        return (1, 16, latent_size, latent_size)
    if name in ("decoder", "tile"):
        return (1, 3, latent_size * 8, latent_size * 8)
    raise ValueError(name)


@symbolic_helper.parse_args("v", "is", "v", "none")
def rms_norm(
    g: jit_utils.GraphContext,
    value: torch._C.Value,
    normalized_shape: list[int],
    weight: torch._C.Value,
    eps: torch._C.Value,
) -> torch._C.Value:
    """`aten::rms_norm` for opset 20, which has no such operator, in PyTorch's own
    order: x * 1 / sqrt(mean(x * x) + eps), then the weight in float32. The norms
    of this model always get float32 input and no eps (float32's epsilon)."""
    if value.type().scalarType() != "Float" or not eps.node().mustBeNone():
        raise ValueError("Only float32 RMS norms without eps are exported.")

    def op(kind: str, *operands: torch._C.Value, **attributes: Any) -> torch._C.Value:
        result = g.op(kind, *operands, **attributes)
        if isinstance(result, tuple):
            raise TypeError(f"{kind} must have one output.")
        return result

    axes = op("Constant", value_t=torch.tensor(range(-len(normalized_shape), 0)))
    epsilon = op("Constant", value_t=torch.tensor(torch.finfo(torch.float32).eps))
    mean = op("ReduceMean", op("Mul", value, value), axes, keepdims_i=1)
    normed = op("Mul", value, op("Reciprocal", op("Sqrt", op("Add", mean, epsilon))))
    if weight.type().scalarType() != "Float":
        weight = op("Cast", weight, to_i=TensorProto.FLOAT)
    return op("Mul", normed, weight)


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """`scaled_dot_product_attention` as MatMul(query, transposed key), Mul by the
    constant 1/sqrt(head size) in the scores' dtype, Softmax over the last axis,
    MatMul with the value, for the transformer and the VAE alike. TensorRT 11.4 fuses
    the transformer's into one kernel with float32 scores inside; on an RTX 5090 it
    leaves the VAE's 512-wide head unfused, with BF16 scores and softmax between two
    GEMMs, which passes the check (relative L2 0.0578 BF16, 0.1365 FP8, as with float32
    scores) and is 2 % faster in FP8. The build records the fusion and exports the
    VAE's with float32 scores (Float32Scores) only after a failed check
    (kandinsky_sr_trt_build.choose_form). The exporter's own form computes the scale at run time and splits its square root
    over the query and the key."""
    if (
        attn_mask is not None
        or dropout_p
        or is_causal
        or scale is not None
        or enable_gqa
    ):
        raise ValueError("Only plain attention is exported.")
    if Float32Scores.active and query.dtype != torch.float32:
        # Scores, scale and softmax in float32, the weights rounded to BF16 once for
        # the product with the value.
        scores = query.float() @ key.float().transpose(-2, -1)
        factor = torch.tensor(int(query.shape[-1]) ** -0.5, dtype=torch.float32)
        return (scores * factor).softmax(dim=-1).to(value.dtype) @ value
    scores = query @ key.transpose(-2, -1)
    factor = torch.tensor(int(query.shape[-1]) ** -0.5, dtype=scores.dtype)
    return (scores * factor).softmax(dim=-1) @ value


class ExportProcess:
    """Whether this process exports: only the build child declares it
    (`declare_export_process`), since an export changes process-wide state."""

    declared = False


def declare_export_process() -> None:
    """Called by kandinsky_sr_trt_build.main, a process that runs no models."""
    ExportProcess.declared = True


@contextmanager
def export_forms() -> Iterator[None]:
    """The RMS norm conversion and the attention forms, for one export, restored
    afterwards even on failure. Process-wide (functional.scaled_dot_product_attention
    and the rms_norm symbolic): never in a process that runs models, which is why only
    a declared export process gets here."""
    if not ExportProcess.declared:
        raise RuntimeError(
            "Kandinsky ImageSR graphs are exported only in the TensorRT build process."
        )
    register_custom_op_symbolic("aten::rms_norm", rms_norm, OPSET)
    product = functional.scaled_dot_product_attention
    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        Float32Scores.active = False
        functional.scaled_dot_product_attention = product
        unregister_custom_op_symbolic("aten::rms_norm", OPSET)


def _digest(shape: tuple[int, ...], data: bytes) -> tuple[tuple[int, ...], str]:
    return shape, hashlib.sha256(data).hexdigest()


def tensor_bytes(tensor: onnx.TensorProto, directory: Path) -> bytes:
    """An initializer's raw little-endian bytes, inline or read from its external file
    in `directory`, without loading any other tensor."""
    if tensor.data_location != TensorProto.EXTERNAL:
        if not tensor.HasField("raw_data"):
            raise ValueError(f"{tensor.name} has no raw data.")
        return tensor.raw_data
    entries = {entry.key: entry.value for entry in tensor.external_data}
    with (directory / entries["location"]).open("rb") as file:
        file.seek(int(entries.get("offset", "0")))
        data = file.read(int(entries["length"])) if "length" in entries else file.read()
    if "length" in entries and len(data) != int(entries["length"]):
        raise ValueError(f"The external data of {tensor.name} is truncated.")
    return data


def name_weights(graph: onnx.ModelProto, model: nn.Module, directory: Path) -> None:
    """Name each linear layer's weight after its module. The exporter folds the
    transpose of a linear layer on 3-D input into an anonymous initializer (the
    right operand of its MatMul, laid out [in, out]); it is matched to its module
    by value, so that later edits find every layer by name. The graph's weights stay
    in their files in `directory`; the module's are read one layer at a time."""
    linears: dict[tuple[tuple[int, ...], str], str] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        weight = module.weight.detach().T.contiguous().view(torch.uint8).cpu()
        key = _digest(tuple(module.weight.shape[::-1]), weight.numpy().tobytes())
        if key in linears:
            raise ValueError(f"{linears[key]} and {module_name} have equal weights.")
        linears[key] = f"{module_name}.weight"
    initializers = {tensor.name: tensor for tensor in graph.graph.initializer}
    renamed: dict[str, str] = {}
    for node in graph.graph.node:
        operand = node.input[1] if node.op_type == "MatMul" else ""
        if operand not in initializers or operand in renamed:
            continue
        tensor = initializers[operand]
        key = _digest(tuple(tensor.dims), tensor_bytes(tensor, directory))
        if key not in linears:
            raise ValueError(f"MatMul {node.name} has a weight of no linear layer.")
        renamed[operand] = linears.pop(key)
    for tensor in graph.graph.initializer:
        tensor.name = renamed.get(tensor.name, tensor.name)
    for node in graph.graph.node:
        node.input[:] = [renamed.get(value, value) for value in node.input]


def stored_tensors(graph: onnx.GraphProto) -> Iterator[onnx.TensorProto]:
    """Every tensor a graph stores: its initializers and its nodes' tensor attributes
    (the exporter writes a Constant node's large value to a file of its own too), in
    subgraphs as well."""
    yield from graph.initializer
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                yield attribute.t
            yield from attribute.tensors
            if attribute.HasField("g"):
                yield from stored_tensors(attribute.g)
            for subgraph in attribute.graphs:
                yield from stored_tensors(subgraph)


def gather_weights(graph: onnx.ModelProto, directory: Path, target: Path) -> None:
    """Copy every external tensor (stored_tensors), read from its file in `directory`,
    into the one file `target`, a tensor at a time, and point the graph at it."""
    with target.open("wb") as output:
        for tensor in stored_tensors(graph.graph):
            if tensor.data_location != TensorProto.EXTERNAL:
                continue
            data = tensor_bytes(tensor, directory)
            offset = output.tell()
            output.write(data)
            del tensor.external_data[:]
            for key, value in (
                ("location", target.name),
                ("offset", str(offset)),
                ("length", str(len(data))),
            ):
                entry = tensor.external_data.add()
                entry.key, entry.value = key, value


def export_graph(
    name: str,
    transformer: KandinskyImageSRTransformer,
    vae: AutoencoderKL,
    dtype: torch.dtype,
    path: Path,
    vae_attention: str = "bf16-scores",
) -> None:
    """Write graph `name` to `path`, its weights in `<path>.data` beside it; only in
    the build process (export_forms changes process-wide state). The
    modules are converted in place (`export_model`) and traced on their own device;
    no copy of the weights is held in host memory."""
    model = export_model(name, transformer, vae, dtype, vae_attention)
    device = vae.encoder.conv_in.weight.device
    shapes = inputs(name, transformer.baked_latent_size)
    dummy = tuple(
        torch.zeros(
            shape,
            dtype=torch.int64 if key == "index" else torch.float32,
            device=device,
        )
        for key, shape in shapes.items()
    )
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        exported = Path(directory) / path.name
        with torch.inference_mode(), export_forms():
            torch.onnx.export(
                model,
                dummy,
                str(exported),
                opset_version=OPSET,
                dynamo=False,
                external_data=True,
                input_names=list(shapes),
                output_names=["result"],
            )
        graph = onnx.load(exported, load_external_data=False)
        name_weights(graph, model, Path(directory))
        gather_weights(graph, Path(directory), path.with_name(path.name + ".data"))
    # The exporter cannot always infer the result's shape through the group norms'
    # shape arithmetic; every input is static, so the result is too.
    (result,) = graph.graph.output
    result.type.tensor_type.ClearField("shape")
    for size in output_shape(name, transformer.baked_latent_size):
        result.type.tensor_type.shape.dim.add().dim_value = size
    onnx.save_model(graph, path)
