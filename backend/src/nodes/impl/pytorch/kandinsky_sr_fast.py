"""The PyTorch backend's faster forms of the loaded Kandinsky ImageSR models.

`accelerate` changes the instances the backend keeps, never the vendored classes: a
model it was not given (the engine build's, the tests' reference) runs the original
code. On an RTX 5090 a 1024-pixel tile took 429 ms in place of 518 ms (both forms
loaded in one process); the result moved by less than one BF16 step of the published
model on every test tile.

- Each VAE group norm computes its statistics as two reductions over the whole GPU
  (the mean and the L2 norm of each group, in float32) and applies them in one pass;
  PyTorch's own kernel gives each of the 32 groups a single thread block.
- The decoder runs without autocast, as the encoder does: its group norms and the SiLU
  after them stay in BF16 in place of a float32 round trip over every activation.
- Each transformer block computes its modulation, gates and table bias as single
  kernels that compute in float32 and write BF16, and the rotary embedding as one
  complex product with a table computed once.
"""

from __future__ import annotations

import types

import torch
from torch import nn

from vendor.kandinsky_sr.transformer import (
    Attention,
    BakedBlock,
    KandinskyImageSRTransformer,
)
from vendor.kandinsky_sr.vae import AutoencoderKL

# Set on a VAE whose group norms `accelerate` replaced: its decoder runs without autocast.
ACCELERATED = "kandinsky_sr_accelerated"


class FastGroupNorm(nn.Module):
    """`nn.GroupNorm` with statistics accumulated in float32 from the input's dtype and
    one affine pass that computes in float32 and writes the input's dtype."""

    weight: torch.Tensor
    bias: torch.Tensor

    def __init__(self, norm: nn.GroupNorm):
        super().__init__()
        # A norm without its affine weight or bias holds None there, not a parameter
        parameters = dict(norm.named_parameters())
        if parameters.keys() != {"weight", "bias"}:
            raise ValueError("The Kandinsky ImageSR group norms are affine.")
        self.groups = norm.num_groups
        self.eps = norm.eps
        self.weight = nn.Buffer(parameters["weight"].detach().float(), persistent=False)
        self.bias = nn.Buffer(parameters["bias"].detach().float(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels = x.shape[:2]
        per_group = channels // self.groups
        grouped = x.reshape(batch, self.groups, -1)
        count = grouped.shape[-1]
        mean = grouped.mean(-1, dtype=torch.float32)
        length = torch.linalg.vector_norm(grouped, dim=-1, dtype=torch.float32)
        variance = (length * length / count - mean * mean).clamp_min(0.0)
        rstd = torch.rsqrt(variance + self.eps)
        tail = (1,) * (x.ndim - 2)
        scale = (self.weight.view(1, self.groups, per_group) * rstd[..., None]).view(
            batch, channels, *tail
        )
        shift = self.bias.view(1, channels, *tail) - (
            mean.repeat_interleave(per_group, dim=1).view(batch, channels, *tail)
            * scale
        )
        # Contiguous whatever the input's layout: cuDNN returns some BF16 convolutions
        # channels-last, and a channels-last output here keeps the next convolutions so.
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        with torch.autocast(x.device.type, enabled=False):
            torch.addcmul(shift, x, scale, out=out)
        return out


def rotary(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """`apply_rotary` with the table as complex numbers (cos + i sin per pair)."""
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * rope).reshape(x.shape).to(torch.bfloat16)


def attention_forward(
    self: Attention, hidden_states: torch.Tensor, rope: torch.Tensor
) -> torch.Tensor:
    """`Attention.forward` with `rotary` and a complex table."""
    query = self.to_query(hidden_states)
    key = self.to_key(hidden_states)
    value = self.to_value(hidden_states)
    shape = query.shape[:-1]
    query = query.reshape(*shape, self.num_heads, -1)
    key = key.reshape(*shape, self.num_heads, -1)
    value = value.reshape(*shape, self.num_heads, -1)
    query = self.query_norm(query.float()).type_as(query)
    key = self.key_norm(key.float()).type_as(key)
    query = rotary(query, rope).type_as(query)
    key = rotary(key, rope).type_as(key)
    query, key, value = (t.permute(0, 2, 1, 3) for t in (query, key, value))
    out = nn.functional.scaled_dot_product_attention(query, key, value)
    return self.out_layer(out.permute(0, 2, 1, 3).flatten(-2, -1))


def modulated(
    normed: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """`(normed * (scale + 1) + shift)` in float32, written in `like`'s dtype."""
    out = torch.empty_like(like)
    with torch.autocast(like.device.type, enabled=False):
        torch.addcmul(shift.float(), normed, scale.float() + 1.0, out=out)
    return out


def block_forward(
    self: BakedBlock,
    visual_embed: torch.Tensor,
    rope: torch.Tensor,
    timestep_indices: torch.Tensor,
) -> torch.Tensor:
    """`BakedBlock.forward` with each float32 step a single kernel writing BF16."""
    modulation = (
        self.get_buffer("visual_modulation_table")
        .index_select(0, timestep_indices)
        .unsqueeze(1)
    )
    self_attn_params, ff_params = modulation.chunk(2, dim=-1)
    shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
    visual_out = modulated(
        self.self_attention_norm(visual_embed.float()), shift, scale, visual_embed
    )
    visual_out = self.self_attention(visual_out, rope)
    baked_bias = (
        self.get_buffer("xattn_bias_table")
        .index_select(0, timestep_indices)
        .unsqueeze(1)
    )
    device = visual_embed.device.type
    with torch.autocast(device, enabled=False):
        visual_embed = torch.addcmul(visual_embed, gate, visual_out)
        torch.add(visual_embed, baked_bias, out=visual_embed)
    shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
    visual_out = modulated(
        self.feed_forward_norm(visual_embed.float()), shift, scale, visual_embed
    )
    visual_out = self.feed_forward(visual_out)
    with torch.autocast(device, enabled=False):
        return visual_embed.addcmul_(gate, visual_out)


def transformer_forward(
    self: KandinskyImageSRTransformer,
    hidden_states: torch.Tensor,
    timestep_indices: torch.Tensor,
) -> torch.Tensor:
    """`KandinskyImageSRTransformer.forward` with the complex rotary table computed
    once by `accelerate`."""
    size = self.baked_latent_size
    if hidden_states.shape[2:4] != (size, size):
        raise ValueError(
            f"Expected {size}x{size} latents, got {tuple(hidden_states.shape[2:4])}"
        )
    time_embed = self.get_buffer("time_embed_table").index_select(0, timestep_indices)
    visual_embed = self.visual_embeddings(hidden_states)
    visual_shape = visual_embed.shape[:-1]
    rope = self.get_buffer("fast_rope")
    visual_embed = visual_embed.flatten(1, 3)
    for block in self.visual_transformer_blocks:
        visual_embed = block(visual_embed, rope, timestep_indices)
    visual_embed = visual_embed.reshape(*visual_shape, *visual_embed.shape[2:])
    return self.out_layer(visual_embed, time_embed)


def complex_rope(transformer: KandinskyImageSRTransformer) -> torch.Tensor:
    """The rotary table of the one tile shape as complex numbers: the real table's row
    0 holds (cos, -sin), row 1 (sin, cos)."""
    _, height, width = transformer.visual_embeddings.patch_size
    size = transformer.baked_latent_size
    with torch.inference_mode():
        rope = transformer.visual_rope_embeddings(
            torch.Size((1, 1, size // height, size // width))
        ).flatten(1, 3)
        return torch.complex(rope[..., 0, 0], rope[..., 1, 0]).contiguous()


def accelerate(transformer: KandinskyImageSRTransformer, vae: AutoencoderKL) -> None:
    """Give these two model instances the faster forms, in place."""
    for root in (vae.encoder, vae.decoder):
        names = [
            name
            for name, module in root.named_modules()
            if isinstance(module, nn.GroupNorm)
        ]
        for name in names:
            norm = root.get_submodule(name)
            if not isinstance(norm, nn.GroupNorm):
                raise TypeError(name)
            root.set_submodule(name, FastGroupNorm(norm))
    setattr(vae, ACCELERATED, True)
    transformer.fast_rope = nn.Buffer(complex_rope(transformer), persistent=False)
    transformer.forward = types.MethodType(transformer_forward, transformer)
    for block in transformer.visual_transformer_blocks:
        if not isinstance(block, BakedBlock):
            raise TypeError(type(block).__name__)
        block.forward = types.MethodType(block_forward, block)
        attention = block.self_attention
        attention.forward = types.MethodType(attention_forward, attention)


def accelerated(vae: AutoencoderKL) -> bool:
    return bool(getattr(vae, ACCELERATED, False))
