# Modified for chaiNNer-C: standalone torch modules; see NOTICE.md.
# Copyright 2025 The Kandinsky Team and The HuggingFace Team (Apache-2.0,
# LICENSE-APACHE-2.0.txt); copyright (c) 2026 kandinskylab and gen-ai-team
# (MIT, LICENSE-MIT.txt).
#
# The baked Kandinsky ImageSR 2.0 transformer: Diffusers' Kandinsky 5 visual
# blocks with the zero-text cross-attention and the block modulation replaced
# by per-timestep tables, as in kandinsky_image_sr/baked_transformer.py.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_freqs(dim: int, max_period: float = 10000.0) -> torch.Tensor:
    # Always on the CPU, as the official buffers are, whatever the default device.
    arange = torch.arange(start=0, end=dim, dtype=torch.float32, device="cpu")
    return torch.exp(-math.log(max_period) * arange / dim)


class VisualEmbeddings(nn.Module):
    def __init__(
        self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, duration, height, width, dim = x.shape
        x = (
            x.view(
                batch_size,
                duration // self.patch_size[0],
                self.patch_size[0],
                height // self.patch_size[1],
                self.patch_size[1],
                width // self.patch_size[2],
                self.patch_size[2],
                dim,
            )
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .flatten(4, 7)
        )
        return self.in_layer(x)


class RoPE3D(nn.Module):
    """Rotary angles per axis for positions 0..max_pos-1; tiles always start at 0."""

    def __init__(self, axes_dims: tuple[int, int, int], max_pos: int = 128):
        super().__init__()
        for i, axes_dim in enumerate(axes_dims):
            freq = get_freqs(axes_dim // 2)
            pos = torch.arange(max_pos, dtype=freq.dtype, device="cpu")
            self.register_buffer(f"args_{i}", torch.outer(pos, freq), persistent=False)

    def forward(self, shape: torch.Size) -> torch.Tensor:
        batch_size, duration, height, width = shape
        # The pipeline's scale factor is (1, 1, 1); dividing by it is an identity.
        args_t = self.get_buffer("args_0")[:duration]
        args_h = self.get_buffer("args_1")[:height]
        args_w = self.get_buffer("args_2")[:width]
        args = torch.cat(
            [
                args_t.view(1, duration, 1, 1, -1).repeat(
                    batch_size, 1, height, width, 1
                ),
                args_h.view(1, 1, height, 1, -1).repeat(
                    batch_size, duration, 1, width, 1
                ),
                args_w.view(1, 1, 1, width, -1).repeat(
                    batch_size, duration, height, 1, 1
                ),
            ],
            dim=-1,
        )
        cosine = torch.cos(args)
        sine = torch.sin(args)
        rope = torch.stack([cosine, -sine, sine, cosine], dim=-1)
        rope = rope.view(*rope.shape[:-1], 2, 2)
        return rope.unsqueeze(-4)


def apply_rotary(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    # The official step rounds to bfloat16 whatever the input dtype.
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).to(torch.float32)
    x_out = (rope * x_).sum(dim=-1)
    return x_out.reshape(*x.shape).to(torch.bfloat16)


class Attention(nn.Module):
    def __init__(self, num_channels: int, head_dim: int):
        super().__init__()
        if num_channels % head_dim:
            raise ValueError("model_dim must be a multiple of the head size")
        self.num_heads = num_channels // head_dim
        self.to_query = nn.Linear(num_channels, num_channels, bias=True)
        self.to_key = nn.Linear(num_channels, num_channels, bias=True)
        self.to_value = nn.Linear(num_channels, num_channels, bias=True)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = nn.Linear(num_channels, num_channels, bias=True)

    def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        query = self.to_query(hidden_states)
        key = self.to_key(hidden_states)
        value = self.to_value(hidden_states)
        shape = query.shape[:-1]
        query = query.reshape(*shape, self.num_heads, -1)
        key = key.reshape(*shape, self.num_heads, -1)
        value = value.reshape(*shape, self.num_heads, -1)

        query = self.query_norm(query.float()).type_as(query)
        key = self.key_norm(key.float()).type_as(key)
        query = apply_rotary(query, rope).type_as(query)
        key = apply_rotary(key, rope).type_as(key)

        query, key, value = (t.permute(0, 2, 1, 3) for t in (query, key, value))
        out = F.scaled_dot_product_attention(query, key, value).permute(0, 2, 1, 3)
        return self.out_layer(out.flatten(-2, -1))


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, ff_dim, bias=False)
        self.activation = nn.GELU()
        self.out_layer = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.activation(self.in_layer(x)))


class Modulation(nn.Module):
    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.activation(x))


class BakedBlock(nn.Module):
    """A visual block whose modulation and zero-text cross-attention are tables.

    Table dtypes come from the loaded file (BF16 modulation, float32 bias in the
    published checkpoint)."""

    def __init__(self, model_dim: int, ff_dim: int, head_dim: int, num_timesteps: int):
        super().__init__()
        self.register_buffer(
            "visual_modulation_table", torch.zeros(num_timesteps, 6 * model_dim)
        )
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim))

    def forward(
        self,
        visual_embed: torch.Tensor,
        rope: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        modulation_table = self.get_buffer("visual_modulation_table")
        modulation = modulation_table.index_select(0, timestep_indices).unsqueeze(1)
        self_attn_params, ff_params = modulation.chunk(2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = (
            self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0)
            + shift.float()
        ).type_as(visual_embed)
        visual_out = self.self_attention(visual_out, rope)
        visual_embed = (
            visual_embed.float() + gate.float() * visual_out.float()
        ).type_as(visual_embed)

        baked_bias = (
            self.get_buffer("xattn_bias_table")
            .index_select(0, timestep_indices)
            .unsqueeze(1)
        )
        visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = (
            self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0)
            + shift.float()
        ).type_as(visual_embed)
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + gate.float() * visual_out.float()).type_as(
            visual_embed
        )


class OutLayer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        visual_dim: int,
        patch_size: tuple[int, int, int],
    ):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = Modulation(time_dim, model_dim, 2)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = nn.Linear(
            model_dim, math.prod(patch_size) * visual_dim, bias=True
        )

    def forward(
        self, visual_embed: torch.Tensor, time_embed: torch.Tensor
    ) -> torch.Tensor:
        shift, scale = torch.chunk(
            self.modulation(time_embed).unsqueeze(dim=1), 2, dim=-1
        )
        visual_embed = (
            self.norm(visual_embed.float()) * (scale.float()[:, None, None] + 1.0)
            + shift.float()[:, None, None]
        ).type_as(visual_embed)
        x = self.out_layer(visual_embed)
        batch_size, duration, height, width, _ = x.shape
        return (
            x.view(batch_size, duration, height, width, -1, *self.patch_size)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(1, 2)
            .flatten(2, 3)
            .flatten(3, 4)
        )


class KandinskyImageSRTransformer(nn.Module):
    """Text-free ImageSR DiT with modulation baked for fixed timesteps.

    `forward` takes latents shaped (batch, 1, height, width, channels) and the
    index of each sample's timestep in `baked_timesteps`."""

    def __init__(
        self,
        *,
        in_visual_dim: int,
        out_visual_dim: int,
        time_dim: int,
        patch_size: tuple[int, int, int],
        model_dim: int,
        ff_dim: int,
        num_visual_blocks: int,
        axes_dims: tuple[int, int, int],
        baked_timesteps: tuple[float, ...],
        baked_latent_size: int,
    ):
        super().__init__()
        self.baked_timesteps = baked_timesteps
        self.baked_latent_size = baked_latent_size
        head_dim = sum(axes_dims)
        self.visual_embeddings = VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        self.visual_rope_embeddings = RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                BakedBlock(model_dim, ff_dim, head_dim, len(baked_timesteps))
                for _ in range(num_visual_blocks)
            ]
        )
        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        self.register_buffer(
            "time_embed_table", torch.zeros(len(baked_timesteps), time_dim)
        )

    def forward(
        self, hidden_states: torch.Tensor, timestep_indices: torch.Tensor
    ) -> torch.Tensor:
        size = self.baked_latent_size
        if hidden_states.shape[2:4] != (size, size):
            raise ValueError(
                f"Expected {size}x{size} latents, got {tuple(hidden_states.shape[2:4])}"
            )
        time_embed = self.get_buffer("time_embed_table").index_select(
            0, timestep_indices
        )
        visual_embed = self.visual_embeddings(hidden_states)
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(visual_shape)
        # Row-major token order.
        visual_embed = visual_embed.flatten(1, 3)
        visual_rope = visual_rope.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, visual_rope, timestep_indices)
        visual_embed = visual_embed.reshape(*visual_shape, *visual_embed.shape[2:])
        return self.out_layer(visual_embed, time_embed)
