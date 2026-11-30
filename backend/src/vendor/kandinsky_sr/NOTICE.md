# Kandinsky ImageSR 2.0 inference architecture sources

`transformer.py` is adapted from **kandinsky-image-sr**, copyright (c) 2026
kandinskylab and copyright (c) 2026 gen-ai-team, MIT, commit
`968896e3842cfba27ec459ece48091fb9d698d5c`:
https://github.com/kandinskylab/kandinsky-image-sr/tree/968896e3842cfba27ec459ece48091fb9d698d5c/src/kandinsky_image_sr
(`baked_transformer.py`), see `LICENSE-MIT.txt`, and from **Diffusers 0.41.0**
`models/transformers/transformer_kandinsky.py`, copyright 2025 The Kandinsky
Team and The HuggingFace Team, Apache-2.0, see `LICENSE-APACHE-2.0.txt`.

`nodes/impl/pytorch/kandinsky_sr.py` adapts code from the same
kandinsky-image-sr commit's `tiling.py`, `pipeline.py` and
`baked_transformer.py` (MIT, see `LICENSE-MIT.txt`): `tile_positions`,
`pad_to_min_tile`, `boundary_aware_window`, the creativity table
(`CREATIVITY_TIMESTEPS`), `autocast`, `timestep_index` and the per-tile
arithmetic of `upscale`.

`vae.py` is adapted from Diffusers 0.41.0 `models/autoencoders/autoencoder_kl.py`,
`vae.py`, `models/unets/unet_2d_blocks.py`, `models/resnet.py`,
`models/attention_processor.py`, `models/downsampling.py` and
`models/upsampling.py`, copyright 2025 The HuggingFace Team, Apache-2.0.

chaiNNer-C modifications: plain `torch.nn` modules with no Diffusers import;
only the baked, text-free path the published checkpoint uses (no text
encoder, cross-attention, sparse attention, visual conditioning or unbaked
modulation); attention through `torch.nn.functional.scaled_dot_product_attention`
directly; table buffers take their dtype from the loaded file instead of a
fixed BF16 modulation table; the VAE keeps only the FLUX layout's encoder,
decoder and middle-block attention, with `encode` returning the latent mode.
Parameter and buffer names equal the published checkpoint's. The arithmetic,
including the float32 islands and the rotary step's rounding to bfloat16, is
unchanged. Model weights are separate downloads and are not distributed here.
