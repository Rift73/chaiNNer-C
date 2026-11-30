# Kandinsky ImageSR 2.0 in chaiNNer-C

Kandinsky ImageSR 2.0 is a generative super-resolution model: a diffusion transformer restores the enlarged picture in
a single step, in latent space. Model and code: Kandinsky Lab, `kandinskylab/Kandinsky-ImageSR-2.0` on Hugging Face,
MIT licence.

## Get the model

The first upscale downloads the official model, about 8.1 GB, into the backend's storage folder at
`kandinsky-sr-model/44f95143faaac940723baba66e82ad01e8f0cba7/`, with progress on the node. A stopped or broken
download resumes on the next run; each file must match its pinned SHA-256 (a mismatch is deleted and reported). Files
already there are never downloaded again.

## The node

**Upscale Image (Kandinsky)** (PyTorch > Processing) takes an RGB Image (no alpha) and:

| Input | Values | Effect |
| --- | --- | --- |
| Scale | 1x (Enhance), 2x, 4x; default 4x | The output is this many times the input's width and height; 1x cleans a picture at its own size |
| Creativity | 0 to 8, default 4 | How much detail the model may invent; lower values keep fine text and small details closer to the input |
| Backend | PyTorch, TensorRT, TensorRT FP8; default PyTorch | TensorRT runs a compiled engine, built for the GPU on the first use; TensorRT FP8 computes the transformer's learned layers and its attention in 8-bit floating point and can change fine detail |

Measured on an RTX 5090 (one 1024-pixel tile; a 1920x1080 picture at 4x is 60 tiles; card memory is the whole
card's peak during that picture above its idle use):

| Backend | What it is | Tile | 1920x1080 at 4x | Card memory | Accuracy |
| --- | --- | --- | --- | --- | --- |
| PyTorch | The model as published, in BF16, with faster forms of its group norms and transformer steps | 429 ms | 26.7 s | 11.5 GB held by PyTorch | Within BF16 rounding of the published model: relative L2 0.005 to 0.014 on the test tiles |
| TensorRT | A compiled BF16 engine, built once for the GPU (about 2 minutes) | 290 ms | 18.0 s | 11.1 GB | Differs from PyTorch about as much as BF16 rounding itself moves the result: 43 to 53 dB against the published model on the test pictures, 45.4 dB against the PyTorch backend on the 1920x1080 picture |
| TensorRT FP8 | A compiled engine whose transformer computes its learned layers and its attention in 8-bit floating point; RTX 40 series or newer | 202 ms | 12.4 s | 7.4 GB | Close to PyTorch, with fine detail that can change, more at high creativity: 41 to 50 dB against the published model on the test pictures, 40.9 dB against the PyTorch backend on the 1920x1080 picture |

The model works on 1024-pixel tiles that overlap and blend into each other, so the time grows with the size of the
output. For alpha: Split Transparency, Resize (Lanczos) the alpha, Merge Transparency.

The node keeps the loaded model on the GPU between runs, so only the first run of a node pays for loading it. It is
freed when the node leaves the chain or with the node's Clear action.

## Requirements

An NVIDIA GPU with BF16 support (RTX 30 series or newer). Turn off CPU mode in the PyTorch settings. The node does not
run on the CPU or on AMD GPUs.

Which cards can use which backend, from measurements on one RTX 5090 only (other cards were not measured):

| Backend | Card memory a run used | Also needed |
| --- | --- | --- |
| PyTorch | 11.5 GB held by PyTorch (10.3 GB in tensors) | |
| TensorRT | 11.1 GB above the card's idle use | Building the engine once: 13 GB of card memory free and about 23 GiB of free PC memory |
| TensorRT FP8 | 7.4 GB above the card's idle use; RTX 40 series or newer | Building the engine once: 13 GB of card memory free and about 17 GiB of free PC memory |

A card with less than 13 GB in all cannot build either engine and is told so; a build that fails for a reason that
would repeat on that card is remembered and reported at once on later runs (the node's Clear action forgets it). The
PyTorch backend does not depend on either.

## Licences

The model and its code are MIT-licensed by Kandinsky Lab. The VAE is taken from FLUX.1-schnell (Apache-2.0). The
notices ship in [`backend/src/vendor/kandinsky_sr/`](../backend/src/vendor/kandinsky_sr/NOTICE.md).

## PyTorch backend (maintainers)

The models the PyTorch backend keeps (`kandinsky_sr_cache.lease_models`, CUDA only) are changed in place by
`kandinsky_sr_fast.accelerate`; the vendored classes are not, so the engine build's check reference and the parity
tests still run the published arithmetic. Each VAE group norm computes its statistics as two reductions over the
whole GPU (PyTorch's own kernel gives each of the 32 groups one thread block: 51 ms of a 512 ms tile), the decoder
runs without autocast as the encoder does (its group norms and SiLU stay in BF16 instead of a float32 round trip),
and each transformer block writes its modulation, gates, bias and rotary step as single kernels. Paired on an RTX
5090, both forms loaded in one process: 518 ms to 429 ms per tile on a real tile and on the seeded check tile (card
temperature at most 67 C, the card and the PC's CPUs otherwise idle); relative L2 against the published arithmetic
0.0068, 0.0047 and 0.0137 on three real tiles and 0.0422 on the seeded check tile, each under its one-BF16-step
floor (0.016 and 0.0455). The 1920x1080 picture at 4x was not timed with this code (27.5 s before the group norms wrote
contiguous output; they wrote the convolution's channels-last layout, which kept the next convolutions slower). The engines' check values against the new PyTorch tile: BF16 0.0575, FP8 0.1375 (against the published
arithmetic 0.0580 and 0.1379). Measured and left out: the upsampler as phase convolutions (8.5 ms; its code lives in
the export module, which imports ONNX) and CUDA-graph replay of the tile (7 ms; a capture and its first-replay check
per picture would take about as much). The attention runs PyTorch's memory-efficient kernel, 118 ms of a tile
against the engine's 39 ms; the other attention backends gave nothing here.

## TensorRT engines (maintainers)

The TensorRT backends run one engine per tile: the fused `tile` graph of `kandinsky_sr_trt_models.py` (enlarged
pixels and the creativity's table row in, the restored tile out), at the one fixed tile shape. The picture-level work
(tiling, enlarging, blending, progress) is `kandinsky_sr.upscale_tiles`, shared with PyTorch.

- **First use.** The node builds the engine in a separate process (`kandinsky_sr_trt_build.py`, at most 20 minutes,
  about six times a build without timing cache; a second build of the same precision waits for it 30 minutes):
  it loads the downloaded model, computes the PyTorch tile of a seeded check tile and keeps it, exports the graph,
  compiles it (strongly typed, weight streaming, the builder settings of VOSR's engines), then runs the engine on the
  same tile and compares it with the kept tile, so the models are loaded once. Only an engine that passes is published
  (a failed build keeps only its `build.log`), and a published set that no longer matches its manifest is moved aside
  and built again. Plans are stored Zstandard-compressed. On an RTX 5090 a BF16 build took 89 s (export 41 s,
  compile 35 s, check 11 s; plan 6.3 GB) and an FP8 build 117 s (export 46 s, FP8 edit 1 s, compile 62 s, check
  5 s; plan 3.4 GB), each with the timing cache of an earlier build; the card peaked 12.4 and 12.8 GB above its idle
  use.
- **The check.** Relative L2 against the PyTorch BF16 tile on the seeded tile, at two table rows (the default
  creativity at 4x and the largest timestep), each run twice and required equal. It catches a broken engine, not
  another GPU's rounding, so its bounds are multiples of the BF16 rounding floor there (PyTorch against itself with
  3000 of its values moved by one BF16 step: 0.0455 on an RTX 5090). BF16: at most 0.14, about three times the
  floor; the engine gives 0.058, and on real tiles it stays within 1.2 to 1.3 times their floors. FP8: at most 0.27,
  about six times the floor; the engine gives 0.138 (0.126 with only the linear layers in FP8).
- **Failures.** A failure that would repeat (the check, TensorRT refusing the graph, the engine not loading on this
  GPU, FP8 weight maxima that cannot scale) is written as `failed.json` into the
  identity's folder, and later runs report it at once with the PyTorch hint until the identity changes or the node is
  cleared. Memory, a stop, the time limit and a full disk are not remembered. Before a build: 13 GB card memory free,
  a card of at least 13 GB, 23 GiB (BF16) or 17 GiB (FP8) of free PC memory, and 18 GB (BF16) or 14 GB (FP8) of free
  disk (the ONNX weights' share of that is estimated, not measured).
- **Attention forms.** Every attention is exported with BF16 scores. TensorRT fuses the transformer's 50 into one
  kernel each that keeps the scores in float32 inside (`kgen` `_gemm_mha_v2_myl0_<n>`, tactic `_gemm_mha_v2_0x<hash>`,
  on an RTX 5090 with TensorRT 11.4). It does not fuse the VAE's two 512-wide heads, in BF16 or FP8: a BF16 scores
  GEMM (float32 accumulation inside), a softmax layer of its own (`__myl_MulMaxrSubExpSumDiv`, BF16 in and out) and a
  BF16 product GEMM. That engine passes the check (BF16 0.0578, FP8 0.1365 on the seeded tile) and is the one whose
  pictures were approved. The build compiles with detailed profiling verbosity and records which attentions are
  fused (`kandinsky_sr_trt_build.attention_fusion`: fused when the layer computing a Softmax also computes both of
  its MatMuls) in the check records of `manifest.json` and in `build.log`; fusion alone fails nothing, and an unfused
  transformer attention only adds a log line that the engine will be slower than measured. Only when the check fails
  while a VAE attention is unfused is the VAE exported again with explicit float32 scores and checked
  (`choose_form`; `vae_attention` in the record names the form kept); a failure of both names both values. Measured
  on the RTX 5090 against the float32-scores form, same session, 30 calls each: BF16 294.4 against 295.6 ms and
  303.8 against 303.1 ms (equal within noise), FP8 202.1 against 207.4 ms and 202.0 against 206.3 ms (float32 scores
  2.1 to 2.6 % slower), the same check values, weights and 2.29 GB of working memory.
- **Loading.** A cached plan reaches TensorRT through `vosr2_plan_file.plan_reader`, at most one 64 MiB frame per
  read with eight frames decompressing ahead. Measured on the 6.3 GB BF16 plan (private bytes every 100 ms, above
  the process's baseline): 8.9 GB at the peak against 24.3 GB with `open_plan`, 3.7 against 7.6 s; after either
  load the engine itself keeps 8.0 GB in host memory (its weights, with weight streaming).
  VOSR's stages keep `open_plan`, which holds a compressed plan whole twice: VOSR is released, its plans are about
  1.2 GB, and its load path was not measured again here.
- **GPU memory.** The build process caps PyTorch's allocator at 13 GB (`BUILD_MEMORY_CAP_GB`) and a build starts only
  with 13 GB free (`BUILD_FREE_BYTES`). Measured on an RTX 5090: with caps of 13 and 12 GB the export, the compile and
  the check pass with the card at most 12.0 GB above its idle use (export 12.0, compile 9.3, check 11.0); with
  11.5 GB the export runs out of memory; uncapped, the allocator keeps freed blocks and the export reached 15.4 GB.
- **An exact rewrite in the export.** It measured faster on an RTX 5090 with the tile within 1.31 times the
  one-BF16-step floor on every test input. Each decoder upsampler (nearest 2x, then a 3x3
  convolution) is exported as one 2x2 convolution per output phase on the small picture plus a depth-to-space step
  (`PhaseUpsample`): equal in real arithmetic, borders included, with 16 multiply-adds per source pixel in place of
  36 (1.7 % of the tile); its kernels are the 3x3 taps that fall on one source pixel, summed in float32.
- **CUDA graphs.** The tile session replays its engine call as a CUDA graph from the second call on (VOSR's
  `Replays`): a tile's 821 kernels then start without launch gaps. On an RTX 5090 the GPU ran no kernel for 0.12 %
  of a 60-tile picture, against 0.63 % without; the FP8 engine, 0.07 %. A session's first replay is compared once with
  the plain call on the same tile (one more tile, about 290 ms BF16 and 200 ms FP8); a graph that differs is dropped
  and the folder marked as below. Where a graph cannot be captured the call runs plainly: always on
  ROCm, for that shape when the capture finds no memory, and after a capture that CUDA rejects (which marks the
  storage folder, so later runs go plain, and asks for a restart).
- **Where.** `<storage>/kandinsky-sr-tensorrt-bf16/<identity>/` and `<storage>/kandinsky-sr-tensorrt-fp8/<identity>/`,
  with `manifest.json` (the identity and the check's numbers) and `build.log`. The identity hashes the vendored model
  code, the export, the build, the FP8 edit (FP8 only), the pinned checkpoint, the torch, ONNX and TensorRT versions,
  the GPU and its compute capability, and for FP8 the table of scales (`kandinsky_sr_engine_cache.tile_identity`).
  Sets of other versions are deleted after 14 days unused. Known cause of rebuilds: the identity hashes whole files,
  so an edit of `vosr2_trt_compile.py` that only VOSR uses, or of a docstring in a hashed file, builds every
  Kandinsky engine again.
- **Diagnostic graphs.** `kandinsky_sr_trt_models` also exports the `encoder`, `transformer` and `decoder` graphs
  alone and every graph in float32. The product builds only `tile` in BF16; the others serve the CPU tests and
  diagnosis (comparing a part of the tile against PyTorch located today's rounding source), and stay in the module
  because they are the same code paths as `tile`.
- **FP8.** `kandinsky_sr_fp8.quantize_graph` puts FP8 quantize/dequantize pairs (E4M3, scale = maximum / 448) on
  both operands of each block's six linear layers (one scalar per activation, weights per output channel) and of its
  two attention products (query and key after their norm and rotary step, the softmax weights at a maximum of 1, the
  value). The patch embedding, the output layer, the norms, the tables and the whole VAE stay as in BF16. On an RTX
  5090 TensorRT runs all 300 linear layers on FP8 GEMMs and keeps each block's attention one fused kernel with FP8
  inputs (fused attention 43 to 23 ms of a profiled tile). FP8 attention took 7 % off the tile against FP8 on the
  linear layers alone, with relative L2 against PyTorch 1.06 to 1.14 times theirs on real tiles. A probe with the
  decoder's convolutions in FP8 as well was 8 % faster but its 4x pictures lost 0.8 to 4.5 dB against PyTorch; it
  was removed.
- **FP8 scales.** FP8 needs `backend/src/nodes/impl/pytorch/kandinsky_sr_fp8_scales.json` (format 2), the activation
  maxima of the transformer's quantized layers and of its attention operands. It is measured once per checkpoint on an NVIDIA GPU with
  `native/tools/kandinsky_fp8_scales.py <model folder> <pictures> [--video <file> --frames <n> ...]`, which cuts tiles
  as the node does at 1x, 2x and 4x and runs every creativity row of each scale; the file is committed with the
  application. Without it, TensorRT FP8 stops with an error that names the file.
