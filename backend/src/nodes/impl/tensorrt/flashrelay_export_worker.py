"""Export a FlashRelay x2 state dict to its TensorRT-only ONNX in a child process
(flashrelay.py runs it from backend/src, on the CPU): the vendored converter's own
export_onnx, written as the converter writes it (its manifest in the ONNX's metadata).
The state is a loaded model's, which the model library prepared for export: its slow
gains and weight norms are folded (the converter's checkpoint.detect guesses that from
the LayerNorm weights for a state without the version 2 marker and takes a trained
model's folded state for unfolded, so it is not asked). ARCH_VERSION is the
architecture's version (flashrelay.py reads it from the state's marker). With no size
the ONNX takes every size.

The engine runs the model's body in FP16: a model whose values pass FP16's range gives
NaN everywhere. The converter's export calibrates the tail on three 64x64 patches and
divides its layers by a power of two (restored inside its plugin) or keeps them in
FP32; check_range then refuses a model whose values in the engine still pass FP16's
range (a trained FlashRelay x2's tail reached 379,133 at 576x576, another of the same
training 45,675).

    python -m nodes.impl.tensorrt.flashrelay_export_worker CHECKPOINT ONNX ARCH_VERSION
        [HxW]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from ..pytorch.vosr2_process import end_with_parent

# The size of the converter's check image the range is measured on
RANGE_SIZE = (256, 256)
# The tail layers the converter's export keeps in FP32 (tail precision "fp32"), and of
# them those it divides by the tail scale otherwise (its _condition_tail_range)
TAIL_LAYERS = ("conv_after", "tail_unpack", "side_unpack", "tail_mix")
RESCALED_LAYERS = TAIL_LAYERS[1:]


def check_range(checkpoint: Path, arch_version: int, graph: dict[str, Any]) -> None:
    """Refuse a prepared FlashRelay state whose values in the engine pass FP16's range:
    the model in FP32 on the CPU on the converter's check image, the largest magnitude
    any module outputs, as the export's graph (its manifest's) holds it: the tail
    layers divided by its tail scale, or left out when they run in FP32."""
    import torch
    from safetensors.torch import load_file

    from vendor.flashrelay_tensorrt.flashrelay_convert.reference import check_input
    from vendor.flashrelay_tensorrt.flashrelay_convert.vendor.flashrelay_arch import (
        flashrelay,
    )

    with torch.device("cpu"):
        model = flashrelay(scale=2, arch_version=arch_version)
    model.eval().requires_grad_(False)
    model.fold_for_export()
    model.fold_weight_norms()
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    peaks: dict[str, float] = {}
    for name, module in model.named_modules():
        if name:
            module.register_forward_hook(
                lambda _module, _args, output, name=name: (
                    peaks.__setitem__(
                        name,
                        max(peaks.get(name, 0.0), output.abs().max().item()),
                    )
                    if isinstance(output, torch.Tensor)
                    else None
                )
            )
    with torch.inference_mode():
        model(torch.from_numpy(check_input(RANGE_SIZE)))
    if graph["tail_precision"] == "fp32":
        for name in TAIL_LAYERS:
            del peaks[name]
    else:
        for name in RESCALED_LAYERS:
            peaks[name] /= graph["tail_scale"]
    name, peak = max(peaks.items(), key=lambda item: item[1])
    if peak > torch.finfo(torch.float16).max:
        raise ValueError(
            f"This FlashRelay model's values reach {peak:,.0f} in {name}. Its TensorRT"
            " route runs the model's body in FP16, which holds values up to 65,504, so"
            " this model cannot run through TensorRT; use the PyTorch backend."
        )


def main(
    checkpoint: str, onnx_path: str, arch_version: str, size: str | None = None
) -> None:
    from vendor.flashrelay_tensorrt.flashrelay_convert.onnx_export import export_onnx

    shape = None
    if size is not None:
        height, width = size.split("x")
        shape = int(height), int(width)
    onnx_bytes, manifest = export_onnx(
        Path(checkpoint),
        scale=2,
        size=shape,
        state_key=None,
        slow_gains_folded=True,
        wn_folded=True,
        arch_version=int(arch_version),
    )
    check_range(Path(checkpoint), int(arch_version), manifest["graph"])
    Path(onnx_path).write_bytes(onnx_bytes)


if __name__ == "__main__":
    end_with_parent()
    main(*sys.argv[1:])
