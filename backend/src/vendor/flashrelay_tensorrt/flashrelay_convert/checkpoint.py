"""Load FlashRelay checkpoints (.safetensors / .pth) and verify structure."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any
import zipfile

from . import UserError
from .vendor.flashrelay_arch import detect_checkpoint_schema, normalize_state_dict

STATE_KEYS = ("params_ema", "params", "state_dict", "model")


def read_state(path: Path, state_key: str | None) -> tuple[dict[str, Any], str | None]:
    """Read a finite tensor state dict from .safetensors or .pth."""
    import torch

    if path.suffix.lower() == ".safetensors":
        if state_key:
            raise UserError(
                f"{path.name} is a .safetensors file, which holds one state dict: omit --state-key."
            )
        from safetensors import SafetensorError
        from safetensors.torch import load_file

        try:
            state = load_file(str(path), device="cpu")
        except (SafetensorError, OSError) as error:
            raise UserError(f"{path.name} cannot be read as safetensors: {error}") from error
    else:
        try:
            content = torch.load(path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, EOFError, zipfile.BadZipFile, RuntimeError) as error:
            first = (str(error).strip() or type(error).__name__).splitlines()[0]
            raise UserError(f"{path.name} cannot be read as a .pth checkpoint: {first}") from error
        if not isinstance(content, dict):
            raise UserError(f"{path.name} does not hold a dictionary of weights.")
        if state_key is None:
            state_key = next((k for k in STATE_KEYS if isinstance(content.get(k), dict)), None)
        if state_key is None:
            state = content
        elif isinstance(content.get(state_key), dict):
            state = content[state_key]
        else:
            keys = ", ".join(str(k) for k in content)
            raise UserError(f"{path.name} has no state dict under {state_key!r}; its keys: {keys}.")

    if not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise UserError(
            f"{path.name} holds no state dict of tensors"
            + (f" under {state_key!r}" if state_key else "")
            + "; --state-key chooses the entry that holds the weights."
        )
    try:
        state = normalize_state_dict(state)
    except ValueError as error:
        raise UserError(f"{path.name} has an invalid FlashRelay state dict: {error}") from error
    if any(v.is_floating_point() and not torch.isfinite(v).all().item() for v in state.values()):
        raise UserError(f"{path.name} holds weights that are not finite numbers.")
    return state, state_key


def detect(state: dict[str, Any]) -> tuple[int, bool, bool, int]:
    """Verify a FlashRelay state dict and return `(scale, slow_gains_folded, wn_folded, arch_version)`."""
    required = ("stem_full.weight", "stem_pack.weight", "atd_g4.gate", "g5_blocks.12.proj.weight")
    if not all(k in state for k in required):
        raise UserError("The file's weights do not match the FlashRelay architecture.")
    if "atd_g2.gate" in state or "groups.3.blocks.6.proj.weight" in state or "g5_blocks.13.proj.weight" in state:
        raise UserError("The file's weights do not match the released FlashRelay architecture.")
    ln_present = any(
        (k.endswith(".norm1.weight") or k.endswith(".norm2.weight")) and v.is_floating_point()
        for k, v in state.items()
    )
    if not ln_present:
        raise UserError("The file is missing FlashRelay LayerNorm weights.")
    arch_version, slow_gains_folded, wn_folded = detect_checkpoint_schema(state)
    if arch_version not in (1, 2):
        raise UserError(f"Unsupported FlashRelay checkpoint arch_version={arch_version}.")
    return 2, slow_gains_folded, wn_folded, arch_version
