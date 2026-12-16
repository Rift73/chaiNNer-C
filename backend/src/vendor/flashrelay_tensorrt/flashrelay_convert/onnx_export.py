"""Export a FlashRelay checkpoint to a TensorRT-only ONNX graph.

Applies three passes automatically:
  1. Folds SlowGain x4 and Q/K/Gate weight norms, materializes plugin buffers,
     and traces the FlashRelay graph (fixed `--size WxH` or dynamic height/width).
  2. Rewrites stem packing and tail bicubic output cast to fused plugin nodes.
  3. Applies offline weight packing with shared-bias deduplication and embeds a
     JSON manifest in `metadata_props["flashrelay.tensorrt.export"]`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import MethodType
from typing import Any

import numpy as np
import onnx
from onnx import helper as oh
from onnx import numpy_helper as nh
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from . import UserError
from .checkpoint import read_state
from .sizes import ALIGNMENT, check_indexing
from .vendor import flashrelay_arch as arch
from .vendor.flashrelay_arch import (
    BifocalBlock,
    FlashRelay,
    FlashRelayGroup,
    PhaseCrossing,
    RegionalFlashATD,
    SideTappedPhaseHead,
    _fourier_local_and_axis,
)

MANIFEST_KEY = "flashrelay.tensorrt.export"
INPUT_NAME = f"input_aligned_{ALIGNMENT}"
OUTPUT_NAME = "output"
DYNAMIC_TRACE_SIZE = (256, 256)


def _sizes4(val: Any) -> list[int | None]:
    sz = val.type().sizes()
    if sz is not None and len(sz) == 4:
        return list(sz)
    vsz = val.type().varyingSizes()
    if vsz is not None and len(vsz) == 4:
        return list(vsz)
    return [None, None, None, None]


def _half_dim(d: int | None) -> int | None:
    return (d // 2) if isinstance(d, int) else None


def _double_dim(d: int | None) -> int | None:
    return (d * 2) if isinstance(d, int) else None


def _tile_count_dim(h: int | None, w: int | None) -> int | None:
    if isinstance(h, int) and isinstance(w, int):
        return ((h + 15) // 16) * ((w + 15) // 16)
    return None


# ---------------------------------------------------------------------------
# Symbolic TensorRT plugin autograd stubs (fixed & dynamic spatial dimensions)
# ---------------------------------------------------------------------------

class _CelV2ProjAddOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, b_or_z: Tensor, skip: Tensor, mode: int) -> Tensor:
        return torch.empty_like(skip)

    @staticmethod
    def symbolic(g, x, w, b_or_z, skip, mode):
        return g.op("CelV2ProjAdd_TRT", x, w, b_or_z, skip, mode_i=mode).setType(skip.type())


class _C10CrossNormOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gn, off, wph, bph, s, v2_rms: int = 0) -> tuple[Tensor, Tensor]:
        return torch.empty_like(s), torch.empty_like(s)

    @staticmethod
    def symbolic(g, x, gn, off, wph, bph, s, v2_rms=0):
        if int(v2_rms):
            bo, go = g.op("C10CrossNorm_TRT", x, gn, off, wph, bph, s, v2_rms_i=1, outputs=2)
        else:
            bo, go = g.op("C10CrossNorm_TRT", x, gn, off, wph, bph, s, outputs=2)
        bo.setType(s.type())
        go.setType(s.type())
        return bo, go


class _C31RMSCondOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return torch.empty_like(x)

    @staticmethod
    def symbolic(g, x):
        return g.op("C31RMSCond_TRT", x).setType(x.type())


class _C10NormGemmOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: Tensor, lw: Tensor, lb: Tensor, w: Tensor, b: Tensor, n_out: int, do_gelu: int, qk_norm: int = 0
    ) -> Tensor:
        return torch.empty(x.shape[0], x.shape[1], x.shape[2], n_out, device=x.device, dtype=x.dtype)

    @staticmethod
    def symbolic(g, x, lw, lb, w, b, n_out, do_gelu, qk_norm=0):
        sz = _sizes4(x)
        if int(qk_norm):
            node = g.op("C10NormGemm_TRT", x, lw, lb, w, b, n_out_i=n_out, do_gelu_i=do_gelu, qk_norm_i=1)
        else:
            node = g.op("C10NormGemm_TRT", x, lw, lb, w, b, n_out_i=n_out, do_gelu_i=do_gelu)
        return node.setType(x.type().with_sizes([sz[0], sz[1], sz[2], n_out]))


class _C10ProjFuseOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: Tensor, w1: Tensor, b1: Tensor, skip: Tensor, lw: Tensor, lb: Tensor,
        w2: Tensor, b2: Tensor, n_out: int, do_gelu: int,
    ) -> tuple[Tensor, Tensor]:
        return (
            torch.empty(skip.shape[0], skip.shape[1], skip.shape[2], n_out, device=skip.device, dtype=skip.dtype),
            torch.empty_like(skip),
        )

    @staticmethod
    def symbolic(g, x, w1, b1, skip, lw, lb, w2, b2, n_out, do_gelu):
        sz = _sizes4(skip)
        out, s = g.op("C10ProjFuse_TRT", x, w1, b1, skip, lw, lb, w2, b2, n_out_i=n_out, do_gelu_i=do_gelu, outputs=2)
        out.setType(skip.type().with_sizes([sz[0], sz[1], sz[2], n_out]))
        s.setType(skip.type())
        return out, s


class _C10SpatialFFNFc2AddOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip) -> Tensor:
        return torch.empty_like(skip)

    @staticmethod
    def symbolic(g, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip):
        return g.op("C10SpatialFFNFc2Add_TRT", h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip).setType(skip.type())


class _C10SpatialFFNFc2SubOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip, u_sub) -> Tensor:
        return torch.empty_like(skip)

    @staticmethod
    def symbolic(g, h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip, u_sub):
        return g.op("C10SpatialFFNFc2Sub_TRT", h, ln_w, ln_b, dw_w, dw_b, w_fc2, b_fc2, skip, u_sub).setType(skip.type())


class _C11BifocalOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, qkvg: Tensor, pqn: Tensor, pkn: Tensor, n_near: int, near_shift: int,
        far_shift: int, half_qk: int, far_ws: int, pqf: Tensor | None = None, pkf: Tensor | None = None,
    ) -> Tensor:
        return torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, n_near, near_shift, far_shift, half_qk, far_ws, pqf=None, pkf=None):
        sz = _sizes4(qkvg)
        args = [qkvg, pqn, pkn] if n_near == 4 else [qkvg, pqn, pkn, pqf, pkf]
        return g.op(
            "C11Bifocal_TRT", *args,
            n_near_i=n_near, near_shift_i=near_shift, far_shift_i=far_shift, half_qk_i=half_qk, far_ws_i=far_ws,
        ).setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))


class _PhaseRelayStemPack01Op(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat: Tensor, raw_full_nhwc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h2, w2 = feat.shape[2] // 2, feat.shape[3] // 2
        return (
            torch.empty_like(raw_full_nhwc),
            torch.empty(feat.shape[0], h2, w2, 76, device=feat.device, dtype=feat.dtype),
            torch.empty(feat.shape[0], h2, w2, 76, device=feat.device, dtype=feat.dtype),
        )

    @staticmethod
    def symbolic(g, feat, raw_full_nhwc):
        sz = _sizes4(feat)
        full, p0, p1 = g.op("PhaseRelayStemPack01_TRT", feat, raw_full_nhwc, outputs=3)
        full.setType(raw_full_nhwc.type())
        p0.setType(feat.type().with_sizes([sz[0], _half_dim(sz[2]), _half_dim(sz[3]), 76]))
        p1.setType(feat.type().with_sizes([sz[0], _half_dim(sz[2]), _half_dim(sz[3]), 76]))
        return full, p0, p1


class _PhaseRelayChartInSingleOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, full_nhwc, e_w) -> Tensor:
        return torch.empty_like(dy)

    @staticmethod
    def symbolic(g, dy, full_nhwc, e_w):
        return g.op("PhaseRelayChartIn_TRT", dy, full_nhwc, e_w, dual_i=0).setType(dy.type())


class _RelayDualCatDiffGemmSub1Op(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_state: Tensor, z0: Tensor, h1: Tensor, h2: Tensor, u: Tensor, w_all: Tensor, h13: Tensor, alpha_u: float) -> Tensor:
        return torch.empty_like(y_state)

    @staticmethod
    def symbolic(g, y_state, z0, h1, h2, u, w_all, h13, alpha_u):
        return g.op(
            "RelayDualCatDiffGemm_TRT", y_state, z0, h1, h2, u, w_all, h13,
            n_extra_i=1, alpha_u_f=alpha_u, sub_mode_i=1,
        ).setType(y_state.type())


class _RelayDualPhaseGateCatOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ab: Tensor, t_act: Tensor, ln_w: Tensor, ln_b: Tensor, dw_w: Tensor, dw_b: Tensor) -> Tensor:
        return torch.empty(ab.shape[0], ab.shape[1], ab.shape[2], 80, device=ab.device, dtype=ab.dtype)

    @staticmethod
    def symbolic(g, ab, t_act, ln_w, ln_b, dw_w, dw_b):
        sz = _sizes4(ab)
        return g.op("RelayDualPhaseGateCat_TRT", ab, t_act, ln_w, ln_b, dw_w, dw_b).setType(
            ab.type().with_sizes([sz[0], sz[1], sz[2], 80])
        )


class _RelayRefineTailInOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, body_up: Tensor, side_up: Tensor, full: Tensor) -> Tensor:
        return torch.empty(2, full.shape[1], full.shape[2], 48, device=full.device, dtype=body_up.dtype)

    @staticmethod
    def symbolic(g, body_up, side_up, full):
        sz = _sizes4(full)
        return g.op("RelayRefineTailIn_TRT", body_up, side_up, full).setType(
            body_up.type().with_sizes([2, sz[1], sz[2], 48])
        )


class _RelayRefineTailOutSourceOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_t: Tensor, full: Tensor, sp0: Tensor, sp1: Tensor, g_state: Tensor, tail_scale: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
        return (
            torch.empty(1, full.shape[1], full.shape[2], 32, device=full.device, dtype=full.dtype),
            torch.empty(1, full.shape[1], full.shape[2], 16, device=full.device, dtype=full.dtype),
            torch.empty_like(g_state),
        )

    @staticmethod
    def symbolic(g, raw_t, full, sp0, sp1, g_state, tail_scale=1.0):
        sz = _sizes4(full)
        ts = float(tail_scale)
        if ts != 1.0:
            t, p, s = g.op("RelayRefineTailOutSource_TRT", raw_t, full, sp0, sp1, g_state, tail_scale_f=ts, outputs=3)
        else:
            t, p, s = g.op("RelayRefineTailOutSource_TRT", raw_t, full, sp0, sp1, g_state, outputs=3)
        t.setType(full.type().with_sizes([1, sz[1], sz[2], 32]))
        p.setType(full.type().with_sizes([1, sz[1], sz[2], 16]))
        s.setType(g_state.type())
        return t, p, s


class _RelayRefinePackPhaseInOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t_act: Tensor, dv_pu: Tensor, full: Tensor, p_bar: Tensor, scale: float) -> Tensor:
        return torch.empty(1, full.shape[1], full.shape[2], 64, device=full.device, dtype=full.dtype)

    @staticmethod
    def symbolic(g, t_act, dv_pu, full, p_bar, scale):
        sz = _sizes4(full)
        return g.op("RelayRefinePackPhaseIn_TRT", t_act, dv_pu, full, p_bar, scale_f=float(scale)).setType(
            full.type().with_sizes([1, sz[1], sz[2], 64])
        )


class _BandRelayBicubicAddNHWCOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_lr: Tensor, res16_nhwc: Tensor) -> Tensor:
        return torch.empty(x_lr.shape[0], x_lr.shape[1], x_lr.shape[2] * 2, x_lr.shape[3] * 2, device=x_lr.device, dtype=torch.float32)

    @staticmethod
    def symbolic(g, x_lr, res16_nhwc):
        sz = _sizes4(x_lr)
        return g.op("BandRelayBicubicAddNHWC_TRT", x_lr, res16_nhwc).setType(
            x_lr.type().with_sizes([sz[0], sz[1], _double_dim(sz[2]), _double_dim(sz[3])])
        )


class _C24IETv2SeedOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, near_shift, half_qk):
        nt = ((qkvg.shape[1] + 15) // 16) * ((qkvg.shape[2] + 15) // 16)
        out = torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)
        s_ids = torch.empty(2, nt, 4, device=qkvg.device, dtype=torch.int32)
        s_mass = torch.empty(2, nt, 4, device=qkvg.device, dtype=torch.float32)
        return out, s_ids, s_mass

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, near_shift, half_qk):
        sz = _sizes4(qkvg)
        nt_dim = _tile_count_dim(sz[1], sz[2])
        out, s_ids, s_mass = g.op(
            "C24IETv2Bifocal_TRT",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq,
            near_shift_i=near_shift, mode_i=0, emit_ids_i=1, half_qk_i=half_qk, outputs=3,
        )
        out.setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))
        s_ids.setType(qkvg.type().with_dtype(torch.int32).with_sizes([2, nt_dim, 4]))
        s_mass.setType(qkvg.type().with_dtype(torch.float32).with_sizes([2, nt_dim, 4]))
        return out, s_ids, s_mass


class _C24IETv2ExploreEmitOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        nt = ((qkvg.shape[1] + 15) // 16) * ((qkvg.shape[2] + 15) // 16)
        out = torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)
        e_ids = torch.empty(2, nt, 4, device=qkvg.device, dtype=torch.int32)
        return out, e_ids

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        sz = _sizes4(qkvg)
        nt_dim = _tile_count_dim(sz[1], sz[2])
        out, e_ids = g.op(
            "C24IETv2Bifocal_TRT",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass,
            near_shift_i=near_shift, mode_i=1, emit_ids_i=1, half_qk_i=half_qk, outputs=2,
        )
        out.setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))
        e_ids.setType(qkvg.type().with_dtype(torch.int32).with_sizes([2, nt_dim, 4]))
        return out, e_ids


class _C24IETv2ExploreOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        return torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass, near_shift, half_qk):
        sz = _sizes4(qkvg)
        return g.op(
            "C24IETv2Bifocal_TRT",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq, seed_ids, seed_mass,
            near_shift_i=near_shift, mode_i=1, emit_ids_i=0, half_qk_i=half_qk,
        ).setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))


class _C24IETv2ReuseOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkvg, pqn, pkn, pq_loc, pk_loc, freq, reuse_ids, near_shift, half_qk):
        return torch.empty(qkvg.shape[0], qkvg.shape[1], qkvg.shape[2], 128, device=qkvg.device, dtype=qkvg.dtype)

    @staticmethod
    def symbolic(g, qkvg, pqn, pkn, pq_loc, pk_loc, freq, reuse_ids, near_shift, half_qk):
        sz = _sizes4(qkvg)
        return g.op(
            "C24IETv2Bifocal_TRT",
            qkvg, pqn, pkn, pq_loc, pk_loc, freq, reuse_ids,
            near_shift_i=near_shift, mode_i=2, emit_ids_i=0, half_qk_i=half_qk,
        ).setType(qkvg.type().with_sizes([sz[0], sz[1], sz[2], 128]))


class _C22AgentATDOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, dk_hat: Tensor, dv: Tensor, gate: Tensor, s_pool: Tensor, s_read: Tensor) -> Tensor:
        return torch.empty_like(x)

    @staticmethod
    def symbolic(g, x, dk_hat, dv, gate, s_pool, s_read):
        return g.op("C22AgentATD_TRT", x, dk_hat, dv, gate, s_pool, s_read).setType(x.type())


# ---------------------------------------------------------------------------
# Graph binding & precomputed buffer installation
# ---------------------------------------------------------------------------

def _qk_half_fits(
    w_q: Tensor, b_q: Tensor, g_q: Tensor, off_q: Tensor,
    w_k: Tensor, b_k: Tensor, g_k: Tensor, off_k: Tensor,
    pq: Tensor, pk: Tensor, n_heads: int, limit: float = 16000.0,
) -> int:
    """Rigorous spectral worst-case upper bound on scaled FP16 Q@K^T logits (incl. both k=16 MMA halves)."""
    c_in = float(w_q.shape[1])
    sqrt_c = math.sqrt(c_in)
    log2e_inv_sqrt24 = 1.4426950408889634 / math.sqrt(24.0)

    def _prep(w: Tensor, b: Tensor, g: Tensor, off: Tensor) -> tuple[Tensor, Tensor]:
        wd, bd, gd, od = w.double(), b.double(), g.double(), off.double()
        m = wd * gd
        m = m - m.mean(dim=1, keepdim=True)
        ctr = wd @ od + bd
        return m.view(n_heads, 24, -1), ctr.view(n_heads, 24)

    mq, cq = _prep(w_q, b_q, g_q, off_q)
    mk, ck = _prep(w_k, b_k, g_k, off_k)
    pqd, pkd = pq.double(), pk.double()

    worst = 0.0
    for h in range(n_heads):
        pos_b = float((pqd[h].abs().max(dim=0).values * pkd[h].abs().max(dim=0).values).sum().item())
        for sl in (slice(0, 24), slice(0, 16), slice(16, 24)):
            mqs, mks = mq[h, sl], mk[h, sl]
            cqs, cks = cq[h, sl], ck[h, sl]
            smax = float(torch.linalg.svdvals(mqs.t() @ mks)[0].item())
            val = (
                c_in * smax
                + sqrt_c * float((mqs.t() @ cks).norm().item())
                + sqrt_c * float((mks.t() @ cqs).norm().item())
                + float((cqs @ cks).abs().item())
            )
            if sl.stop == 24:
                val += pos_b
            worst = max(worst, val * log2e_inv_sqrt24)
    return 1 if worst < limit else 0


def _cross_c10(cr: PhaseCrossing, s: Tensor, x_primary: Tensor) -> Tensor:
    v2_rms = 1 if getattr(cr, "rms_cond", False) else 0
    b_s, gelu_b = _C10CrossNormOp.apply(x_primary, cr.norm_x.weight, cr.norm_x.bias, cr.exp_w_ph, cr.exp_b_ph, s, v2_rms)
    return (b_s.permute(0, 3, 1, 2) + cr.conv_s(gelu_b.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)


def _run_bifocal_c11(blk: BifocalBlock, qkvg: Tensor) -> Tensor:
    ns = 4 if blk.near_shift else 0
    fs = 16 if blk.far_shift else 0
    hq = int(getattr(blk, "exp_half_qk", 1))
    if blk.n_near == 4:
        return _C11BifocalOp.apply(qkvg, blk.exp_pqn, blk.exp_pkn, 4, ns, 0, hq, 32)
    return _C11BifocalOp.apply(qkvg, blk.exp_pqn, blk.exp_pkn, blk.n_near, ns, fs, hq, 32, blk.exp_pqf, blk.exp_pkf)


def _run_chain_c11(blks: list[nn.Module], x: Tensor, capture_after: set[int] | None = None) -> tuple[Tensor, dict[int, Tensor]]:
    captured: dict[int, Tensor] = {}
    for i, mod in enumerate(blks):
        if not isinstance(mod, BifocalBlock):
            if capture_after is not None and i in capture_after:
                captured[i] = x
            continue
        qn = 1 if getattr(mod, "qk_norm", False) else 0
        qkvg = _C10NormGemmOp.apply(x, mod.norm1.weight, mod.norm1.bias, mod.qkvg.weight, mod.qkvg.bias, 448, 0, qn)
        o = _run_bifocal_c11(mod, qkvg)
        h, z = _C10ProjFuseOp.apply(o, mod.proj.weight, mod.proj.bias, x, mod.norm2.weight, mod.norm2.bias, mod.ffn.fc1.weight, mod.ffn.fc1.bias, 256, 1)
        x = _C10SpatialFFNFc2AddOp.apply(h, mod.ffn.exp_ln_w, mod.ffn.exp_ln_b, mod.ffn.exp_dw_w, mod.ffn.exp_dw_b, mod.ffn.exp_fc2_wt, mod.ffn.fc2.bias, z)
        if capture_after is not None and i in capture_after:
            captured[i] = x
    return x, captured


def _group_fwd_c11(group: FlashRelayGroup, x: Tensor) -> Tensor:
    raw = list(group.blocks)
    rms_cond = bool(getattr(group, "rms_cond", False))
    if group.mid_conv is not None:
        m = group.mid_idx
        pre = [b for b in raw[:m] if isinstance(b, BifocalBlock)]
        post = [b for b in raw[m:] if isinstance(b, BifocalBlock)]
        h, _ = _run_chain_c11(pre, x) if pre else (x, {})
        hn = h.permute(0, 3, 1, 2)
        hc = _C31RMSCondOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
        h = (hn + group.mid_conv(hc)).permute(0, 2, 3, 1)
        h, _ = _run_chain_c11(post, h) if post else (h, {})
    else:
        active = [b for b in raw if isinstance(b, BifocalBlock)]
        h, _ = _run_chain_c11(active, x) if active else (x, {})
    hn = h.permute(0, 3, 1, 2)
    hc = _C31RMSCondOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
    return (hn + group.conv(hc)).permute(0, 2, 3, 1)


def _run_two_priv_sub_c11(blk1: BifocalBlock, blk2: BifocalBlock, src: Tensor) -> Tensor:
    x1, _ = _run_chain_c11([blk1], src)
    qn2 = 1 if getattr(blk2, "qk_norm", False) else 0
    qkvg2 = _C10NormGemmOp.apply(x1, blk2.norm1.weight, blk2.norm1.bias, blk2.qkvg.weight, blk2.qkvg.bias, 448, 0, qn2)
    a2 = _run_bifocal_c11(blk2, qkvg2)
    h2, z2 = _C10ProjFuseOp.apply(a2, blk2.proj.weight, blk2.proj.bias, x1, blk2.norm2.weight, blk2.norm2.bias, blk2.ffn.fc1.weight, blk2.ffn.fc1.bias, 256, 1)
    return _C10SpatialFFNFc2SubOp.apply(h2, blk2.ffn.exp_ln_w, blk2.ffn.exp_ln_b, blk2.ffn.exp_dw_w, blk2.ffn.exp_dw_b, blk2.ffn.exp_fc2_wt, blk2.ffn.fc2.bias, z2, src)


def _explore_needs_emit(roles: Mapping[int, str], exp_idx: int, n_blks: int) -> bool:
    for j in range(exp_idx + 1, n_blks):
        r = roles.get(j, "std")
        if r == "reuse":
            return True
        if r in ("seed", "explore"):
            return False
    return False


def _run_block_c24(
    blk: BifocalBlock, x: Tensor, role: str, emit_ids: bool,
    seed_state: tuple[Tensor, Tensor] | None, reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor | None]:
    qn = 1 if getattr(blk, "qk_norm", False) else 0
    qkvg = _C10NormGemmOp.apply(x, blk.norm1.weight, blk.norm1.bias, blk.qkvg.weight, blk.qkvg.bias, 448, 0, qn)
    ns = 4 if blk.near_shift else 0
    hq = int(getattr(blk, "exp_half_qk", 1))
    out_seed = seed_state
    out_reuse = reuse_ids
    if role == "seed":
        o, s_ids, s_mass = _C24IETv2SeedOp.apply(
            qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq, ns, hq,
        )
        out_seed = (s_ids, s_mass)
        out_reuse = s_ids
    elif role == "explore":
        assert seed_state is not None
        if emit_ids:
            o, e_ids = _C24IETv2ExploreEmitOp.apply(
                qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq,
                seed_state[0], seed_state[1], ns, hq,
            )
            out_reuse = e_ids
        else:
            o = _C24IETv2ExploreOp.apply(
                qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq,
                seed_state[0], seed_state[1], ns, hq,
            )
    elif role == "reuse":
        assert reuse_ids is not None
        o = _C24IETv2ReuseOp.apply(
            qkvg, blk.exp_pqn, blk.exp_pkn, blk.exp_iet_pq_loc, blk.exp_iet_pk_loc, blk.exp_iet_freq,
            reuse_ids, ns, hq,
        )
    else:
        o = _run_bifocal_c11(blk, qkvg)

    h, z = _C10ProjFuseOp.apply(
        o, blk.proj.weight, blk.proj.bias, x,
        blk.norm2.weight, blk.norm2.bias, blk.ffn.fc1.weight, blk.ffn.fc1.bias, 256, 1,
    )
    x = _C10SpatialFFNFc2AddOp.apply(
        h, blk.ffn.exp_ln_w, blk.ffn.exp_ln_b, blk.ffn.exp_dw_w, blk.ffn.exp_dw_b,
        blk.ffn.exp_fc2_wt, blk.ffn.fc2.bias, z,
    )
    return x, out_seed, out_reuse


def _group_fwd_c24(group: FlashRelayGroup, x: Tensor) -> Tensor:
    roles = group.iet_roles
    rms_cond = bool(getattr(group, "rms_cond", False))
    n_blks = len(group.blocks)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    h = x
    for i, blk in enumerate(group.blocks):
        if isinstance(blk, BifocalBlock):
            role = roles.get(i, "std")
            emit_ids = _explore_needs_emit(roles, i, n_blks) if role == "explore" else False
            h, seed_state, reuse_ids = _run_block_c24(blk, h, role, emit_ids, seed_state, reuse_ids)
        if group.mid_conv is not None and i + 1 == group.mid_idx:
            hn = h.permute(0, 3, 1, 2)
            hc = _C31RMSCondOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
            h = (hn + group.mid_conv(hc)).permute(0, 2, 3, 1)
    hn = h.permute(0, 3, 1, 2)
    hc = _C31RMSCondOp.apply(h).permute(0, 3, 1, 2) if rms_cond else hn
    return (hn + group.conv(hc)).permute(0, 2, 3, 1)


def _run_g5_chain_c24(
    blocks: list[BifocalBlock], x: Tensor, capture_idxs: set[int], g5_roles: Mapping[int, str],
) -> tuple[Tensor, dict[int, Tensor]]:
    n_blks = len(blocks)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    cap: dict[int, Tensor] = {}
    h = x
    for i, blk in enumerate(blocks):
        role = g5_roles.get(i, "std")
        emit_ids = _explore_needs_emit(g5_roles, i, n_blks) if role == "explore" else False
        h, seed_state, reuse_ids = _run_block_c24(blk, h, role, emit_ids, seed_state, reuse_ids)
        if i in capture_idxs:
            cap[i] = h
    return h, cap


def _run_atd_c22(mod: RegionalFlashATD, x: Tensor) -> Tensor:
    return _C22AgentATDOp.apply(x, mod.exp_dk_hat, mod.exp_dv, mod.exp_gate, mod.exp_s_pool, mod.exp_s_read)


def _flashrelay_trt_fwd(self: FlashRelay, x: Tensor) -> Tensor:
    feat = x - self.mean.to(x.dtype)

    raw_full_nhwc = self.stem_full(feat).permute(0, 2, 3, 1)
    full_nhwc, pack0_nhwc, pack1_nhwc = _PhaseRelayStemPack01Op.apply(feat, raw_full_nhwc)
    first = self.stem_pack(pack0_nhwc.permute(0, 3, 1, 2))
    state = first.permute(0, 2, 3, 1)
    s_state = self.stem_pack(pack1_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    x_g2: Tensor | None = None
    s_g2: Tensor | None = None
    for g_idx, group in enumerate(self.groups):
        assert isinstance(group, FlashRelayGroup)
        if group.iet_roles:
            state = _group_fwd_c24(group, state)
        else:
            state = _group_fwd_c11(group, state)
        if g_idx == 0:
            s_state = _cross_c10(self.cross_g0, s_state, state)
        elif g_idx == 2:
            s_state = _cross_c10(self.cross_g2, s_state, state)
            s_g2 = s_state
            state = _CelV2ProjAddOp.apply(s_state, self.rev_proj_g2.weight, self.rev_proj_g2.bias, state, 1)
            x_g2 = state
        elif g_idx == 4:
            h_s = _C10NormGemmOp.apply(
                s_state, self.side_norm_g4.weight, self.side_norm_g4.bias,
                self.side_ffn_g4.fc1.weight, self.side_ffn_g4.fc1.bias, 256, 1,
            )
            s_state = _C10SpatialFFNFc2AddOp.apply(
                h_s, self.side_ffn_g4.exp_ln_w, self.side_ffn_g4.exp_ln_b,
                self.side_ffn_g4.exp_dw_w, self.side_ffn_g4.exp_dw_b,
                self.side_ffn_g4.exp_fc2_wt, self.side_ffn_g4.fc2.bias, s_state,
            )
            s_state = _cross_c10(self.cross_g4, s_state, state)
            state = _CelV2ProjAddOp.apply(s_state, self.rev_proj_g4.weight, self.rev_proj_g4.bias, state, 1)
            state = _run_atd_c22(self.atd_g4, state)

    is_v2 = int(getattr(self, "arch_version", 1)) >= 2
    sn = state.permute(0, 3, 1, 2)
    sc = _C31RMSCondOp.apply(state).permute(0, 3, 1, 2) if is_v2 else sn
    y_state = (sn + self.mid_conv_g5(sc)).permute(0, 2, 3, 1)
    dy = self.chart_d(y_state)
    z0 = _PhaseRelayChartInSingleOp.apply(dy, full_nhwc, self.chart_e.weight)

    base_g5 = [blk for blk in self.g5_blocks if isinstance(blk, BifocalBlock)]
    alpha_u = float(self.exp_alpha_u)
    h13, cap = _run_g5_chain_c24(base_g5, z0, {3, 7, 11}, self.g5_roles)
    x5_prime = _RelayDualCatDiffGemmSub1Op.apply(
        y_state, z0, cap[3], cap[7], cap[11], self.exp_w_c9_3, h13, alpha_u,
    )

    xn5 = x5_prime.permute(0, 3, 1, 2)
    xc5 = _C31RMSCondOp.apply(x5_prime).permute(0, 3, 1, 2) if is_v2 else xn5
    g_state = (xn5 + self.conv_g5(xc5)).permute(0, 2, 3, 1)
    s_state = _cross_c10(self.cross_g5, s_state, g_state)

    assert x_g2 is not None and s_g2 is not None
    fp32_tail = bool(getattr(self, "exp_fp32_tail", False))
    tail_scale = float(getattr(self, "exp_tail_scale", 1.0))
    g_in = _C31RMSCondOp.apply(g_state) if is_v2 else g_state
    s_in = _C31RMSCondOp.apply(s_state) if is_v2 else s_state
    if fp32_tail:
        body = self.conv_after(g_in.float().permute(0, 3, 1, 2)) + first.float()
        side_up_nhwc = self.side_unpack(s_in.float())
    else:
        body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
        side_up_nhwc = self.side_unpack(s_in)
    body_in = _C31RMSCondOp.apply(body.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) if is_v2 else body
    body_up_nhwc = self.tail_unpack(body_in).permute(0, 2, 3, 1)
    ph = self.phase_head
    sp0_nhwc = ph.side_tap(x_g2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    cat01_nhwc = _RelayRefineTailInOp.apply(body_up_nhwc, side_up_nhwc, full_nhwc)
    raw_t01_nhwc = self.tail_mix(cat01_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    sp1_nhwc = ph.side_tap(s_g2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    t_act_nhwc, p_bar_nhwc, src_b = _RelayRefineTailOutSourceOp.apply(
        raw_t01_nhwc, full_nhwc, sp0_nhwc, sp1_nhwc, g_state, tail_scale,
    )
    ds = _run_two_priv_sub_c11(self.priv_block, self.priv_block_2, src_b)
    dv_pu = F.linear(ds, self.exp_v_perm)
    in_conv_nhwc = _RelayRefinePackPhaseInOp.apply(t_act_nhwc, dv_pu, full_nhwc, p_bar_nhwc, 0.125)

    ab_nhwc = ph.in_conv(in_conv_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    cat80_nhwc = _RelayDualPhaseGateCatOp.apply(ab_nhwc, t_act_nhwc, ph.exp_ln_w, ph.exp_ln_b, ph.exp_dw_w, ph.exp_dw_b)
    res16_nhwc = F.conv2d(cat80_nhwc.permute(0, 3, 1, 2), self.exp_merged16_w, self.exp_merged16_b, padding=1).permute(0, 2, 3, 1)
    return _BandRelayBicubicAddNHWCOp.apply(x.float(), res16_nhwc.half()).to(x.dtype)


def _attach_iet_tables(blk: BifocalBlock) -> None:
    """Attach resolution-independent intra-tile Fourier tables and 2D frequencies [2, 4, 2]."""
    assert isinstance(blk, BifocalBlock) and blk.far_pos is not None
    pq_loc, pk_loc, *_ = _fourier_local_and_axis(blk.far_pos, 1, 1)
    freq = blk.far_pos.frequency.float().contiguous().detach()
    blk.register_buffer("exp_iet_pq_loc", pq_loc.half().contiguous().detach(), persistent=False)
    blk.register_buffer("exp_iet_pk_loc", pk_loc.float().contiguous().detach(), persistent=False)
    blk.register_buffer("exp_iet_freq", freq, persistent=False)


def _condition_tail_range(model: FlashRelay) -> dict[str, Any]:
    """Calibrate the folded FP32 tail bridge and apply exact (A=1, U=T) FP16 prescaling or FP32 fallback."""
    peaks = {"body": 0.0, "up": 0.0, "tm": 0.0, "tact": 0.0}
    handles = []

    def _rec_body(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        peaks["body"] = max(peaks["body"], float(out.detach().float().abs().max().item()))

    def _rec_up(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        peaks["up"] = max(peaks["up"], float(out.detach().float().abs().max().item()))

    def _rec_tm(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        t = out.detach().float()
        peaks["tm"] = max(peaks["tm"], float(t.abs().max().item()))
        peaks["tact"] = max(peaks["tact"], float(F.gelu(t).abs().max().item()))

    handles.append(model.conv_after.register_forward_hook(_rec_body))
    handles.append(model.tail_unpack.register_forward_hook(_rec_up))
    handles.append(model.side_unpack.register_forward_hook(_rec_up))
    handles.append(model.tail_mix.register_forward_hook(_rec_tm))

    try:
        # Three small 64x64 calibration patches covering smooth gradients, flat 0/1 DC, and sharp 4px stripes.
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, 64, dtype=torch.float32),
            torch.linspace(0.0, 1.0, 64, dtype=torch.float32),
            indexing="ij",
        )
        p0 = torch.stack(
            (
                0.5 + 0.35 * torch.sin(6.0 * yy) * torch.cos(5.0 * xx),
                0.45 + 0.35 * torch.cos(8.0 * xx + 3.0 * yy),
                0.5 + 0.30 * (xx - yy),
            ),
            dim=0,
        ).clamp(0.0, 1.0)
        p1 = torch.where(xx < 0.5, torch.zeros_like(xx), torch.ones_like(xx)).unsqueeze(0).repeat(3, 1, 1)
        iy = torch.arange(64).view(64, 1)
        ix = torch.arange(64).view(1, 64)
        p2 = (((ix // 4 + iy // 4) & 1).float()).unsqueeze(0).repeat(3, 1, 1)
        probe = torch.stack((p0, p1, p2), dim=0)
        with torch.inference_mode():
            model.eval()
            model(probe)
    finally:
        for h in handles:
            h.remove()

    # Keep >= 4x headroom under FP16 max (65504) for both unpack and pre-GELU tail_mix activations.
    safe_lim = 12000.0
    if peaks["body"] <= 16000.0 and peaks["up"] <= 16000.0 and peaks["tm"] <= 16000.0:
        model.exp_fp32_tail = False
        model.exp_tail_scale = 1.0
        return {"fp32_tail": False, "tail_precision": "fp16", "tail_scale": 1.0, "peaks": peaks}

    if peaks["body"] <= 32000.0 and peaks["tact"] <= 32000.0:
        peak_ut = max(peaks["up"], peaks["tm"])
        scale_ut: float | None = None
        for cand in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
            if peak_ut / cand <= safe_lim:
                scale_ut = cand
                break
        if scale_ut is not None:
            with torch.no_grad():
                inv_s = 1.0 / scale_ut
                # Exact algebraic prescale with A=1, U=T=scale_ut:
                # tail_unpack & side_unpack /= U; tail_mix[:, :32] *= (U/T)=1 (unchanged!);
                # tail_mix[:, 32:] /= T; tail_mix.bias /= T; TailOutSource restores * T before exact_gelu.
                model.tail_unpack.weight.data.mul_(inv_s)
                if model.tail_unpack.bias is not None:
                    model.tail_unpack.bias.data.mul_(inv_s)
                model.side_unpack.weight.data.mul_(inv_s)
                if model.side_unpack.bias is not None:
                    model.side_unpack.bias.data.mul_(inv_s)
                model.tail_mix.weight.data[:, 32:].mul_(inv_s)
                if model.tail_mix.bias is not None:
                    model.tail_mix.bias.data.mul_(inv_s)
            model.exp_fp32_tail = False
            model.exp_tail_scale = scale_ut
            return {"fp32_tail": False, "tail_precision": "fp16_prescaled", "tail_scale": scale_ut, "peaks": peaks}

    model.exp_fp32_tail = True
    model.exp_tail_scale = 1.0
    return {"fp32_tail": True, "tail_precision": "fp32", "tail_scale": 1.0, "peaks": peaks}


def install_trt_export(model: FlashRelay, allow_half_qk: bool = True) -> dict[str, int]:
    """Fold gains and weight norms, materialize plugin buffers, and bind the TRT graph."""
    model.prepare_for_export()
    total_blks = hq_cnt = w8_cnt = w32_cnt = 0
    for m in model.modules():
        if isinstance(m, BifocalBlock):
            total_blks += 1
            if m.n_far == 0:
                w8_cnt += 1
            else:
                w32_cnt += 1
            pqn, pkn = m.near_pos.factors_rect(8, 8)
            m.register_buffer("exp_pqn", pqn.half().contiguous().detach(), persistent=False)
            m.register_buffer("exp_pkn", pkn.half().contiguous().detach(), persistent=False)
            if m.n_far > 0 and m.far_pos is not None:
                pqf, pkf = m.far_pos.factors_rect(32, 32)
                m.register_buffer("exp_pqf", pqf.half().contiguous().detach(), persistent=False)
                m.register_buffer("exp_pkf", pkf.half().contiguous().detach(), persistent=False)
                if getattr(m, "qk_norm", False):
                    hq = 1 if allow_half_qk else 0
                else:
                    hq = int(bool(
                        _qk_half_fits(
                            m.qkvg.weight[: 24 * m.n_near], m.qkvg.bias[: 24 * m.n_near], m.norm1.weight, m.norm1.bias,
                            m.qkvg.weight[96 : 96 + 24 * m.n_near], m.qkvg.bias[96 : 96 + 24 * m.n_near], m.norm1.weight, m.norm1.bias,
                            pqn, pkn, n_heads=m.n_near,
                        )
                        and _qk_half_fits(
                            m.qkvg.weight[24 * m.n_near : 96], m.qkvg.bias[24 * m.n_near : 96], m.norm1.weight, m.norm1.bias,
                            m.qkvg.weight[96 + 24 * m.n_near : 192], m.qkvg.bias[96 + 24 * m.n_near : 192], m.norm1.weight, m.norm1.bias,
                            pqf, pkf, n_heads=m.n_far,
                        )
                    )) if allow_half_qk else 0
            else:
                m.register_buffer("exp_pqf", torch.zeros((1, 1, 8), dtype=torch.float16, device=pqn.device), persistent=False)
                m.register_buffer("exp_pkf", torch.zeros((1, 1, 8), dtype=torch.float16, device=pqn.device), persistent=False)
                if getattr(m, "qk_norm", False):
                    hq = 1 if allow_half_qk else 0
                else:
                    hq = int(bool(
                        _qk_half_fits(
                            m.qkvg.weight[:96], m.qkvg.bias[:96], m.norm1.weight, m.norm1.bias,
                            m.qkvg.weight[96:192], m.qkvg.bias[96:192], m.norm1.weight, m.norm1.bias, pqn, pkn, n_heads=4,
                        )
                    )) if allow_half_qk else 0
            m.exp_half_qk = hq
            hq_cnt += hq
            m.register_buffer("exp_proj_wt", m.proj.weight.t().half().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_ln_w", m.ffn.norm_g.weight.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_ln_b", m.ffn.norm_g.bias.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_dw_w", m.ffn.dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_dw_b", m.ffn.dw.bias.float().contiguous().detach(), persistent=False)
            m.ffn.register_buffer("exp_fc2_wt", m.ffn.fc2.weight.t().half().contiguous().detach(), persistent=False)
        elif isinstance(m, PhaseCrossing):
            w = m.proj_x.weight.detach().half()
            b_ = m.proj_x.bias.detach().half()
            m.register_buffer("exp_w_ph", torch.stack([w[ph::4] for ph in range(4)], dim=0).contiguous(), persistent=False)
            m.register_buffer("exp_b_ph", torch.stack([b_[ph::4] for ph in range(4)], dim=0).contiguous(), persistent=False)
        elif isinstance(m, SideTappedPhaseHead):
            m.register_buffer("exp_ln_w", m.gate_norm.weight.float().contiguous().detach(), persistent=False)
            m.register_buffer("exp_ln_b", m.gate_norm.bias.float().contiguous().detach(), persistent=False)
            m.register_buffer("exp_dw_w", m.gate_dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
            m.register_buffer("exp_dw_b", m.gate_dw.bias.float().contiguous().detach(), persistent=False)
            w9 = m.out_conv.weight.float().view(3, 3, m.hid, 3, 3)
            b9 = m.out_conv.bias.float().view(3, 3)
            wH, wV, wD = w9[:, 0], w9[:, 1], w9[:, 2]
            bH, bV, bD = b9[:, 0], b9[:, 1], b9[:, 2]
            w12 = 0.5 * torch.stack((wH + wV + wD, -wH + wV - wD, wH - wV - wD, -wH - wV + wD), dim=1).reshape(12, m.hid, 3, 3)
            b12 = 0.5 * torch.stack((bH + bV + bD, -bH + bV - bD, bH - bV - bD, -bH - bV + bD), dim=1).reshape(12)
            m.register_buffer("exp_haar_w", w12.to(m.out_conv.weight.dtype).contiguous().detach(), persistent=False)
            m.register_buffer("exp_haar_b", b12.to(m.out_conv.bias.dtype).contiguous().detach(), persistent=False)

    sf = model.side_ffn_g4
    sf.register_buffer("exp_ln_w", sf.norm_g.weight.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_ln_b", sf.norm_g.bias.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_dw_w", sf.dw.weight.squeeze(1).permute(1, 2, 0).float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_dw_b", sf.dw.bias.float().contiguous().detach(), persistent=False)
    sf.register_buffer("exp_fc2_wt", sf.fc2.weight.t().half().contiguous().detach(), persistent=False)

    w12 = torch.cat((model.tail_last.weight.detach().float(), model.phase_head.exp_haar_w.detach().float()), dim=1).half().contiguous()
    b12 = (model.tail_last.bias.detach().float() + model.phase_head.exp_haar_b.detach().float()).half().contiguous()
    w16 = torch.zeros((16, w12.shape[1], 3, 3), dtype=w12.dtype, device=w12.device)
    b16 = torch.zeros((16,), dtype=b12.dtype, device=b12.device)
    w16[:12] = w12
    b16[:12] = b12
    model.register_buffer("exp_merged16_w", w16, persistent=False)
    model.register_buffer("exp_merged16_b", b16, persistent=False)

    w0 = (0.5 * model.synth_0.weight.detach()).half().contiguous()
    w1 = (0.5 * model.synth_1.weight.detach()).half().contiguous()
    w13 = (0.25 * model.g5_proj13.weight.detach()).half().contiguous()
    model.register_buffer("exp_w_c9_3", torch.stack([w0, w1, w13], dim=0).contiguous(), persistent=False)
    perm_v = torch.tensor([ch * 4 + uv for uv in range(4) for ch in range(32)], dtype=torch.long, device=w0.device)
    model.register_buffer("exp_v_perm", model.priv_proj.weight.detach().half()[perm_v].contiguous(), persistent=False)
    model.exp_alpha_u = float(1.0 + 0.5 * torch.tanh(model.cell2_theta.detach().float()).item())

    iet_cnt = 0
    for grp in model.groups:
        assert isinstance(grp, FlashRelayGroup)
        for idx in grp.iet_roles:
            blk = grp.blocks[idx]
            assert isinstance(blk, BifocalBlock)
            _attach_iet_tables(blk)
            iet_cnt += 1
    for idx in model.g5_roles:
        blk = model.g5_blocks[idx]
        assert isinstance(blk, BifocalBlock)
        _attach_iet_tables(blk)
        iet_cnt += 1

    atd = model.atd_g4
    dk_hat, dv, s_pool, s_read, g_eff = atd.effective_params()
    atd.register_buffer("exp_dk_hat", dk_hat.half().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_dv", dv.float().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_gate", g_eff.float().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_s_pool", s_pool.float().contiguous().detach(), persistent=False)
    atd.register_buffer("exp_s_read", s_read.float().contiguous().detach(), persistent=False)

    model.forward = MethodType(_flashrelay_trt_fwd, model)
    return {
        "blocks": total_blks,
        "w8": w8_cnt,
        "w32": w32_cnt,
        "half_qk": hq_cnt,
        "iet": iet_cnt,
        "atd": 1,
    }


class _MixedIO(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, t: Tensor) -> Tensor:
        return self.inner(t.to(torch.float16)).float()


# ---------------------------------------------------------------------------
# Graph rewriters: Stem80 + TailCast + Stage 1.5 offline packing (K1/K2/K1-V)
# ---------------------------------------------------------------------------

def _rewrite_stem80_tailcast(model: onnx.ModelProto) -> None:
    g = model.graph
    nodes = list(g.node)
    init_map = {t.name: t for t in g.initializer}
    cmap: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            cmap.setdefault(inp, []).append(idx)

    def _downstream_convs(start_names: tuple[str, ...]) -> list[onnx.NodeProto]:
        convs: list[onnx.NodeProto] = []
        queue = list(start_names)
        visited: set[str] = set()
        while queue:
            tname = queue.pop(0)
            if tname in visited:
                continue
            visited.add(tname)
            for cidx in cmap.get(tname, ()):
                cnode = nodes[cidx]
                if cnode.op_type == "Conv":
                    convs.append(cnode)
                elif cnode.op_type in ("Transpose", "Cast", "Identity"):
                    queue.extend(cnode.output)
        return convs

    id_map = {n.output[0]: n.input[0] for n in nodes if n.op_type == "Identity" and len(n.input) >= 1 and len(n.output) >= 1}

    def _resolve_init(name: str) -> str:
        while name in id_map:
            name = id_map[name]
        return name

    stem_rewritten = 0
    for n in nodes:
        if n.op_type == "PhaseRelayStemPack01_TRT" and len(n.output) == 3:
            n.op_type = "C15Stem80_TRT"
            stem_rewritten += 1
            p0_name, p1_name = n.output[1], n.output[2]
            padded_w: set[str] = set()
            for cnode in _downstream_convs((p0_name, p1_name)):
                if len(cnode.input) >= 2:
                    wname = _resolve_init(cnode.input[1])
                    if wname in init_map and wname not in padded_w:
                        w_arr = nh.to_array(init_map[wname])
                        if w_arr.ndim == 4 and w_arr.shape[1] == 76:
                            w80 = np.zeros((w_arr.shape[0], 80, w_arr.shape[2], w_arr.shape[3]), dtype=w_arr.dtype)
                            w80[:, :76, :, :] = w_arr
                            init_map[wname].CopyFrom(nh.from_array(w80, name=wname))
                            padded_w.add(wname)
            for vi in g.value_info:
                if vi.name in (p0_name, p1_name):
                    dims = vi.type.tensor_type.shape.dim
                    if len(dims) == 4 and dims[3].dim_value == 76:
                        dims[3].dim_value = 80

    out_names = {o.name for o in g.output}
    in_names = {i.name for i in g.input}
    drop: set[int] = set()
    tail_rewritten = 0
    for idx, n in enumerate(nodes):
        if n.op_type == "BandRelayBicubicAddNHWC_TRT" and len(n.output) == 1:
            y0 = n.output[0]
            c1 = cmap.get(y0, [])
            tail_fused = False
            if y0 in out_names:
                n.op_type = "C16BicubicCastOutput_TRT"
                tail_fused = True
            elif len(c1) == 1 and nodes[c1[0]].op_type == "Cast":
                y1 = nodes[c1[0]].output[0]
                c2 = cmap.get(y1, [])
                if len(c2) == 1 and nodes[c2[0]].op_type == "Cast" and nodes[c2[0]].output[0] in out_names:
                    n.op_type = "C16BicubicCastOutput_TRT"
                    n.output[0] = nodes[c2[0]].output[0]
                    drop.add(c1[0])
                    drop.add(c2[0])
                    tail_fused = True
                elif y1 in out_names:
                    n.op_type = "C16BicubicCastOutput_TRT"
                    n.output[0] = y1
                    drop.add(c1[0])
                    tail_fused = True
            if tail_fused:
                tail_rewritten += 1
                prod = {nd.output[0]: nd for nd in nodes if len(nd.output) == 1}
                cur = n.input[0]
                while cur not in in_names:
                    pnd = prod.get(cur)
                    if pnd is not None and pnd.op_type in ("Cast", "Identity"):
                        cur = pnd.input[0]
                    else:
                        break
                if cur in in_names:
                    n.input[0] = cur
    if drop:
        kept = [nd for i, nd in enumerate(nodes) if i not in drop]
        del g.node[:]
        g.node.extend(kept)

    # Enforce strict postconditions so export never silently emits temporary or miswired plugins.
    remaining_tmp = [nd.op_type for nd in g.node if nd.op_type in ("PhaseRelayStemPack01_TRT", "BandRelayBicubicAddNHWC_TRT")]
    if remaining_tmp or stem_rewritten != 1 or tail_rewritten != 1:
        raise RuntimeError(
            f"ONNX stem/tail rewrite postcondition failed "
            f"(stem={stem_rewritten}, tail={tail_rewritten}, remaining={remaining_tmp})."
        )
    tail_nodes = [nd for nd in g.node if nd.op_type == "C16BicubicCastOutput_TRT"]
    if len(tail_nodes) != 1 or tail_nodes[0].input[0] not in in_names or tail_nodes[0].output[0] not in out_names:
        raise RuntimeError("ONNX tail rewrite failed to wire C16BicubicCastOutput_TRT directly to FP32 graph I/O.")


_S15_SITES = {
    "C10NormGemm_TRT":         ((3, 0),),
    "C10ProjFuse_TRT":         ((1, 0), (6, 0)),
    "C10SpatialFFNFc2Add_TRT": ((5, 1),),
    "C10SpatialFFNFc2Sub_TRT": ((5, 1),),
}


def _s15_perm32_idx(n: int) -> np.ndarray:
    assert n % 32 == 0
    return np.arange(n).reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(-1)


def _s15_pack32(w: np.ndarray, axis: int) -> np.ndarray:
    assert w.dtype == np.float16 and w.shape[axis] % 32 == 0, f"Bad weight: {w.shape} {w.dtype}"
    return np.take(w, _s15_perm32_idx(w.shape[axis]), axis=axis).copy(order="C")


def _s15_get_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return default


def _s15_qkn_perm448() -> np.ndarray:
    """Offline 448-col permutation for fused v2 Q/K norm: 8x[24 Q/K + 8 Gate] + 128 V + 64 Gate."""
    idx: list[int] = []
    for h in range(8):
        idx.extend(range(h * 24, (h + 1) * 24))
        idx.extend(range(320 + h * 8, 320 + (h + 1) * 8))
    idx.extend(range(192, 320))
    idx.extend(range(384, 448))
    return np.asarray(idx, dtype=np.int64)


def _pack_s15_graph(model: onnx.ModelProto, use_k2: bool = True, use_k1v: bool = True) -> dict[str, int]:
    g = model.graph
    tensors = {p.name: p for p in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    tensors[n.output[0]] = a.t

    id_map = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}

    def resolve(nm: str) -> str:
        while nm in id_map:
            nm = id_map[nm]
        return nm

    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        if n.op_type == "Identity":
            continue
        for x in n.input:
            consumers.setdefault(resolve(x), []).append(n)
    uses = Counter(resolve(x) for n in g.node if n.op_type != "Identity" for x in n.input)

    elig_ng_ids: set[int] = set()
    elig_cons_ids: set[int] = set()
    elig_qkn: dict[int, bool] = {}
    for n in g.node:
        if n.op_type != "C10NormGemm_TRT":
            continue
        if _s15_get_int_attr(n, "n_out", 448) != 448 or _s15_get_int_attr(n, "do_gelu", 0) != 0:
            continue
        cs = consumers.get(n.output[0], [])
        if len(cs) != 1:
            continue
        cnode = cs[0]
        if cnode.op_type == "C11Bifocal_TRT":
            if _s15_get_int_attr(cnode, "far_ws", 32) == 32:
                elig_ng_ids.add(id(n))
                elig_cons_ids.add(id(cnode))
                elig_qkn[id(n)] = bool(_s15_get_int_attr(n, "qk_norm", 0))
        elif cnode.op_type == "C24IETv2Bifocal_TRT":
            elig_ng_ids.add(id(n))
            elig_cons_ids.add(id(cnode))
            elig_qkn[id(n)] = bool(_s15_get_int_attr(n, "qk_norm", 0))

    p128 = _s15_perm32_idx(128)
    p_qkn = _s15_qkn_perm448()
    v_bias_targets: dict[tuple[str, bool], list[onnx.NodeProto]] = {}
    for n in g.node:
        if id(n) in elig_ng_ids:
            qkn = elig_qkn.get(id(n), False)
            if use_k1v or qkn:
                v_bias_targets.setdefault((resolve(n.input[4]), qkn), []).append(n)

    permuted_biases = cloned_biases = 0
    orig_biases: dict[str, np.ndarray] = {}
    for (rb, qkn), ng_nodes in v_bias_targets.items():
        all_cons = consumers.get(rb, [])
        if rb not in orig_biases:
            orig_biases[rb] = nh.to_array(tensors[rb]).copy()
        b_arr = orig_biases[rb]
        assert b_arr.shape == (448,) and b_arr.dtype == np.float16
        if qkn:
            b_perm = b_arr[p_qkn].copy()
            if use_k1v:
                b_perm[256:384] = b_perm[256:384][p128]
        else:
            b_perm = b_arr.copy()
            if use_k1v:
                b_perm[192:320] = b_arr[192:320][p128]
        if len(all_cons) == len(ng_nodes):
            tensors[rb].CopyFrom(nh.from_array(b_perm, name=tensors[rb].name))
            permuted_biases += 1
        else:
            clone_name = f"{rb}__s15_k1v_q{int(qkn)}_bias"
            g.initializer.append(nh.from_array(b_perm, name=clone_name))
            for ng in ng_nodes:
                ng.input[4] = clone_name
            cloned_biases += 1

    packed_w = k2_rewrites = k1v_rewrites = 0
    packed_cache: dict[tuple[str, int, bool, bool], str] = {}
    orig_arrays: dict[str, np.ndarray] = {}
    for n in g.node:
        if n.op_type in _S15_SITES:
            is_elig = id(n) in elig_ng_ids
            k1v_flag = bool(is_elig and use_k1v)
            qkn_flag = bool(is_elig and elig_qkn.get(id(n), False))
            for slot, axis in _S15_SITES[n.op_type]:
                name = resolve(n.input[slot])
                if name not in tensors:
                    raise RuntimeError(f"Expected constant weight tensor {name!r} for {n.op_type}.")
                cache_key = (name, axis, k1v_flag, qkn_flag)
                if cache_key in packed_cache:
                    n.input[slot] = packed_cache[cache_key]
                    continue
                if name not in orig_arrays:
                    orig_arrays[name] = nh.to_array(tensors[name]).copy()
                w = orig_arrays[name]
                if w.ndim != 2 or w.shape[1 - axis] != 128 or w.dtype != np.float16 or w.shape[axis] % 32 != 0:
                    raise RuntimeError(f"Unexpected weight shape/dtype for {name!r}: {w.shape} {w.dtype}")
                if qkn_flag:
                    if axis != 0 or w.shape[0] != 448:
                        raise RuntimeError(f"Unexpected QK-norm weight shape for {name!r}: {w.shape}")
                    w_qkn = w[p_qkn]
                    w_out = _s15_pack32(w_qkn, axis)
                    if k1v_flag:
                        w_out[256:384] = w_qkn[256:384]
                    w_out = w_out.copy(order="C")
                elif k1v_flag:
                    if axis != 0 or w.shape[0] != 448:
                        raise RuntimeError(f"Unexpected K1-V weight shape for {name!r}: {w.shape}")
                    w_out = _s15_pack32(w, axis)
                    w_out[192:320] = w[192:320]
                    w_out = w_out.copy(order="C")
                else:
                    w_out = _s15_pack32(w, axis)

                if uses[name] == 1:
                    p = tensors[name]
                    p.CopyFrom(nh.from_array(w_out, name=p.name))
                    packed_cache[cache_key] = n.input[slot]
                else:
                    clone_name = f"{name}__s15_a{axis}_k{int(k1v_flag)}_q{int(qkn_flag)}"
                    g.initializer.append(nh.from_array(w_out, name=clone_name))
                    n.input[slot] = clone_name
                    packed_cache[cache_key] = clone_name
                packed_w += 1
            if is_elig and use_k2:
                n.op_type = "C31NormGemmK2_TRT"
                k2_rewrites += 1
            else:
                n.op_type = n.op_type[:-4] + "P32_TRT"
            if is_elig and use_k1v:
                k1v_rewrites += 1
        elif id(n) in elig_cons_ids:
            if n.op_type == "C11Bifocal_TRT":
                n.op_type = "C31BifocalK2V_TRT" if (use_k2 and use_k1v) else ("C31BifocalK2_TRT" if use_k2 else n.op_type)
            elif n.op_type == "C24IETv2Bifocal_TRT":
                n.op_type = "C31IETv2K2V_TRT" if (use_k2 and use_k1v) else ("C31IETv2K2_TRT" if use_k2 else n.op_type)

    return {
        "packed_weights": packed_w,
        "eligible_pairs": len(elig_ng_ids),
        "k2_pairs": k2_rewrites,
        "k1v_pairs": k1v_rewrites,
        "permuted_biases": permuted_biases,
        "cloned_biases": cloned_biases,
    }


_HWC8_PLUGIN_OPS = frozenset(
    {
        "C15Stem80_TRT",
        "C31NormGemmK2_TRT",
        "C10NormGemmP32_TRT",
        "C11Bifocal_TRT",
        "C31BifocalK2_TRT",
        "C31BifocalV_TRT",
        "C31BifocalK2V_TRT",
        "C24IETv2Bifocal_TRT",
        "C31IETv2K2_TRT",
        "C31IETv2V_TRT",
        "C31IETv2K2V_TRT",
        "C31SuperFFNAdd_TRT",
        "C31SuperFFNSub_TRT",
        "C10SpatialFFNFc2AddP32_TRT",
        "C10SpatialFFNFc2SubP32_TRT",
        "C10CrossNorm_TRT",
        "C31RMSCond_TRT",
        "CelV2ProjAdd_TRT",
        "C22AgentATD_TRT",
        "PhaseRelayChartIn_TRT",
        "RelayDualCatDiffGemm_TRT",
        "RelayRefineTailIn_TRT",
        "RelayRefineTailOutSource_TRT",
        "RelayRefinePackPhaseIn_TRT",
        "RelayDualPhaseGateCat_TRT",
        "C16BicubicCastOutput_TRT",
    }
)


def _set_int_attr(node: onnx.NodeProto, name: str, value: int) -> None:
    for a in node.attribute:
        if a.name == name:
            a.i = int(value)
            return
    node.attribute.append(oh.make_attribute(name, int(value)))


def _fuse_superffn_graph(model: onnx.ModelProto) -> dict[str, int]:
    """Fuse C10ProjFuseP32_TRT + C10SpatialFFNFc2{Add,Sub}P32_TRT into C31SuperFFN{Add,Sub}_TRT."""
    g = model.graph
    nodes = list(g.node)
    consumers: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            consumers.setdefault(inp, []).append(idx)

    skip: set[int] = set()
    fused_add = fused_sub = 0
    for idx, n in enumerate(nodes):
        if idx in skip:
            continue
        if n.op_type == "C10ProjFuseP32_TRT" and len(n.output) == 2:
            if _s15_get_int_attr(n, "n_out", 256) == 256 and _s15_get_int_attr(n, "do_gelu", 1) == 1:
                h_out, z_out = n.output[0], n.output[1]
                c_h = consumers.get(h_out, [])
                c_z = consumers.get(z_out, [])
                if len(c_h) == 1 and len(c_z) == 1 and c_h[0] == c_z[0]:
                    ff_idx = c_h[0]
                    fn = nodes[ff_idx]
                    if (
                        fn.op_type in ("C10SpatialFFNFc2AddP32_TRT", "C10SpatialFFNFc2SubP32_TRT")
                        and fn.input[0] == h_out
                        and fn.input[7] == z_out
                    ):
                        is_sub = fn.op_type == "C10SpatialFFNFc2SubP32_TRT"
                        inps = list(n.input[:8]) + list(fn.input[1:7]) + ([fn.input[8]] if is_sub else [])
                        op = "C31SuperFFNSub_TRT" if is_sub else "C31SuperFFNAdd_TRT"
                        nodes[ff_idx] = oh.make_node(op, inps, list(fn.output), name=f"{n.name}__superffn")
                        skip.add(idx)
                        if is_sub:
                            fused_sub += 1
                        else:
                            fused_add += 1

    new_nodes = [n for idx, n in enumerate(nodes) if idx not in skip]
    del g.node[:]
    g.node.extend(new_nodes)
    return {"superffn_add": fused_add, "superffn_sub": fused_sub}


def _rewrite_hwc8_graph(model: onnx.ModelProto) -> dict[str, int]:
    """Eliminate 4D layout Transposes by running plugins in logical [N,C,H,W] TensorFormat::kHWC8."""
    g = model.graph
    init_map = {t.name: t for t in g.initializer}
    const_map: dict[str, onnx.TensorProto] = {}
    for n in g.node:
        if n.op_type == "Constant" and len(n.output) == 1:
            for a in n.attribute:
                if a.name == "value":
                    const_map[n.output[0]] = a.t

    def get_np(name: str) -> np.ndarray:
        if name in init_map:
            return nh.to_array(init_map[name])
        if name in const_map:
            return nh.to_array(const_map[name])
        raise KeyError(f"Weight tensor not found during HWC8 rewrite: {name}")

    remap: dict[str, str] = {}

    def resolve(x: str) -> str:
        while x in remap:
            x = remap[x]
        return x

    nodes_after_tr: list[onnx.NodeProto] = []
    tr_removed = 0
    for n in g.node:
        if n.op_type == "Transpose":
            perm = None
            for a in n.attribute:
                if a.name == "perm":
                    perm = list(a.ints)
            if perm in ([0, 2, 3, 1], [0, 3, 1, 2]):
                remap[n.output[0]] = resolve(n.input[0])
                tr_removed += 1
                continue
        for i, inp in enumerate(n.input):
            n.input[i] = resolve(inp)
        nodes_after_tr.append(n)

    for out in g.output:
        if out.name in remap:
            out.name = resolve(out.name)

    cons_map: dict[str, list[onnx.NodeProto]] = {}
    for n in nodes_after_tr:
        for inp in n.input:
            cons_map.setdefault(inp, []).append(n)

    skip_ids: set[int] = set()
    final_nodes: list[onnx.NodeProto] = []
    mm_to_conv = 0
    for n in nodes_after_tr:
        if id(n) in skip_ids:
            continue
        if n.op_type == "MatMul":
            x_name, w_name = n.input[0], n.input[1]
            w_arr = get_np(w_name)
            if w_arr.ndim != 2:
                raise RuntimeError(f"Expected 2D MatMul weight for {n.name}, got {w_arr.shape}")
            w_conv = np.ascontiguousarray(w_arr.T[:, :, None, None])
            w_conv_name = f"{n.name}_conv1x1_w"
            g.initializer.append(nh.from_array(w_conv, name=w_conv_name))
            out_name = n.output[0]
            conv_inputs = [x_name, w_conv_name]

            cs = cons_map.get(out_name, [])
            if len(cs) == 1 and cs[0].op_type == "Add":
                add_n = cs[0]
                other = add_n.input[0] if add_n.input[1] == out_name else add_n.input[1]
                if other in init_map or other in const_map:
                    b_arr = get_np(other)
                    if b_arr.ndim == 1 and b_arr.shape[0] == w_conv.shape[0]:
                        b_conv_name = f"{n.name}_conv1x1_b"
                        g.initializer.append(nh.from_array(np.ascontiguousarray(b_arr), name=b_conv_name))
                        conv_inputs.append(b_conv_name)
                        out_name = add_n.output[0]
                        skip_ids.add(id(add_n))

            final_nodes.append(
                oh.make_node(
                    "Conv",
                    inputs=conv_inputs,
                    outputs=[out_name],
                    name=f"{n.name}_as_conv1x1",
                    kernel_shape=[1, 1],
                    pads=[0, 0, 0, 0],
                    strides=[1, 1],
                    dilations=[1, 1],
                    group=1,
                )
            )
            mm_to_conv += 1
            continue

        if n.op_type in _HWC8_PLUGIN_OPS:
            _set_int_attr(n, "hwc8", 1)
        final_nodes.append(n)

    used = {o.name for o in g.output}
    for n in final_nodes:
        used.update(n.input)
    pruned_nodes = [n for n in final_nodes if not (n.op_type == "Constant" and n.output[0] not in used)]
    kept_inits = [t for t in g.initializer if t.name in used]

    del g.node[:]
    g.node.extend(pruned_nodes)
    del g.value_info[:]
    del g.initializer[:]
    g.initializer.extend(kept_inits)
    return {"transposes_removed": tr_removed, "matmuls_to_conv1x1": mm_to_conv}


def _fuse_superblock_graph(model: onnx.ModelProto) -> dict[str, int]:
    """Fuse C31NormGemmK2_TRT + C31BifocalK2V_TRT + C31SuperFFN{Add,Sub}_TRT into C31SuperBlock{Add,Sub}_TRT."""
    g = model.graph
    nodes = list(g.node)
    consumers: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            consumers.setdefault(inp, []).append(idx)

    skip: set[int] = set()
    sb_add = sb_sub = sb_iet = 0
    for idx, n in enumerate(nodes):
        if idx in skip or n.op_type != "C31NormGemmK2_TRT":
            continue
        qkvg = n.output[0]
        c_q = consumers.get(qkvg, [])
        if len(c_q) != 1:
            continue
        bi_idx = c_q[0]
        bi = nodes[bi_idx]
        if bi.op_type == "C31IETv2K2V_TRT" and bi.input[0] == qkvg:
            near_shift = _s15_get_int_attr(bi, "near_shift", 0)
            mode = _s15_get_int_attr(bi, "mode", 0)
            emit_ids = _s15_get_int_attr(bi, "emit_ids", 1)
            hwc8 = _s15_get_int_attr(bi, "hwc8", 0)
            half_qk = _s15_get_int_attr(bi, "half_qk", 1)
            qk_norm = _s15_get_int_attr(n, "qk_norm", 0)
            inps = list(n.input[:5]) + list(bi.input[1:])
            iet_attrs: dict[str, int] = dict(
                near_shift=near_shift,
                mode=mode,
                emit_ids=emit_ids,
                pack_qk=1,
                v_perm=1,
                hwc8=hwc8,
                half_qk=half_qk,
            )
            if qk_norm:
                iet_attrs["qk_norm"] = 1
            nodes[bi_idx] = oh.make_node(
                "C31SuperIETBlock_TRT",
                inps,
                list(bi.output),
                name=f"{n.name}__superiet",
                **iet_attrs,
            )
            skip.add(idx)
            sb_iet += 1
            continue
        if bi.op_type != "C31BifocalK2V_TRT" or bi.input[0] != qkvg:
            continue
        o_out = bi.output[0]
        c_o = consumers.get(o_out, [])
        if len(c_o) != 1:
            continue
        ff_idx = c_o[0]
        ff = nodes[ff_idx]
        if (
            ff.op_type not in ("C31SuperFFNAdd_TRT", "C31SuperFFNSub_TRT")
            or ff.input[0] != o_out
            or ff.input[3] != n.input[0]
        ):
            continue

        is_sub = ff.op_type == "C31SuperFFNSub_TRT"
        n_near = _s15_get_int_attr(bi, "n_near", 4 if len(bi.input) == 3 else 2)
        near_shift = _s15_get_int_attr(bi, "near_shift", 0)
        far_shift = _s15_get_int_attr(bi, "far_shift", 0)
        half_qk = _s15_get_int_attr(bi, "half_qk", 1)
        hwc8 = _s15_get_int_attr(bi, "hwc8", 0)
        qk_norm = _s15_get_int_attr(n, "qk_norm", 0)

        inps = list(n.input[:5]) + list(bi.input[1:])
        inps += [ff.input[1], ff.input[2]] + list(ff.input[4:14])
        if is_sub:
            inps.append(ff.input[14])

        op = "C31SuperBlockSub_TRT" if is_sub else "C31SuperBlockAdd_TRT"
        sb_attrs: dict[str, int] = dict(
            n_near=n_near,
            near_shift=near_shift,
            far_shift=far_shift,
            half_qk=half_qk,
            pack_qk=1,
            v_perm=1,
            hwc8=hwc8,
            rev=0,
        )
        if qk_norm:
            sb_attrs["qk_norm"] = 1
        nodes[ff_idx] = oh.make_node(
            op,
            inps,
            list(ff.output),
            name=f"{n.name}__superblock",
            **sb_attrs,
        )
        skip.add(idx)
        skip.add(bi_idx)
        if is_sub:
            sb_sub += 1
        else:
            sb_add += 1

    new_nodes = [n for idx, n in enumerate(nodes) if idx not in skip]

    # Tag alternating ping-pong band traversal (`rev=0/1`) along sequential SuperBlock chains
    out_rev: dict[str, int] = {}
    rev_count = 0
    for n in new_nodes:
        if n.op_type in ("C31SuperBlockAdd_TRT", "C31SuperBlockSub_TRT"):
            prev_rev = out_rev.get(n.input[0])
            rv = (1 - prev_rev) if prev_rev is not None else 0
            _set_int_attr(n, "rev", rv)
            out_rev[n.output[0]] = rv
            if rv:
                rev_count += 1

    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    return {"superblock_add": sb_add, "superblock_sub": sb_sub, "superblock_iet": sb_iet, "pingpong_rev": rev_count}


_RMS_FUSE_PRODUCERS = frozenset(
    {
        "C31SuperBlockAdd_TRT",
        "C31SuperFFNAdd_TRT",
        "RelayDualCatDiffGemm_TRT",
        "C22AgentATD_TRT",
    }
)


def _fuse_rms_cond_graph(model: onnx.ModelProto) -> dict[str, int]:
    """Fuse eligible producer -> C31RMSCond_TRT edges into dual-output `out_rms=1` producers."""
    g = model.graph
    nodes = list(g.node)
    prod_of: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        if len(n.output) == 1:
            prod_of[n.output[0]] = idx

    drop: set[int] = set()
    fused_counts: dict[str, int] = {}
    for idx, n in enumerate(nodes):
        if n.op_type != "C31RMSCond_TRT" or len(n.input) != 1 or len(n.output) != 1:
            continue
        pidx = prod_of.get(n.input[0])
        if pidx is None:
            continue
        pnode = nodes[pidx]
        if pnode.op_type not in _RMS_FUSE_PRODUCERS or len(pnode.output) != 1:
            continue
        if _s15_get_int_attr(pnode, "hwc8", 0) != _s15_get_int_attr(n, "hwc8", 0):
            continue
        _set_int_attr(pnode, "out_rms", 1)
        pnode.output.append(n.output[0])
        drop.add(idx)
        fused_counts[pnode.op_type] = fused_counts.get(pnode.op_type, 0) + 1

    if drop:
        kept = [n for idx, n in enumerate(nodes) if idx not in drop]
        del g.node[:]
        g.node.extend(kept)
        del g.value_info[:]
    return {"rms_fused": len(drop), "rms_fused_by_op": fused_counts}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_onnx(
    checkpoint: Path,
    *,
    scale: int,
    size: tuple[int, int] | None,
    state_key: str | None,
    slow_gains_folded: bool,
    wn_folded: bool,
    arch_version: int = 1,
) -> tuple[bytes, dict[str, Any]]:
    """Export `checkpoint` to TensorRT-only ONNX bytes and manifest.

    `size`: `(height, width)` for a fixed-shape ONNX, or `None` for a dynamic-shape ONNX.
    """
    if scale != 2:
        raise UserError("FlashRelay currently supports scale 2 only.")
    if size is not None:
        check_indexing("--size", size)

    state, _ = read_state(checkpoint, state_key)
    with torch.device("cpu"):
        model: FlashRelay = arch.flashrelay(scale=scale, arch_version=arch_version)
    model.eval().requires_grad_(False)
    if slow_gains_folded:
        model.fold_for_export()
    if wn_folded:
        model.fold_weight_norms()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        lines = [ln for ln in str(error).strip().splitlines() if ln.strip()]
        detail = "\n  ".join(lines[:8]) if lines else "state dict mismatch"
        raise UserError(f"Checkpoint weights do not match FlashRelay:\n  {detail}") from error

    # Fold once on CPU FP32, then calibrate the tail bridge range (A=1, U=T algebraic prescaling
    # or FP32 fallback) BEFORE installing the TRT graph and casting weights to FP16.
    model.prepare_for_export()
    tail_meta = _condition_tail_range(model)
    graph_stats = install_trt_export(model, allow_half_qk=True)
    graph_stats["tail_precision"] = tail_meta["tail_precision"]
    graph_stats["tail_scale"] = tail_meta["tail_scale"]
    fp32_tail_prefixes = ("conv_after.", "tail_unpack.", "side_unpack.", "tail_mix.") if tail_meta["fp32_tail"] else ()
    with torch.no_grad():
        for pname, param in model.named_parameters():
            if param.is_floating_point():
                if pname.startswith(fp32_tail_prefixes):
                    param.data = param.data.to(dtype=torch.float32)
                else:
                    param.data = param.data.to(dtype=torch.float16)
                if not torch.isfinite(param.data).all().item():
                    raise UserError(f"Model parameter {pname!r} overflowed to non-finite values after export conversion.")
        model.mean = model.mean.to(dtype=torch.float16)
        for bname, buf in model.named_buffers():
            if buf.is_floating_point() and not torch.isfinite(buf).all().item():
                raise UserError(f"Derived export buffer {bname!r} contains non-finite values.")
    model.eval()

    trace_h, trace_w = size if size is not None else DYNAMIC_TRACE_SIZE
    dummy = torch.zeros((1, 3, trace_h, trace_w), dtype=torch.float32)
    dynamic_axes = (
        {
            INPUT_NAME: {2: "height", 3: "width"},
            OUTPUT_NAME: {2: "out_height", 3: "out_width"},
        }
        if size is None
        else None
    )

    with tempfile.TemporaryDirectory(prefix="flashrelay-onnx-") as tmp:
        raw_path = Path(tmp, "raw.onnx")
        with torch.inference_mode():
            torch.onnx.export(
                _MixedIO(model).eval(),
                dummy,
                str(raw_path),
                input_names=[INPUT_NAME],
                output_names=[OUTPUT_NAME],
                dynamic_axes=dynamic_axes,
                opset_version=20,
                do_constant_folding=True,
                dynamo=False,
            )
        proto = onnx.load(str(raw_path))

    _rewrite_stem80_tailcast(proto)
    pack_stats = _pack_s15_graph(proto, use_k2=True, use_k1v=True)
    superffn_stats = _fuse_superffn_graph(proto)
    superblock_stats = _fuse_superblock_graph(proto)
    rms_stats = _fuse_rms_cond_graph(proto)
    pack_stats.update(superffn_stats)
    pack_stats["activation_layout"] = "nhwc_linear"
    pack_stats.update(superblock_stats)
    pack_stats.update(rms_stats)

    spec: dict[str, Any] = {
        "model": "flashrelay",
        "arch_version": int(arch_version),
        "scale": scale,
        "dynamic": size is None,
        "alignment": ALIGNMENT,
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
    }
    if size is not None:
        spec["height"], spec["width"] = size

    manifest: dict[str, Any] = {
        "format": "flashrelay-trt-v1",
        "specialization": spec,
        "checkpoint_sha256": _file_sha256(checkpoint),
        "graph": graph_stats,
        "packing": pack_stats,
    }
    entry = proto.metadata_props.add()
    entry.key = MANIFEST_KEY
    entry.value = json.dumps(manifest, separators=(",", ":"))
    return proto.SerializeToString(), manifest


def read_manifest(onnx_bytes: bytes) -> dict[str, Any]:
    """Read and validate the FlashRelay export manifest and graph I/O contract."""
    try:
        proto = onnx.load_from_string(onnx_bytes)
    except Exception as error:
        raise UserError(f"ONNX file could not be read: {error}") from error
    for prop in proto.metadata_props:
        if prop.key == MANIFEST_KEY:
            try:
                manifest = json.loads(prop.value)
            except json.JSONDecodeError as error:
                raise UserError(f"ONNX manifest is corrupted: {error}") from error
            if not isinstance(manifest, dict) or manifest.get("format") != "flashrelay-trt-v1":
                raise UserError("Unsupported or corrupted FlashRelay ONNX manifest format.")
            spec = manifest.get("specialization")
            if not isinstance(spec, dict) or spec.get("model") != "flashrelay" or spec.get("scale") != 2:
                raise UserError("ONNX manifest does not match FlashRelay x2.")
            if not isinstance(spec.get("dynamic"), bool):
                raise UserError("ONNX manifest is missing a valid dynamic specialization flag.")
            if not spec["dynamic"]:
                h, w = spec.get("height"), spec.get("width")
                if not (isinstance(h, int) and isinstance(w, int) and h >= 32 and w >= 32 and h % ALIGNMENT == 0 and w % ALIGNMENT == 0):
                    raise UserError(f"ONNX manifest has an invalid fixed size: {w}x{h}.")
            g = proto.graph
            if len(g.input) != 1 or len(g.output) != 1:
                raise UserError(f"Expected 1 ONNX input and 1 output, got {len(g.input)} and {len(g.output)}.")
            if (
                g.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
                or g.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
            ):
                raise UserError("FlashRelay ONNX graph must have FP32 input and FP32 output.")
            return manifest
    raise UserError("This .onnx file was not written by flashrelay-convert.")
