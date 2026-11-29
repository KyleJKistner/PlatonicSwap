#!/usr/bin/env python3
"""retention_objectives.py — Retention losses and exact PSD logit-space curvature-vector products.

Implements the retention objectives and exact Gauss-Newton curvature operators designed in
response to the Astra 6.2 Ultra solver audit:

  1. `forward_kl`: Legacy recipient-anchored forward KL D_KL(p_R || p_theta) with Fisher C = F(p_theta).
  2. `nll_guard`: Primary Astra arm — one-sided per-group observed-text NLL regression guard:
         h_j(theta) = (1/n_j) sum_{i in j} [CE(e_{y_i}, p_{theta,i}) - CE(e_{y_i}, p_{R,i})] - b_j
         R(theta)   = (1/2) sum_j w_j [h_j(theta)]_+^2
     with exact PSD active-side curvature:
         C_j[dz]_i  = w_j * (<u_j, dz_j> u_i + h_j * F(p_{theta,i}) dz_i / n_j),   u_i = (p_{theta,i} - e_{y_i}) / n_j
     and exact 0 on the inactive side / boundary (h_j <= 0).
  3. `donor_kl_guard`: Identical one-sided regression guard replacing observed one-hot e_{y_i} with donor p_{D,i}.
     Has exact zero gradient at stock (no generic KD pull at stock), while guarding against regressions away from p_D.
  4. `fisher_segment`: Finite-segment donor Fisher geodesic in gauge-invariant stock Fisher metric F_R:
         v_i = z_{theta,i} - z_{R,i},   d_i = z_{D,i} - z_{R,i}
         a_i = clip_{[0,1]}( (d_i^T F_{R,i} v_i) / (d_i^T F_{R,i} d_i) )
         R_seg = (1/2) sum_i (v_i - a_i d_i)^T F_{R,i} (v_i - a_i d_i) / |M|
     with exact PSD interior curvature F_R - (F_R d)(F_R d)^T / (d^T F_R d) and exterior curvature F_R.
  5. `generic_kd`: Control Arm E — generic donor distillation D_KL(p_D || p_theta) optionally paired with
     the one-sided observed-text NLL guard.

All functions operate in FP32 on shifted next-token logits `z: (B, T-1, V)` with valid token mask
`vm: (B, T-1)` (`am[:, :-1] & am[:, 1:]`), returning scalar loss and exact logit-space `C[dz]` of
the same shape `(B, T-1, V)` for exact J^T C J Gauss-Newton-vector products.

Phase D Stage 2 repairs (additive; legacy behaviour is the default of `retention_loss_and_cvp`):

  * Memory (`chunk_elems=`): the dense path materializes ~10-15 full-vocab FP32 `(B, T-1, V)` tensors at once
    (each ~773 MB for (8, 159, 151936)), plus their autograd graph; `fisher_segment` on a 24 GB L4 OOM'd.
    The chunked path computes identical per-token terms over sequence chunks of at most `chunk_elems`
    vocab-sized elements, reduces them with the exact same formulas on small `(B, T-1)` buffers, and
    back-propagates through a custom autograd Function that recomputes each chunk's vocab math in its
    backward. Peak extra memory is one `(B, T-1, V)` gradient/CVP buffer plus a few chunk-sized temporaries.
  * `guard_granularity="token"` for the one-sided guards (`nll_guard`, `donor_kl_guard`, and the guard inside
    `generic_kd`). WHY THE LEGACY GROUP GUARD READ `ret=0.0000` / NEVER BOUND (Stage 2, ARM-A):
      (a) h_j is a *group-mean* NLL delta over ~1.2k tokens. Per-token regressions and improvements cancel,
          so the mean barely moves (or goes negative = inactive) while the per-token distribution drifts:
          CodeKL rose 13x with |h_j| at the 1e-2 level.
      (b) The penalty is *squared* in that small scalar and averaged over 6 group batches (w_j = 1/6):
          R = 0.5 * mean_j [h_j]_+^2 ~ 1e-5..1e-4, which prints as 0.0000 and, even times lam=25, is ~1e-3
          against a task loss ~0.5. At the LEGACY operating point (KL~0.003) it is ~60x weaker than forward KL.
      (c) At stock h_j = 0 sits on the hinge boundary, where gradient AND curvature are exactly 0, so the GN
          model of the big first (`out`) step contains no retention term at all.
    The token-granular guard  R = (w_j / 2|M|) sum_i [CE_i(theta) - CE_i(R) - b]_+^2  cannot cancel across
    tokens; its active-token curvature (w_j/|M|)(u_i u_i^T + h_i F(p_i)), u_i = p_i - e_{y_i}, is the empirical
    Fisher on regressing tokens (~ half of all tokens), i.e. ~0.5x the forward-KL Fisher per unit lam.
    It keeps the defining properties: exact 0 loss/grad when every token improves, PSD curvature.

GGN hot path (curvature only; the loss path above is unchanged):

  * `retention_cvp_only` returns exactly `retention_loss_and_cvp(...)[1]` (same formulas op for op, same guard active
    sets and fisher_segment interior masks) without the loss, the diagnostics or the per-token terms the curvature
    never reads: forward_kl no longer copies the stock reference lp_ref to the device chunk by chunk, and a group guard
    costs one host sync instead of four.
  * `retention_head_cvp` streams the same curvature through a frozen linear head, g_h = scale * W^T C[dh W^T], one
    position chunk at a time, so the single-pass GGN in `quiet_lane_gn` never materialises a (B, T-1, V) tangent or
    curvature tensor (only the exact logits, and only for modes with an active set or mask).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def softmax_fisher_vp(p: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    """Exact categorical softmax Fisher-vector product: F(p) dz = p * (dz - <p, dz>)."""
    return p * (dz - (p * dz).sum(dim=-1, keepdim=True))


@dataclass
class RetentionGroupBatch:
    """Precomputed stock (and optional donor) reference quantities for one retention group batch."""
    input_ids: torch.Tensor                  # (B, T) CPU long
    attention_mask: torch.Tensor             # (B, T) CPU long/bool
    group_name: str                          # e.g. "code", "prose", "1hop_guard", or specific source ID
    weight: float = 1.0                      # w_j
    margin: float = 0.0                      # b_j (tolerance for one-sided guards; default 0.0)
    # Cached FP32 reference quantities on shifted positions [:, :-1] (stored on CPU to save VRAM)
    z_ref: Optional[torch.Tensor] = None     # (B, T-1, V) FP32 stock logits (for fisher_segment)
    lp_ref: Optional[torch.Tensor] = None    # (B, T-1, V) FP32 stock log-probs
    nll_ref_mean: float = 0.0                # mean observed-token NLL of stock on valid tokens
    z_donor: Optional[torch.Tensor] = None   # (B, T-1, V) FP32 donor logits (if donor-aware mode)
    lp_donor: Optional[torch.Tensor] = None  # (B, T-1, V) FP32 donor log-probs
    dkl_ref_mean: float = 0.0                # mean CE(p_D, p_R) on valid tokens (for donor_kl_guard)
    n_valid: int = 0
    # Per-token stock references for guard_granularity="token" (small (B, T-1) FP32, CPU). Optional: derived
    # chunk-wise from lp_ref / lp_donor when absent.
    ce_ref_tok: Optional[torch.Tensor] = None    # (B, T-1) stock observed-token CE
    dce_ref_tok: Optional[torch.Tensor] = None   # (B, T-1) CE(p_D, p_R) per token


def valid_next_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Valid next-token positions where both position t and target t+1 are non-padding."""
    return attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()


@torch.no_grad()
def prepare_retention_group_batches(
    mR,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    group_names: Optional[Sequence[str]] = None,
    group_weights: Optional[Sequence[float]] = None,
    group_margins: Optional[Sequence[float]] = None,
    mD=None,
    need_donor: bool = False,
    need_raw_logits: bool = False,
    dev: Optional[torch.device] = None,
) -> List[RetentionGroupBatch]:
    """Cache FP32 stock (and optional donor) reference quantities for retention batches."""
    if dev is None:
        dev = next(mR.parameters()).device
    n = len(batches)
    names = list(group_names) if group_names is not None else [f"grp_{i}" for i in range(n)]
    weights = list(group_weights) if group_weights is not None else [1.0 / max(n, 1)] * n
    margins = list(group_margins) if group_margins is not None else [0.0] * n
    out: List[RetentionGroupBatch] = []
    for (ids, am), gname, w, b in zip(batches, names, weights, margins):
        ids_d, am_d = ids.to(dev), am.to(dev)
        vm = valid_next_mask(am_d)
        n_val = int(vm.sum().item())
        lg_r = mR(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
        lp_r = F.log_softmax(lg_r, dim=-1)
        tgt = ids_d[:, 1:]
        ce_r = -lp_r.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_r_mean = float(ce_r[vm].mean().item()) if n_val > 0 else 0.0

        z_d_cpu = None
        lp_d_cpu = None
        dkl_r_mean = 0.0
        ce_dr_cpu = None
        if need_donor:
            if mD is None:
                raise ValueError("need_donor=True requires donor model mD")
            lg_d = mD(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
            lp_d = F.log_softmax(lg_d, dim=-1)
            p_d = lp_d.exp()
            ce_dr = -(p_d * lp_r).sum(dim=-1)
            dkl_r_mean = float(ce_dr[vm].mean().item()) if n_val > 0 else 0.0
            lp_d_cpu = lp_d.cpu()
            ce_dr_cpu = ce_dr.cpu()
            if need_raw_logits:
                z_d_cpu = lg_d.cpu()
            del lg_d, lp_d, p_d

        out.append(RetentionGroupBatch(
            input_ids=ids.cpu(),
            attention_mask=am.cpu(),
            group_name=gname,
            weight=float(w),
            margin=float(b),
            z_ref=lg_r.cpu() if need_raw_logits else None,
            lp_ref=lp_r.cpu(),
            nll_ref_mean=nll_r_mean,
            z_donor=z_d_cpu,
            lp_donor=lp_d_cpu,
            dkl_ref_mean=dkl_r_mean,
            n_valid=n_val,
            ce_ref_tok=ce_r.cpu(),
            dce_ref_tok=ce_dr_cpu,
        ))
        del lg_r, lp_r
    return out


def retention_loss_and_cvp(
    mode: str,
    z: torch.Tensor,
    gb: RetentionGroupBatch,
    dz: Optional[torch.Tensor] = None,
    kd_beta: float = 1.0,
    seg_eps: float = 1e-8,
    guard_granularity: str = "group",
    chunk_elems: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """Compute scalar retention loss (differentiable w.r.t. z) and optional exact PSD curvature product C[dz].

    Args:
        mode: One of {"forward_kl", "nll_guard", "donor_kl_guard", "fisher_segment", "generic_kd"}.
        z: Current shifted FP32 logits (B, T-1, V).
        gb: Precomputed RetentionGroupBatch.
        dz: Optional tangent logits (B, T-1, V) from exact JVP. When provided, returns exact C[dz] (detached FP32).
        kd_beta: Weight on D_KL(p_D || p_theta) inside "generic_kd" mode (NLL guard gets weight 1.0 if margin/weight>0).
        seg_eps: Threshold below which d^T F_R d falls back to ordinary Fisher drift in "fisher_segment".
        guard_granularity: "group" (legacy one-sided guard on the group-mean delta) or "token" (one-sided guard
            on every valid token's delta; see module docstring for why the group guard never bound).
        chunk_elems: None/0 -> legacy dense path. Otherwise the memory-bounded chunked path that never holds more
            than ~`chunk_elems` vocab elements per temporary (same math; equal to dense up to FP32 summation order).

    Returns:
        (loss_scalar, cvp_tensor_or_None, diagnostics_dict)
    """
    if guard_granularity not in GUARD_GRANULARITIES:
        raise ValueError(f"guard_granularity must be one of {GUARD_GRANULARITIES}, got {guard_granularity!r}")
    if chunk_elems:
        return _retention_loss_and_cvp_chunked(mode, z, gb, dz=dz, kd_beta=kd_beta, seg_eps=seg_eps,
                                               guard_granularity=guard_granularity, chunk_elems=int(chunk_elems))
    return _retention_loss_and_cvp_dense(mode, z, gb, dz=dz, kd_beta=kd_beta, seg_eps=seg_eps,
                                         guard_granularity=guard_granularity)


GUARD_GRANULARITIES = ("group", "token")


def _dense_ref_tok(gb: RetentionGroupBatch, kind: str, dev) -> torch.Tensor:
    """Per-token stock reference (B, T-1) for token-granular guards: kind "ce" (observed) or "dce" (donor CE)."""
    if kind == "ce":
        if gb.ce_ref_tok is not None:
            return gb.ce_ref_tok.to(dev).float()
        if gb.lp_ref is None:
            raise ValueError("token-granular nll_guard requires ce_ref_tok or lp_ref in RetentionGroupBatch")
        tgt = gb.input_ids[:, 1:].to(dev)
        return -gb.lp_ref.to(dev).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    if gb.dce_ref_tok is not None:
        return gb.dce_ref_tok.to(dev).float()
    if gb.lp_ref is None or gb.lp_donor is None:
        raise ValueError("token-granular donor_kl_guard requires dce_ref_tok or (lp_ref, lp_donor)")
    return -(gb.lp_donor.to(dev).exp() * gb.lp_ref.to(dev)).sum(dim=-1)


def _group_guard_reduce(cur_tok, ref_mean, margin, w_j, vm_f, n_j, delta_key):
    """Legacy one-sided group-mean guard (identical formulas to the dense path)."""
    cur_mean = (cur_tok * vm_f).sum() / n_j
    h_j = cur_mean - ref_mean - margin
    active = bool(float(h_j.detach().item()) > 0.0)
    h_pos = F.relu(h_j)
    loss = 0.5 * w_j * (h_pos * h_pos)
    diag = {
        "h_j": float(h_j.detach().item()),
        delta_key: float((cur_mean - ref_mean).detach().item()),
        "active": 1.0 if active else 0.0,
    }
    return loss, diag, h_j, active


def _group_guard_state(cur_tok, ref_mean, margin, vm_f, n_j) -> Tuple[float, bool]:
    """(h_j, active) of the one-sided group guard with ONE host sync: `_group_guard_reduce`'s (and the dense path's)
    exact h_j formula, without the loss and the diagnostic scalars the curvature product never reads."""
    h_j = (cur_tok * vm_f).sum() / n_j - ref_mean - margin
    h_val = float(h_j.item())
    return h_val, h_val > 0.0


def _token_guard_reduce(cur_tok, ref_tok, margin, w_j, vm_f, n_j, delta_key):
    """Token-granular one-sided guard: R = (w_j / 2 n_j) sum_i vm_i [cur_i - ref_i - b]_+^2."""
    h_tok = cur_tok - ref_tok - margin
    h_pos = F.relu(h_tok) * vm_f
    loss = 0.5 * w_j * (h_pos * h_pos).sum() / n_j
    with torch.no_grad():
        act = ((h_tok > 0.0) & (vm_f > 0.0)).float()
        diag = {
            "h_j": float(((h_tok * vm_f).sum() / n_j).item()),             # mean token delta - b (= group h_j)
            delta_key: float((((cur_tok - ref_tok) * vm_f).sum() / n_j).item()),
            "active": float((act.sum() / n_j).item()),                     # fraction of valid tokens regressing
            "hinge_sq_mean": float(((h_pos * h_pos).sum() / n_j).item()),
        }
    return loss, diag


def _token_guard_cvp(h_tok, vm_f, n_j, w_j, p, u, dz):
    """Exact PSD active-token curvature (w_j/n_j) 1[h_i>0] (u_i <u_i, dz_i> + h_i F(p_i) dz_i), u_i = grad_z h_i."""
    act = ((h_tok > 0.0) & (vm_f > 0.0)).to(dz.dtype).unsqueeze(-1)
    return (w_j / n_j) * act * ((u * dz).sum(dim=-1, keepdim=True) * u + h_tok.unsqueeze(-1) * softmax_fisher_vp(p, dz))


def _retention_loss_and_cvp_dense(
    mode: str,
    z: torch.Tensor,
    gb: RetentionGroupBatch,
    dz: Optional[torch.Tensor] = None,
    kd_beta: float = 1.0,
    seg_eps: float = 1e-8,
    guard_granularity: str = "group",
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """Legacy dense implementation (materializes several full (B, T-1, V) FP32 tensors). Reference for tests."""
    dev = z.device
    am_d = gb.attention_mask.to(dev)
    vm = valid_next_mask(am_d)
    vm_f = vm.float()
    n_j = vm_f.sum().clamp(min=1.0)
    w_j = gb.weight
    lp = F.log_softmax(z, dim=-1)
    p = lp.exp()
    diag: Dict[str, float] = {"n_valid": float(gb.n_valid)}

    if mode == "forward_kl":
        lp_r = gb.lp_ref.to(dev)
        p_r = lp_r.exp()
        kl_tok = (p_r * (lp_r - lp)).sum(dim=-1)
        loss = w_j * (kl_tok * vm_f).sum() / n_j
        diag["kl_mean"] = float(((kl_tok * vm_f).sum() / n_j).detach().item())
        cvp = None
        if dz is not None:
            with torch.no_grad():
                cvp = (w_j / n_j) * softmax_fisher_vp(p.detach(), dz) * vm_f.unsqueeze(-1)
        return loss, cvp, diag

    if mode == "nll_guard":
        tgt = gb.input_ids[:, 1:].to(dev)
        ce_cur = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if guard_granularity == "token":
            ce_ref = _dense_ref_tok(gb, "ce", dev)
            loss, d_tok = _token_guard_reduce(ce_cur, ce_ref, gb.margin, w_j, vm_f, n_j, "nll_delta")
            diag.update(d_tok)
            cvp = None
            if dz is not None:
                with torch.no_grad():
                    u = p.detach().clone()
                    u.scatter_add_(-1, tgt.unsqueeze(-1), torch.full_like(tgt.unsqueeze(-1), -1.0, dtype=u.dtype))
                    cvp = _token_guard_cvp((ce_cur - ce_ref - gb.margin).detach(), vm_f, n_j, w_j, p.detach(), u, dz)
            return loss, cvp, diag
        nll_cur = (ce_cur * vm_f).sum() / n_j
        h_j = nll_cur - gb.nll_ref_mean - gb.margin
        active = bool(float(h_j.detach().item()) > 0.0)
        h_pos = F.relu(h_j)
        loss = 0.5 * w_j * (h_pos * h_pos)
        diag["h_j"] = float(h_j.detach().item())
        diag["nll_delta"] = float((nll_cur - gb.nll_ref_mean).detach().item())
        diag["active"] = 1.0 if active else 0.0
        cvp = None
        if dz is not None:
            with torch.no_grad():
                if not active:
                    cvp = torch.zeros_like(z)
                else:
                    # u_i = (p_i - e_{y_i}) / n_j on valid tokens
                    u = p.detach().clone()
                    u.scatter_add_(-1, tgt.unsqueeze(-1), torch.full_like(tgt.unsqueeze(-1), -1.0, dtype=u.dtype))
                    u = (u * vm_f.unsqueeze(-1)) / n_j
                    dot_u_dz = (u * dz).sum()
                    h_val = float(h_j.detach().item())
                    f_dz = softmax_fisher_vp(p.detach(), dz) * vm_f.unsqueeze(-1)
                    cvp = w_j * (dot_u_dz * u + (h_val / n_j) * f_dz)
        return loss, cvp, diag

    if mode == "donor_kl_guard":
        if gb.lp_donor is None:
            raise ValueError("donor_kl_guard requires lp_donor cached in RetentionGroupBatch")
        lp_d = gb.lp_donor.to(dev)
        p_d = lp_d.exp()
        ce_cur = -(p_d * lp).sum(dim=-1)
        if guard_granularity == "token":
            dce_ref = _dense_ref_tok(gb, "dce", dev)
            loss, d_tok = _token_guard_reduce(ce_cur, dce_ref, gb.margin, w_j, vm_f, n_j, "dkl_delta")
            diag.update(d_tok)
            cvp = None
            if dz is not None:
                with torch.no_grad():
                    cvp = _token_guard_cvp((ce_cur - dce_ref - gb.margin).detach(), vm_f, n_j, w_j, p.detach(),
                                           p.detach() - p_d, dz)
            return loss, cvp, diag
        ce_mean = (ce_cur * vm_f).sum() / n_j
        h_j = ce_mean - gb.dkl_ref_mean - gb.margin
        active = bool(float(h_j.detach().item()) > 0.0)
        h_pos = F.relu(h_j)
        loss = 0.5 * w_j * (h_pos * h_pos)
        diag["h_j"] = float(h_j.detach().item())
        diag["dkl_delta"] = float((ce_mean - gb.dkl_ref_mean).detach().item())
        diag["active"] = 1.0 if active else 0.0
        cvp = None
        if dz is not None:
            with torch.no_grad():
                if not active:
                    cvp = torch.zeros_like(z)
                else:
                    u = ((p.detach() - p_d) * vm_f.unsqueeze(-1)) / n_j
                    dot_u_dz = (u * dz).sum()
                    h_val = float(h_j.detach().item())
                    f_dz = softmax_fisher_vp(p.detach(), dz) * vm_f.unsqueeze(-1)
                    cvp = w_j * (dot_u_dz * u + (h_val / n_j) * f_dz)
        return loss, cvp, diag

    if mode == "fisher_segment":
        if gb.z_ref is None or gb.z_donor is None:
            raise ValueError("fisher_segment requires z_ref and z_donor cached in RetentionGroupBatch")
        z_r = gb.z_ref.to(dev)
        z_d = gb.z_donor.to(dev)
        p_r = gb.lp_ref.to(dev).exp()
        v = z - z_r
        d = z_d - z_r
        F_r_d = softmax_fisher_vp(p_r, d)
        denom = (d * F_r_d).sum(dim=-1)                       # (B, T-1) >= 0
        F_r_v = softmax_fisher_vp(p_r, v)
        numer = (d * F_r_v).sum(dim=-1)                       # (B, T-1)
        non_deg = denom > seg_eps
        raw_a = torch.where(non_deg, numer / denom.clamp(min=seg_eps), torch.zeros_like(denom))
        a = raw_a.clamp(0.0, 1.0)
        r_vec = v - a.unsqueeze(-1) * d
        F_r_r = softmax_fisher_vp(p_r, r_vec)
        quad_tok = 0.5 * (r_vec * F_r_r).sum(dim=-1)
        loss = w_j * (quad_tok * vm_f).sum() / n_j
        interior = non_deg & (raw_a > 0.0) & (raw_a < 1.0)
        diag["seg_loss"] = float(((quad_tok * vm_f).sum() / n_j).detach().item())
        diag["interior_frac"] = float(((interior.float() * vm_f).sum() / n_j).detach().item())
        diag["a_mean"] = float(((a * vm_f).sum() / n_j).detach().item())
        cvp = None
        if dz is not None:
            with torch.no_grad():
                F_r_dz = softmax_fisher_vp(p_r, dz)
                proj_coeff = torch.where(
                    interior,
                    (d * F_r_dz).sum(dim=-1) / denom.clamp(min=seg_eps),
                    torch.zeros_like(denom),
                )
                c_dz = F_r_dz - proj_coeff.unsqueeze(-1) * F_r_d
                cvp = (w_j / n_j) * c_dz * vm_f.unsqueeze(-1)
        return loss, cvp, diag

    if mode == "generic_kd":
        if gb.lp_donor is None:
            raise ValueError("generic_kd requires lp_donor cached in RetentionGroupBatch")
        lp_d = gb.lp_donor.to(dev)
        p_d = lp_d.exp()
        kd_tok = (p_d * (lp_d - lp)).sum(dim=-1)
        loss_kd = kd_beta * w_j * (kd_tok * vm_f).sum() / n_j
        loss_nll, cvp_nll, diag_nll = _retention_loss_and_cvp_dense("nll_guard", z, gb, dz=dz,
                                                                     guard_granularity=guard_granularity)
        loss = loss_kd + loss_nll
        diag.update(diag_nll)
        diag["kd_mean"] = float(((kd_tok * vm_f).sum() / n_j).detach().item())
        cvp = None
        if dz is not None:
            with torch.no_grad():
                cvp_kd = (kd_beta * w_j / n_j) * softmax_fisher_vp(p.detach(), dz) * vm_f.unsqueeze(-1)
                cvp = cvp_kd + cvp_nll
        return loss, cvp, diag

    raise ValueError(f"Unknown retention mode: {mode!r}")


# ------------------------------------------------------------------------------------------------ memory-chunked path
_GRAD_TERMS: Dict[str, Tuple[str, ...]] = {
    "forward_kl": ("kl",),
    "nll_guard": ("ce",),
    "donor_kl_guard": ("dce",),
    "fisher_segment": ("quad",),
    "generic_kd": ("kd", "ce"),
}


def chunk_slices(n_pos: int, batch: int, vocab: int, chunk_elems: int) -> List[slice]:
    """Sequence-position slices so each (B, chunk, V) temporary holds at most ~chunk_elems elements."""
    tc = max(1, int(chunk_elems) // max(int(batch) * int(vocab), 1))
    return [slice(s, min(s + tc, n_pos)) for s in range(0, n_pos, tc)]


def _check_mode_cache(mode: str, gb: RetentionGroupBatch) -> None:
    if mode not in _GRAD_TERMS:
        raise ValueError(f"Unknown retention mode: {mode!r}")
    if mode == "forward_kl" and gb.lp_ref is None:
        raise ValueError("forward_kl requires lp_ref cached in RetentionGroupBatch")
    if mode == "donor_kl_guard" and gb.lp_donor is None:
        raise ValueError("donor_kl_guard requires lp_donor cached in RetentionGroupBatch")
    if mode == "fisher_segment" and (gb.z_ref is None or gb.z_donor is None):
        raise ValueError("fisher_segment requires z_ref and z_donor cached in RetentionGroupBatch")
    if mode == "generic_kd" and gb.lp_donor is None:
        raise ValueError("generic_kd requires lp_donor cached in RetentionGroupBatch")


def _row_terms(mode: str, z_c: torch.Tensor, gb: RetentionGroupBatch, sl: slice, dev, seg_eps: float) -> Dict[str, torch.Tensor]:
    """Per-token (B, chunk) terms on positions `sl`, using exactly the dense per-token formulas.
    Differentiable w.r.t. z_c when grad is enabled. Cached CPU references are moved one chunk at a time."""
    out: Dict[str, torch.Tensor] = {}
    if mode == "forward_kl":
        lp = F.log_softmax(z_c, dim=-1)
        lp_r = gb.lp_ref[:, sl].to(dev)
        p_r = lp_r.exp()
        out["kl"] = (p_r * (lp_r - lp)).sum(dim=-1)
    elif mode in ("nll_guard", "generic_kd"):
        lp = F.log_softmax(z_c, dim=-1)
        if mode == "generic_kd":
            lp_d = gb.lp_donor[:, sl].to(dev)
            p_d = lp_d.exp()
            out["kd"] = (p_d * (lp_d - lp)).sum(dim=-1)
            del lp_d, p_d
        tgt = gb.input_ids[:, 1:][:, sl].to(dev)
        out["ce"] = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    elif mode == "donor_kl_guard":
        lp = F.log_softmax(z_c, dim=-1)
        p_d = gb.lp_donor[:, sl].to(dev).exp()
        out["dce"] = -(p_d * lp).sum(dim=-1)
    elif mode == "fisher_segment":
        z_r = gb.z_ref[:, sl].to(dev)
        z_d = gb.z_donor[:, sl].to(dev)
        p_r = gb.lp_ref[:, sl].to(dev).exp()
        v = z_c - z_r
        d = z_d - z_r
        del z_r, z_d
        F_r_d = softmax_fisher_vp(p_r, d)
        denom = (d * F_r_d).sum(dim=-1)
        del F_r_d
        F_r_v = softmax_fisher_vp(p_r, v)
        numer = (d * F_r_v).sum(dim=-1)
        del F_r_v
        non_deg = denom > seg_eps
        raw_a = torch.where(non_deg, numer / denom.clamp(min=seg_eps), torch.zeros_like(denom))
        a = raw_a.clamp(0.0, 1.0)
        r_vec = v - a.unsqueeze(-1) * d
        F_r_r = softmax_fisher_vp(p_r, r_vec)
        out["quad"] = 0.5 * (r_vec * F_r_r).sum(dim=-1)
        out["interior"] = (non_deg & (raw_a > 0.0) & (raw_a < 1.0)).float().detach()
        out["a"] = a
    else:
        raise ValueError(f"Unknown retention mode: {mode!r}")
    return out


def _ref_buffers(mode: str, gran: str, gb: RetentionGroupBatch, dev, slices: Sequence[slice]) -> Dict[str, torch.Tensor]:
    """Small (B, T-1) per-token stock references for token-granular guards (built chunk-wise if not cached)."""
    ref: Dict[str, torch.Tensor] = {}
    if gran != "token":
        return ref
    if mode in ("nll_guard", "generic_kd"):
        if gb.ce_ref_tok is not None:
            ref["ce"] = gb.ce_ref_tok.to(dev).float()
        else:
            if gb.lp_ref is None:
                raise ValueError("token-granular nll_guard requires ce_ref_tok or lp_ref in RetentionGroupBatch")
            tgt = gb.input_ids[:, 1:].to(dev)
            ref["ce"] = torch.cat([-gb.lp_ref[:, sl].to(dev).gather(-1, tgt[:, sl].unsqueeze(-1)).squeeze(-1)
                                   for sl in slices], dim=1)
    if mode == "donor_kl_guard":
        if gb.dce_ref_tok is not None:
            ref["dce"] = gb.dce_ref_tok.to(dev).float()
        else:
            if gb.lp_ref is None or gb.lp_donor is None:
                raise ValueError("token-granular donor_kl_guard requires dce_ref_tok or (lp_ref, lp_donor)")
            ref["dce"] = torch.cat([-(gb.lp_donor[:, sl].to(dev).exp() * gb.lp_ref[:, sl].to(dev)).sum(dim=-1)
                                    for sl in slices], dim=1)
    return ref


def _guard_reduce(cur_tok, ref_mean, ref_tok, gb, vm_f, n_j, gran, delta_key):
    if gran == "token":
        return _token_guard_reduce(cur_tok, ref_tok, gb.margin, gb.weight, vm_f, n_j, delta_key)
    loss, d, _, _ = _group_guard_reduce(cur_tok, ref_mean, gb.margin, gb.weight, vm_f, n_j, delta_key)
    return loss, d


def _reduce_terms(mode, T, gb, vm_f, n_j, gran, kd_beta, ref) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Scalar loss + diagnostics from full (B, T-1) per-token term buffers (dense-path formulas)."""
    w_j = gb.weight
    diag: Dict[str, float] = {"n_valid": float(gb.n_valid)}
    if mode == "forward_kl":
        kl_tok = T["kl"]
        loss = w_j * (kl_tok * vm_f).sum() / n_j
        diag["kl_mean"] = float(((kl_tok * vm_f).sum() / n_j).detach().item())
    elif mode == "nll_guard":
        loss, d = _guard_reduce(T["ce"], gb.nll_ref_mean, ref.get("ce"), gb, vm_f, n_j, gran, "nll_delta")
        diag.update(d)
    elif mode == "donor_kl_guard":
        loss, d = _guard_reduce(T["dce"], gb.dkl_ref_mean, ref.get("dce"), gb, vm_f, n_j, gran, "dkl_delta")
        diag.update(d)
    elif mode == "fisher_segment":
        loss = w_j * (T["quad"] * vm_f).sum() / n_j
        diag["seg_loss"] = float(((T["quad"] * vm_f).sum() / n_j).detach().item())
        diag["interior_frac"] = float(((T["interior"] * vm_f).sum() / n_j).detach().item())
        diag["a_mean"] = float(((T["a"] * vm_f).sum() / n_j).detach().item())
    elif mode == "generic_kd":
        kd_tok = T["kd"]
        loss_kd = kd_beta * w_j * (kd_tok * vm_f).sum() / n_j
        loss_nll, d = _guard_reduce(T["ce"], gb.nll_ref_mean, ref.get("ce"), gb, vm_f, n_j, gran, "nll_delta")
        loss = loss_kd + loss_nll
        diag["n_valid"] = float(gb.n_valid)
        diag.update(d)
        diag["kd_mean"] = float(((kd_tok * vm_f).sum() / n_j).detach().item())
    else:
        raise ValueError(f"Unknown retention mode: {mode!r}")
    return loss, diag


class _ChunkedRetentionLoss(torch.autograd.Function):
    """Returns a precomputed scalar loss; backward recomputes each chunk's vocab math and back-propagates
    dL/dterm (exact coefficients from autograd on the small (B, T-1) buffers) one chunk at a time."""

    @staticmethod
    def forward(ctx, z, loss_val, spec):  # noqa: D401
        ctx.spec = spec
        ctx.save_for_backward(z)
        return loss_val.detach().clone()

    @staticmethod
    def backward(ctx, g_out):
        (z,) = ctx.saved_tensors
        spec = ctx.spec
        grad = torch.zeros(z.shape, dtype=z.dtype, device=z.device)
        for sl in spec["slices"]:
            z_c = z[:, sl].detach().requires_grad_(True)
            with torch.enable_grad():
                terms = _row_terms(spec["mode"], z_c, spec["gb"], sl, z.device, spec["seg_eps"])
                surr = None
                for k, c in spec["coefs"].items():
                    t = (c[:, sl] * terms[k]).sum()
                    surr = t if surr is None else surr + t
            (g_c,) = torch.autograd.grad(surr, z_c)
            grad[:, sl] = g_c
            del terms, surr, g_c, z_c
        grad.mul_(g_out)
        return grad, None, None


def _chunked_guard_cvp(out, mode, z, gb, dz, slices, vm_f, n_j, gran, T_det, ref, dev):
    """Add the (group or token) one-sided guard curvature product into `out`, chunk by chunk."""
    w_j = gb.weight
    key = "dce" if mode == "donor_kl_guard" else "ce"
    tgt = gb.input_ids[:, 1:].to(dev)

    def _p_u(sl, scale_vm: bool):
        p = F.log_softmax(z[:, sl], dim=-1).exp()
        if key == "ce":
            u = p.clone()
            t_sl = tgt[:, sl].unsqueeze(-1)
            u.scatter_add_(-1, t_sl, torch.full_like(t_sl, -1.0, dtype=u.dtype))
        else:
            u = p - gb.lp_donor[:, sl].to(dev).exp()
        if scale_vm:
            u = (u * vm_f[:, sl].unsqueeze(-1)) / n_j
        return p, u

    if gran == "token":
        h_tok = T_det[key] - ref[key] - gb.margin
        for sl in slices:
            p, u = _p_u(sl, scale_vm=False)
            out[:, sl] += _token_guard_cvp(h_tok[:, sl], vm_f[:, sl], n_j, w_j, p, u, dz[:, sl])
            del p, u
        return out

    ref_mean = gb.dkl_ref_mean if key == "dce" else gb.nll_ref_mean
    h_val, active = _group_guard_state(T_det[key], ref_mean, gb.margin, vm_f, n_j)   # same h_j, 1 sync (was 4)
    if not active:
        return out
    dot_u_dz = torch.zeros((), dtype=dz.dtype, device=dev)
    for sl in slices:                                    # pass 1: global <u, dz>
        _, u = _p_u(sl, scale_vm=True)
        dot_u_dz = dot_u_dz + (u * dz[:, sl]).sum()
        del u
    for sl in slices:                                    # pass 2: write w_j (<u,dz> u + h/n F(p) dz)
        p, u = _p_u(sl, scale_vm=True)
        f_dz = softmax_fisher_vp(p, dz[:, sl]) * vm_f[:, sl].unsqueeze(-1)
        out[:, sl] += w_j * (dot_u_dz * u + (h_val / n_j) * f_dz)
        del p, u, f_dz
    return out


@torch.no_grad()
def _chunked_cvp(mode, z, gb, dz, slices, vm_f, n_j, gran, kd_beta, seg_eps, T_det, ref) -> torch.Tensor:
    dev = z.device
    w_j = gb.weight
    out = torch.zeros(dz.shape, dtype=dz.dtype, device=dev)
    if mode in ("forward_kl", "generic_kd"):
        scale = (w_j / n_j) if mode == "forward_kl" else (kd_beta * w_j / n_j)
        for sl in slices:
            p = F.log_softmax(z[:, sl], dim=-1).exp()
            out[:, sl] = scale * softmax_fisher_vp(p, dz[:, sl]) * vm_f[:, sl].unsqueeze(-1)
            del p
        if mode == "generic_kd":
            _chunked_guard_cvp(out, "nll_guard", z, gb, dz, slices, vm_f, n_j, gran, T_det, ref, dev)
        return out
    if mode in ("nll_guard", "donor_kl_guard"):
        return _chunked_guard_cvp(out, mode, z, gb, dz, slices, vm_f, n_j, gran, T_det, ref, dev)
    if mode == "fisher_segment":
        for sl in slices:
            z_r = gb.z_ref[:, sl].to(dev)
            d = gb.z_donor[:, sl].to(dev) - z_r
            p_r = gb.lp_ref[:, sl].to(dev).exp()
            v = z[:, sl] - z_r
            del z_r
            F_r_d = softmax_fisher_vp(p_r, d)
            denom = (d * F_r_d).sum(dim=-1)
            numer = (d * softmax_fisher_vp(p_r, v)).sum(dim=-1)
            del v
            non_deg = denom > seg_eps
            raw_a = torch.where(non_deg, numer / denom.clamp(min=seg_eps), torch.zeros_like(denom))
            interior = non_deg & (raw_a > 0.0) & (raw_a < 1.0)
            F_r_dz = softmax_fisher_vp(p_r, dz[:, sl])
            proj_coeff = torch.where(interior, (d * F_r_dz).sum(dim=-1) / denom.clamp(min=seg_eps), torch.zeros_like(denom))
            c_dz = F_r_dz - proj_coeff.unsqueeze(-1) * F_r_d
            out[:, sl] = (w_j / n_j) * c_dz * vm_f[:, sl].unsqueeze(-1)
            del d, p_r, F_r_d, F_r_dz, c_dz
        return out
    raise ValueError(f"Unknown retention mode: {mode!r}")


def _retention_loss_and_cvp_chunked(
    mode: str,
    z: torch.Tensor,
    gb: RetentionGroupBatch,
    dz: Optional[torch.Tensor] = None,
    kd_beta: float = 1.0,
    seg_eps: float = 1e-8,
    guard_granularity: str = "group",
    chunk_elems: int = 1 << 24,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """Memory-bounded equivalent of `_retention_loss_and_cvp_dense` (same math, sequence-chunked vocab work)."""
    _check_mode_cache(mode, gb)
    dev = z.device
    vm = valid_next_mask(gb.attention_mask.to(dev))
    vm_f = vm.float()
    n_j = vm_f.sum().clamp(min=1.0)
    B, n_pos, V = z.shape
    slices = chunk_slices(n_pos, B, V, chunk_elems)
    with torch.no_grad():
        parts = [_row_terms(mode, z[:, sl].detach(), gb, sl, dev, seg_eps) for sl in slices]
        T_det = {k: torch.cat([pt[k] for pt in parts], dim=1) for k in parts[0]}
        del parts
        ref = _ref_buffers(mode, guard_granularity, gb, dev, slices)
        loss_val, diag = _reduce_terms(mode, T_det, gb, vm_f, n_j, guard_granularity, kd_beta, ref)
    loss = loss_val
    if z.requires_grad and torch.is_grad_enabled():
        leaves = {k: T_det[k].detach().clone().requires_grad_(True) for k in _GRAD_TERMS[mode]}
        with torch.enable_grad():
            loss_t, _ = _reduce_terms(mode, {**T_det, **leaves}, gb, vm_f, n_j, guard_granularity, kd_beta, ref)
            coefs: Dict[str, torch.Tensor] = {}
            if loss_t.requires_grad:
                gs = torch.autograd.grad(loss_t, list(leaves.values()), allow_unused=True)
                coefs = {k: g.detach() for k, g in zip(leaves.keys(), gs) if g is not None and bool(g.any())}
        if coefs:
            spec = {"mode": mode, "gb": gb, "slices": slices, "coefs": coefs, "seg_eps": seg_eps}
            loss = _ChunkedRetentionLoss.apply(z, loss_val, spec)
        # else: gradient is exactly zero (e.g. inactive one-sided guard) -> loss carries no graph
    cvp = None
    if dz is not None:
        cvp = _chunked_cvp(mode, z.detach(), gb, dz, slices, vm_f, n_j, guard_granularity, kd_beta, seg_eps, T_det, ref)
    return loss, cvp, diag


# ------------------------------------------------------------------------------------------------ curvature-only paths
# The GGN-vector product needs C[dz] only. `retention_loss_and_cvp` also builds the loss (forward_kl moves the stock
# reference lp_ref to the device, chunk by chunk, for a KL the GGN discards), its diagnostics (up to four host syncs per
# batch) and, chunked, every per-token term of `_row_terms`. The functions below compute the SAME curvature product,
# with the same active sets, and nothing else.
_GUARD_KEY: Dict[str, str] = {"nll_guard": "ce", "generic_kd": "ce", "donor_kl_guard": "dce"}
_GUARD_TERM_MODE: Dict[str, str] = {"nll_guard": "nll_guard", "generic_kd": "nll_guard",
                                    "donor_kl_guard": "donor_kl_guard"}


def _check_cvp_cache(mode: str, gb: RetentionGroupBatch) -> None:
    """Validate only the caches the curvature product reads (forward_kl and generic_kd's KD term read none; the loss
    path still validates everything)."""
    if mode not in _GRAD_TERMS:
        raise ValueError(f"Unknown retention mode: {mode!r}")
    if mode == "donor_kl_guard" and gb.lp_donor is None:
        raise ValueError("donor_kl_guard requires lp_donor cached in RetentionGroupBatch")
    if mode == "fisher_segment" and (gb.z_ref is None or gb.z_donor is None or gb.lp_ref is None):
        raise ValueError("fisher_segment requires z_ref, z_donor and lp_ref cached in RetentionGroupBatch")


def retention_cvp_only(
    mode: str,
    z: torch.Tensor,
    gb: RetentionGroupBatch,
    dz: torch.Tensor,
    kd_beta: float = 1.0,
    seg_eps: float = 1e-8,
    guard_granularity: str = "group",
    chunk_elems: Optional[int] = None,
) -> torch.Tensor:
    """Curvature-only twin of `retention_loss_and_cvp(mode, z, gb, dz=dz, ...)[1]` for the GGN-vector-product hot path.

    Same formulas op for op on the same (dense or chunked) layout, hence the same exact PSD C[dz] (bit-identical on a
    deterministic backend), the same one-sided-guard active sets and the same fisher_segment interior masks:
      * forward_kl: (w_j / n_j) F(p_theta) dz on valid tokens; never touches the stock reference lp_ref (no host->device
        copy of a (B, T-1, V) reference), no `_row_terms` / `_reduce_terms`, no loss, no `.item()`;
      * nll_guard / donor_kl_guard / generic_kd: only the per-token guard terms the active set needs (generic_kd's KD
        term needs no donor at all); one host sync for a group guard's h_j (was four), none for the token guard;
      * fisher_segment: only the interior mask and the projected Fisher product (no segment loss, a or quad terms).
    Returns a detached FP32 (B, T-1, V) tensor (all zeros for an inactive group guard)."""
    if guard_granularity not in GUARD_GRANULARITIES:
        raise ValueError(f"guard_granularity must be one of {GUARD_GRANULARITIES}, got {guard_granularity!r}")
    _check_cvp_cache(mode, gb)
    with torch.no_grad():
        if chunk_elems:
            return _retention_cvp_chunked(mode, z.detach(), gb, dz, kd_beta, seg_eps, guard_granularity,
                                          int(chunk_elems))
        return _retention_cvp_dense(mode, z.detach(), gb, dz, kd_beta, seg_eps, guard_granularity)


def _dense_guard_cvp(mode, z, lp, p, gb, dz, vm_f, n_j, w_j, gran) -> torch.Tensor:
    """`_retention_loss_and_cvp_dense`'s one-sided guard curvature (nll_guard / donor_kl_guard), formula for formula."""
    dev = z.device
    if mode == "nll_guard":
        tgt = gb.input_ids[:, 1:].to(dev)
        cur = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        ref_kind, ref_mean, p_d = "ce", gb.nll_ref_mean, None
    else:
        tgt = None
        p_d = gb.lp_donor.to(dev).exp()
        cur = -(p_d * lp).sum(dim=-1)
        ref_kind, ref_mean = "dce", gb.dkl_ref_mean

    def _u() -> torch.Tensor:
        if p_d is not None:
            return p - p_d
        u = p.clone()
        u.scatter_add_(-1, tgt.unsqueeze(-1), torch.full_like(tgt.unsqueeze(-1), -1.0, dtype=u.dtype))
        return u

    if gran == "token":
        return _token_guard_cvp(cur - _dense_ref_tok(gb, ref_kind, dev) - gb.margin, vm_f, n_j, w_j, p, _u(), dz)
    h_val, active = _group_guard_state(cur, ref_mean, gb.margin, vm_f, n_j)
    if not active:
        return torch.zeros_like(z)
    u = (_u() * vm_f.unsqueeze(-1)) / n_j
    dot_u_dz = (u * dz).sum()
    f_dz = softmax_fisher_vp(p, dz) * vm_f.unsqueeze(-1)
    return w_j * (dot_u_dz * u + (h_val / n_j) * f_dz)


def _retention_cvp_dense(mode, z, gb, dz, kd_beta, seg_eps, gran) -> torch.Tensor:
    """`_retention_loss_and_cvp_dense`'s curvature branches, formula for formula (no loss, no diagnostics)."""
    dev = z.device
    vm_f = valid_next_mask(gb.attention_mask.to(dev)).float()
    n_j = vm_f.sum().clamp(min=1.0)
    w_j = gb.weight
    if mode == "fisher_segment":
        z_r = gb.z_ref.to(dev)
        d = gb.z_donor.to(dev) - z_r
        p_r = gb.lp_ref.to(dev).exp()
        F_r_d = softmax_fisher_vp(p_r, d)
        denom = (d * F_r_d).sum(dim=-1)
        numer = (d * softmax_fisher_vp(p_r, z - z_r)).sum(dim=-1)
        non_deg = denom > seg_eps
        raw_a = torch.where(non_deg, numer / denom.clamp(min=seg_eps), torch.zeros_like(denom))
        interior = non_deg & (raw_a > 0.0) & (raw_a < 1.0)
        F_r_dz = softmax_fisher_vp(p_r, dz)
        proj_coeff = torch.where(interior, (d * F_r_dz).sum(dim=-1) / denom.clamp(min=seg_eps), torch.zeros_like(denom))
        c_dz = F_r_dz - proj_coeff.unsqueeze(-1) * F_r_d
        return (w_j / n_j) * c_dz * vm_f.unsqueeze(-1)
    lp = F.log_softmax(z, dim=-1)
    p = lp.exp()
    if mode == "forward_kl":
        return (w_j / n_j) * softmax_fisher_vp(p, dz) * vm_f.unsqueeze(-1)
    if mode == "generic_kd":
        cvp_kd = (kd_beta * w_j / n_j) * softmax_fisher_vp(p, dz) * vm_f.unsqueeze(-1)
        return cvp_kd + _dense_guard_cvp("nll_guard", z, lp, p, gb, dz, vm_f, n_j, w_j, gran)
    return _dense_guard_cvp(mode, z, lp, p, gb, dz, vm_f, n_j, w_j, gran)


def _retention_cvp_chunked(mode, z, gb, dz, kd_beta, seg_eps, gran, chunk_elems) -> torch.Tensor:
    """`_retention_loss_and_cvp_chunked`'s curvature product: `_chunked_cvp` fed only the per-token guard terms its
    active sets read (forward_kl and fisher_segment read none; generic_kd reads its observed-token CE, not its KD)."""
    dev = z.device
    vm_f = valid_next_mask(gb.attention_mask.to(dev)).float()
    n_j = vm_f.sum().clamp(min=1.0)
    B, n_pos, V = z.shape
    slices = chunk_slices(n_pos, B, V, chunk_elems)
    T_det: Dict[str, torch.Tensor] = {}
    ref: Dict[str, torch.Tensor] = {}
    term_mode = _GUARD_TERM_MODE.get(mode)
    if term_mode is not None and slices:
        parts = [_row_terms(term_mode, z[:, sl], gb, sl, dev, seg_eps) for sl in slices]
        T_det = {k: torch.cat([pt[k] for pt in parts], dim=1) for k in parts[0]}
        del parts
        ref = _ref_buffers(mode, gran, gb, dev, slices)
    return _chunked_cvp(mode, z, gb, dz, slices, vm_f, n_j, gran, kd_beta, seg_eps, T_det, ref)


@torch.no_grad()
def retention_head_cvp(
    mode: str,
    gb: RetentionGroupBatch,
    h: Optional[torch.Tensor],
    dh: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    kd_beta: float = 1.0,
    seg_eps: float = 1e-8,
    guard_granularity: str = "group",
    chunk_elems: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """The retention GGN block pulled back through a FROZEN linear head, streamed over sequence positions:

        g_h = scale * C[dz] W,   dz = dh W^T,   logits z = h W^T + b        ((B, n, H) <- (B, n, V) <- (B, n, H))

    i.e. the gradient `scale * <retention_cvp_only(mode, z, gb, dz), logits>` sends into the head input, computed
    chunk by chunk (`chunk_slices`; chunk_elems None/0 -> one chunk = the dense formulas) as
    g_h[:, c] = (scale * C_c[dh_c W^T]) W, so no (B, n, V) tangent or curvature tensor is ever materialised (cf. the
    span head in experiments/phaseF3_nontwin_4b.py). Each chunk uses `retention_cvp_only`'s formulas on the same position
    slices, so the guard active sets and fisher_segment interior masks are those of the logit-space path PROVIDED `z`
    holds the same logits:
      * pass `z` (the exact logits, e.g. the reference's full-row lm_head GEMM) for every mode with an active set or a
        mask (nll_guard, donor_kl_guard, generic_kd, fisher_segment): a one-sided guard sitting on its boundary (h = 0
        at stock) or a segment interior test must see bit-identical logits;
      * forward_kl has no mask: `z=None` recomputes each chunk's logits from `h` (FP32 GEMM rounding only).
    A group guard needs the global h_j and <u, dz> before any chunk is final, so an ACTIVE group guard costs one extra
    tangent-chunk GEMM per chunk. Returns the FP32 (B, n, H) pull-back, or None when the curvature is exactly zero (an
    inactive group nll_guard / donor_kl_guard)."""
    if guard_granularity not in GUARD_GRANULARITIES:
        raise ValueError(f"guard_granularity must be one of {GUARD_GRANULARITIES}, got {guard_granularity!r}")
    _check_cvp_cache(mode, gb)
    if z is None and h is None:
        raise ValueError("retention_head_cvp needs the exact logits `z` or the head input `h`")
    B, n_pos, _ = dh.shape
    if n_pos == 0:
        return None
    dev = dh.device
    W = weight.detach().float()
    b = None if bias is None else bias.detach().float()
    V = int(W.shape[0])
    vm_f = valid_next_mask(gb.attention_mask.to(dev)).float()
    n_j = vm_f.sum().clamp(min=1.0)
    w_j = gb.weight
    slices = chunk_slices(n_pos, B, V, chunk_elems) if chunk_elems else [slice(0, n_pos)]
    key = _GUARD_KEY.get(mode)
    tgt = gb.input_ids[:, 1:].to(dev) if key == "ce" else None
    ref = _ref_buffers(mode, guard_granularity, gb, dev, slices) if key is not None else {}

    def _z(sl: slice) -> torch.Tensor:
        return z[:, sl] if z is not None else F.linear(h[:, sl].contiguous(), W, b)

    def _dz(sl: slice) -> torch.Tensor:
        return F.linear(dh[:, sl].contiguous(), W)

    def _guard_terms(sl: slice, z_c: torch.Tensor):
        """(log p, per-token guard term, donor probs or None): `_row_terms`' exact formulas."""
        lp = F.log_softmax(z_c, dim=-1)
        if key == "ce":
            return lp, -lp.gather(-1, tgt[:, sl].unsqueeze(-1)).squeeze(-1), None
        p_d = gb.lp_donor[:, sl].to(dev).exp()
        return lp, -(p_d * lp).sum(dim=-1), p_d

    def _u(sl: slice, p: torch.Tensor, p_d: Optional[torch.Tensor]) -> torch.Tensor:
        """u = grad_z of the guard term (unscaled): p - e_y (observed) or p - p_D (donor)."""
        if key == "ce":
            u = p.clone()
            t_sl = tgt[:, sl].unsqueeze(-1)
            u.scatter_add_(-1, t_sl, torch.full_like(t_sl, -1.0, dtype=u.dtype))
            return u
        return p - p_d

    h_val, active, dot_u_dz = 0.0, False, None
    if key is not None and guard_granularity == "group":
        cur = torch.cat([_guard_terms(sl, _z(sl))[1] for sl in slices], dim=1)
        h_val, active = _group_guard_state(cur, gb.dkl_ref_mean if key == "dce" else gb.nll_ref_mean, gb.margin,
                                           vm_f, n_j)
        del cur
        if active:                                   # global <u, dz> before any chunk of the product can be written
            dot_u_dz = torch.zeros((), dtype=torch.float32, device=dev)
            for sl in slices:
                lp, _, p_d = _guard_terms(sl, _z(sl))
                u = (_u(sl, lp.exp(), p_d) * vm_f[:, sl].unsqueeze(-1)) / n_j
                dot_u_dz = dot_u_dz + (u * _dz(sl)).sum()
                del lp, p_d, u
        elif mode != "generic_kd":
            return None                              # inactive one-sided group guard: exactly zero curvature

    g_h = torch.zeros((B, n_pos, W.shape[1]), dtype=torch.float32, device=dev)
    for sl in slices:
        z_c, dz_c = _z(sl), _dz(sl)
        vm_c = vm_f[:, sl].unsqueeze(-1)
        if mode == "fisher_segment":
            z_r = gb.z_ref[:, sl].to(dev)
            d = gb.z_donor[:, sl].to(dev) - z_r
            p_r = gb.lp_ref[:, sl].to(dev).exp()
            F_r_d = softmax_fisher_vp(p_r, d)
            denom = (d * F_r_d).sum(dim=-1)
            numer = (d * softmax_fisher_vp(p_r, z_c - z_r)).sum(dim=-1)
            non_deg = denom > seg_eps
            raw_a = torch.where(non_deg, numer / denom.clamp(min=seg_eps), torch.zeros_like(denom))
            interior = non_deg & (raw_a > 0.0) & (raw_a < 1.0)
            F_r_dz = softmax_fisher_vp(p_r, dz_c)
            proj_coeff = torch.where(interior, (d * F_r_dz).sum(dim=-1) / denom.clamp(min=seg_eps),
                                     torch.zeros_like(denom))
            cvp = (w_j / n_j) * (F_r_dz - proj_coeff.unsqueeze(-1) * F_r_d) * vm_c
            del z_r, d, p_r, F_r_d, F_r_dz
        else:
            if key is not None:
                lp, cur_c, p_d = _guard_terms(sl, z_c)
            else:
                lp, cur_c, p_d = F.log_softmax(z_c, dim=-1), None, None
            p = lp.exp()
            del lp
            cvp = None
            if mode in ("forward_kl", "generic_kd"):
                s = (w_j / n_j) if mode == "forward_kl" else (kd_beta * w_j / n_j)
                cvp = s * softmax_fisher_vp(p, dz_c) * vm_c
            if key is not None and (guard_granularity == "token" or active):
                if guard_granularity == "token":
                    g = _token_guard_cvp(cur_c - ref[key][:, sl] - gb.margin, vm_f[:, sl], n_j, w_j, p,
                                         _u(sl, p, p_d), dz_c)
                else:
                    u = (_u(sl, p, p_d) * vm_c) / n_j
                    f_dz = softmax_fisher_vp(p, dz_c) * vm_c
                    g = w_j * (dot_u_dz * u + (h_val / n_j) * f_dz)
                    del u, f_dz
                cvp = g if cvp is None else cvp + g
                del g
            del p, p_d, cur_c
            if cvp is None:
                continue
        g_h[:, sl] = torch.matmul(cvp.mul_(scale), W)
        del z_c, dz_c, cvp
    return g_h
