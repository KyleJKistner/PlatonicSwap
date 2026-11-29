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
        if need_donor:
            if mD is None:
                raise ValueError("need_donor=True requires donor model mD")
            lg_d = mD(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
            lp_d = F.log_softmax(lg_d, dim=-1)
            p_d = lp_d.exp()
            ce_dr = -(p_d * lp_r).sum(dim=-1)
            dkl_r_mean = float(ce_dr[vm].mean().item()) if n_val > 0 else 0.0
            lp_d_cpu = lp_d.cpu()
            if need_raw_logits:
                z_d_cpu = lg_d.cpu()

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
        ))
    return out


def retention_loss_and_cvp(
    mode: str,
    z: torch.Tensor,
    gb: RetentionGroupBatch,
    dz: Optional[torch.Tensor] = None,
    kd_beta: float = 1.0,
    seg_eps: float = 1e-8,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """Compute scalar retention loss (differentiable w.r.t. z) and optional exact PSD curvature product C[dz].

    Args:
        mode: One of {"forward_kl", "nll_guard", "donor_kl_guard", "fisher_segment", "generic_kd"}.
        z: Current shifted FP32 logits (B, T-1, V).
        gb: Precomputed RetentionGroupBatch.
        dz: Optional tangent logits (B, T-1, V) from exact JVP. When provided, returns exact C[dz] (detached FP32).
        kd_beta: Weight on D_KL(p_D || p_theta) inside "generic_kd" mode (NLL guard gets weight 1.0 if margin/weight>0).
        seg_eps: Threshold below which d^T F_R d falls back to ordinary Fisher drift in "fisher_segment".

    Returns:
        (loss_scalar, cvp_tensor_or_None, diagnostics_dict)
    """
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
        loss_nll, cvp_nll, diag_nll = retention_loss_and_cvp("nll_guard", z, gb, dz=dz)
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
