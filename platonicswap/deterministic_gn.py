#!/usr/bin/env python3
"""deterministic_gn.py — Deterministic Coupled Damped Gauss-Newton (GGN-CG) attention-routing compiler.

Packaged from the lab scripts `exp_deterministic_gn_compiler.py` (task-7970, GN3) and `exp_gn5_bosfix_probe.py`
(GN5 + left-pad-safe BOS sink mask). It is numerically the same objective, with these hardening changes:

  * No `qwen3_lab` dependency. The device is the model's own device (never auto-selected). Head geometry
    (n_heads, n_kv, head_dim, GQA group size) comes from `config`, not from hard-coded 16/8/128/2048/1024.
  * Left-padding-safe sink: per-row `bos_idx = attention_mask.argmax(1)` (first valid token), masked in both the
    sink weight `(1 - p_bos)` and the non-sink KL (Council v5 #346). The old `[..., 0]` / `[..., 1:]` slicing is gone.
  * Controls through the IDENTICAL operator:
      - `self_sharp_beta`  -> SELF-SHARP (teacher = recipient, pT := normalize(pT ** beta))
      - `teacher_map`      -> SELF-GRAFT / cross-head teachers: target head (l, g) learns the pattern of source head
                              (l_src, g_src) of `mT` (use mT = recipient for a donor-free self-graft)
      - `kl_matched_alpha` -> dose-scales the fitted ΔW to match a target retention KL (budget/KL-matched controls)
      - `alpha_sweep`      -> dose-response; alpha = 0 is bit-identical to stock by construction
  * Returns `GNResult(model, deltas, history, config)`. `model` is a folded vanilla `Qwen3ForCausalLM` with zero
    hooks; do NOT call `.to(dtype)` on it (that casts the fp32 rotary buffer; see sealed_eval.buffer_diff).

ZERO AdamW, ZERO SGD, ZERO random init: every ΔW starts at exactly 0, and every step is a damped CG solve of
    (J_att^T F_att J_att + lam_kl * J_kl^T F_kl J_kl + mu I) Δθ = -g
with an exact softmax Fisher-vector product F(u) = p ⊙ (u - <p, u>), finite-difference JVP + 1 VJP, a deterministic
Levenberg-Marquardt mu schedule and an Armijo-style backtracking line search.

CPU unit tests: `python -m unittest tests.test_deterministic_gn` (toy Qwen3; no MPS).
"""
from __future__ import annotations

import copy
import gc
import math
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Batch = Tuple[torch.Tensor, torch.Tensor]          # (input_ids, attention_mask), left-padded for routing batches
HeadSel = Tuple[int, int]                           # (layer, kv_group)


# ------------------------------------------------------------------------------------------------ utilities
def _dev(m: nn.Module) -> torch.device:
    return next(m.parameters()).device


def free_cache(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def head_geometry(model) -> Tuple[int, int, int, int]:
    cfg = model.config
    n_h, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_h
    return n_h, n_kv, hd, n_h // n_kv


def make_batches(enc, bs: int) -> List[Batch]:
    n = enc["input_ids"].shape[0]
    return [(enc["input_ids"][st:st + bs], enc["attention_mask"][st:st + bs]) for st in range(0, n, bs)]


def apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    return (x * cos) + (torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin)


@torch.no_grad()
def get_layers_z(mod, ids, am, layers) -> Dict[int, torch.Tensor]:
    """Post-input_layernorm hidden states (the q/k/v input) at the requested layers."""
    box: Dict[int, torch.Tensor] = {}
    with ExitStack() as stk:
        for l in layers:
            stk.callback(mod.model.layers[l].input_layernorm.register_forward_hook(
                lambda _m, _i, o, li=l: box.__setitem__(li, o.detach())).remove)
        mod(ids, attention_mask=am, use_cache=False)
    return box


def group_scores(mod, layer: int, z, am, groups: Optional[Sequence[int]] = None):
    """Pre-softmax attention scores (B, heads, T, T) for the query heads of the given KV groups, with causal and
    pad masks applied. Head order is [g*gs .. (g+1)*gs-1 for g in groups]; it equals qwen3_lab.probs_from_z /
    scores_for_groups_diff for Qwen3 (gs = 2). Differentiable through (wrapped) q_proj / k_proj."""
    n_h, n_kv, hd, gs = head_geometry(mod)
    attn = mod.model.layers[layer].self_attn
    B, T, _ = z.shape
    q = attn.q_norm(attn.q_proj(z).view(B, T, n_h, hd)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(z).view(B, T, n_kv, hd)).transpose(1, 2)
    if groups is not None:
        qi = [h for g in groups for h in range(g * gs, (g + 1) * gs)]
        q = q[:, qi]
        k = k[:, list(groups)].repeat_interleave(gs, dim=1)
    else:
        k = k.repeat_interleave(gs, dim=1)
    pos = torch.arange(T, device=z.device).unsqueeze(0).expand(B, T)
    cos, sin = mod.model.rotary_emb(k.detach(), pos)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    sc = torch.matmul(apply_rotary(q, cos, sin).float(), apply_rotary(k, cos, sin).float().transpose(-2, -1)) / math.sqrt(hd)
    causal = torch.triu(torch.full((T, T), -1e9, device=z.device), diagonal=1)[None, None]
    pad_k = (1.0 - am[:, None, None, :].float()) * (-1e9)
    return sc + causal + pad_k


def group_probs(mod, layer, z, am, groups=None):
    return F.softmax(group_scores(mod, layer, z, am, groups), dim=-1)


# ------------------------------------------------------------------------------------------------ objective
def bos_nonsink_kl_and_fisher(sc, pT, am_d):
    """Left-padding-safe routing KL (verbatim math of exp_gn5_bosfix_probe.py).
    sc: student scores (B,H,T,T); pT: teacher probs (B,H,T,T); am_d: (B,T) attention mask.
    Returns (weighted (KL_full + KL_nonsink), weights (B,H,T), bos_mask (B,1,1,T))."""
    B, H, T, _ = sc.shape
    bos_idx = am_d.argmax(dim=1)                                   # first valid (non-pad) token per row
    ar_b = torch.arange(B, device=sc.device)
    p_bos = pT[ar_b, :, :, bos_idx]                                # (B, H, T)
    pos_grid = torch.arange(T, device=sc.device)[None, :]
    vm_q = am_d.bool() & (pos_grid >= (bos_idx[:, None] + 2))      # valid queries >= 2 tokens past BOS
    wt = (1.0 - p_bos).clamp(min=0.05) * vm_q[:, None, :].float()
    kl_f = (pT * (pT.clamp_min(1e-9).log() - F.log_softmax(sc, dim=-1))).sum(-1)
    bos_mask = torch.zeros((B, 1, 1, T), dtype=torch.bool, device=sc.device)
    bos_mask[ar_b, 0, 0, bos_idx] = True
    pT_ns = pT.masked_fill(bos_mask, 0.0)
    pT_ns = pT_ns / pT_ns.sum(-1, keepdim=True).clamp(min=1e-6)
    sc_ns = sc.masked_fill(bos_mask, -1e9)
    kl_ns = (pT_ns * (pT_ns.clamp_min(1e-9).log() - F.log_softmax(sc_ns, dim=-1))).sum(-1)
    return ((kl_f + kl_ns) * wt).sum() / wt.sum().clamp(min=1.0), wt, bos_mask


class DenseDeltaWrap(nn.Module):
    """Exact ΔW = 0 wrapper (no random init) with an optional exact row mask."""

    def __init__(self, base: nn.Linear, row_mask: Optional[torch.Tensor] = None):
        super().__init__()
        self.base = base
        self.row_mask = row_mask
        self.delta = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.float32))

    def dw(self):
        return self.delta * self.row_mask if self.row_mask is not None else self.delta

    def forward(self, x):
        y = F.linear(x, self.base.weight, self.base.bias)
        return (y.float() + F.linear(x.float(), self.dw())).to(x.dtype)

    @torch.no_grad()
    def fold(self) -> nn.Linear:
        self.base.weight.add_(self.dw().to(self.base.weight.dtype))
        return self.base


@dataclass
class GNResult:
    model: nn.Module
    deltas: Dict[str, torch.Tensor]                 # fp32 CPU ΔW per parameter name (pre-fold, row-masked)
    history: List[Dict[str, float]] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)


def _teacher_cache(mT, att_batches, by_l, teacher_map, beta, shuffled_teacher: bool = False):
    devT = _dev(mT)
    src_layers = sorted({teacher_map.get((l, g), (l, g))[0] for l in by_l for g in by_l[l]})
    cache = []
    with torch.no_grad():
        for ids, am in att_batches:
            ids_d, am_d = ids.to(devT), am.to(devT)
            zT = get_layers_z(mT, ids_d, am_d, src_layers)
            B, T = am_d.shape
            if shuffled_teacher:
                causal = torch.triu(torch.ones((T, T), dtype=torch.bool, device=devT), diagonal=1)[None, None]
                invalid_k = (~am_d.bool())[:, None, None, :] | causal
            pt_b = {}
            for l, gl in by_l.items():
                parts = []
                for g in gl:
                    ls, gsrc = teacher_map.get((l, g), (l, g))
                    parts.append(group_probs(mT, ls, zT[ls], am_d, [gsrc]))
                p0 = torch.cat(parts, dim=1)
                if beta is not None:
                    p0 = p0.clamp_min(1e-9) ** beta
                    p0 = p0 / p0.sum(-1, keepdim=True).clamp_min(1e-9)
                if shuffled_teacher:
                    p0 = torch.roll(p0, shifts=1, dims=0).masked_fill(invalid_k, 0.0)
                    p0 = p0 / p0.sum(-1, keepdim=True).clamp_min(1e-9)
                pt_b[l] = p0.half().cpu()
            cache.append(pt_b)
    return cache


def compile_coupled_gn(
    mR, mT, att_batches: Sequence[Batch], ret_batches: Sequence[Batch], target_groups: Sequence[HeadSel],
    up_layers: Iterable[int] = range(10, 20), edit_qk: bool = True, edit_vo: bool = True, edit_mlp: bool = True,
    gn_steps: int = 5, cg_iters: int = 10, mu: float = 0.5, lam_kl: float = 4.0, heavy_ls: Sequence[int] = (17, 19),
    heavy_w: float = 3.0, self_sharp_beta: Optional[float] = None, teacher_map: Optional[Dict[HeadSel, HeadSel]] = None,
    shuffled_teacher: bool = False,
    lm_tries: int = 3, ls_tries: int = 6, mu_floor_frac: float = 0.25, fd_eps: float = 0.05,
    log: Optional[Callable[[str], None]] = print,
) -> GNResult:
    """Deterministic coupled GN. mR = recipient (never modified), mT = teacher (donor, or mR for SELF controls).
    target_groups: KV groups whose q/k rows are edited (row-masked); up_layers: layers whose v/o/down_proj are edited
    densely. Defaults reproduce exp_gn5_bosfix_probe.compile_coupled_gn_bosfix (GN5, cg10, mu .5, lam 4)."""
    teacher_map = dict(teacher_map or {})
    up_layers = list(up_layers)
    devR = _dev(mR)
    gR, gT = head_geometry(mR), head_geometry(mT)
    if gR != gT:
        raise ValueError(f"teacher/recipient head geometry differ: {gT} vs {gR}")
    n_h, n_kv, hd, gs = gR

    mc = copy.deepcopy(mR)
    for p in mc.parameters():
        p.requires_grad_(False)
    names = {id(m): n for n, m in mc.named_modules()}
    by_l: Dict[int, List[int]] = {}
    for l, g in target_groups:
        by_l.setdefault(l, []).append(g)
    tgt_ls = sorted(by_l)

    wrapped: List[Tuple[nn.Module, str, DenseDeltaWrap, str]] = []

    def _wrap(parent, attr, row_mask=None):
        base = getattr(parent, attr)
        w = DenseDeltaWrap(base, row_mask=row_mask)
        setattr(parent, attr, w)
        wrapped.append((parent, attr, w, names[id(base)] + ".weight"))

    if edit_qk:
        for l in tgt_ls:
            attn = mc.model.layers[l].self_attn
            qm = torch.zeros((n_h * hd, 1), device=devR)
            km = torch.zeros((n_kv * hd, 1), device=devR)
            for g in by_l[l]:
                qm[g * gs * hd:(g + 1) * gs * hd] = 1.0
                km[g * hd:(g + 1) * hd] = 1.0
            _wrap(attn, "q_proj", qm)
            _wrap(attn, "k_proj", km)
    for l in up_layers:
        attn, mlp = mc.model.layers[l].self_attn, mc.model.layers[l].mlp
        if edit_vo:
            _wrap(attn, "v_proj")
            _wrap(attn, "o_proj")
        if edit_mlp:
            _wrap(mlp, "down_proj")
    if not wrapped:
        raise ValueError("nothing to edit")
    params = [w.delta for _, _, w, _ in wrapped]

    pT_cache = _teacher_cache(mT, att_batches, by_l, teacher_map, self_sharp_beta, shuffled_teacher=shuffled_teacher)
    lw_of = {l: (heavy_w if l in heavy_ls else 1.0) for l in tgt_ls}
    w_sum = max(sum(lw_of.values()), 1.0)
    n_att, n_ret = max(len(att_batches), 1), max(len(ret_batches), 1)

    def get_att_scores(ids_d, am_d):
        z_box = {}
        with ExitStack() as stk:
            for l in tgt_ls:
                stk.callback(mc.model.layers[l].input_layernorm.register_forward_hook(
                    lambda _m, _i, o, li=l: z_box.__setitem__(li, o)).remove)
            mc(ids_d, attention_mask=am_d, use_cache=False)
        return {l: group_scores(mc, l, z_box[l], am_d, by_l[l]) for l in tgt_ls}

    def ret_logits(ids_d, am_d):
        return mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()

    def eval_lg(need_grad=True):
        if need_grad:
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
        tot_att, tot_kl = 0.0, 0.0
        for bi, (ids, am) in enumerate(att_batches):
            ids_d, am_d = ids.to(devR), am.to(devR)
            with torch.set_grad_enabled(need_grad):
                sc_map = get_att_scores(ids_d, am_d)
                att_l = 0.0
                for l in tgt_ls:
                    kl_l, _, _ = bos_nonsink_kl_and_fisher(sc_map[l], pT_cache[bi][l].to(devR).float(), am_d)
                    att_l = att_l + lw_of[l] * kl_l
                bl = (att_l / w_sum) / n_att
            tot_att += float(bl.detach().item())
            if need_grad:
                bl.backward()
        for ids, am in ret_batches:
            ids_d, am_d = ids.to(devR), am.to(devR)
            with torch.no_grad():
                lp_ref = F.log_softmax(mR(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
            with torch.set_grad_enabled(need_grad):
                lp_cur = F.log_softmax(ret_logits(ids_d, am_d), dim=-1)
                vm_t = am_d[:, :-1].bool() & am_d[:, 1:].bool()
                kl_b = (lp_ref.exp() * (lp_ref - lp_cur)).sum(-1)[vm_t].mean()
            tot_kl += float((kl_b / n_ret).detach().item())
            if need_grad:
                ((lam_kl * kl_b) / n_ret).backward()
        reg = 0.5 * mu * sum(float(w.dw().detach().pow(2).sum().item()) for _, _, w, _ in wrapped)
        g = None
        if need_grad:
            g = []
            for p, (_, _, w, _) in zip(params, wrapped):
                gp = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                if w.row_mask is not None:
                    gp.mul_(w.row_mask)
                gp.add_(mu * w.dw().detach())
                g.append(gp)
        return tot_att + lam_kl * tot_kl + reg, tot_att, tot_kl, g

    def ggn_vp(v_list, base_att, base_ret, cur_mu):
        v_norm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in v_list))
        if v_norm < 1e-12:
            return [torch.zeros_like(v) for v in v_list]
        eps = fd_eps / v_norm
        with torch.no_grad():
            for p, v in zip(params, v_list):
                p.add_(v, alpha=eps)
            pert_att = [get_att_scores(ids.to(devR), am.to(devR)) for ids, am in att_batches]
            pert_ret = [ret_logits(ids.to(devR), am.to(devR)) for ids, am in ret_batches]
            for p, v in zip(params, v_list):
                p.add_(v, alpha=-eps)
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        for bi, (ids, am) in enumerate(att_batches):
            ids_d, am_d = ids.to(devR), am.to(devR)
            sc_map = get_att_scores(ids_d, am_d)
            surr = 0.0
            for l in tgt_ls:
                with torch.no_grad():
                    pT = pT_cache[bi][l].to(devR).float()
                    _, wt, bos_mask = bos_nonsink_kl_and_fisher(base_att[bi][l], pT, am_d)
                    wt_n = wt / wt.sum().clamp(min=1.0)
                    dsc = (pert_att[bi][l] - base_att[bi][l]) / eps
                    pf = F.softmax(base_att[bi][l], dim=-1)
                    ff = pf * (dsc - (pf * dsc).sum(-1, keepdim=True))
                    pns = F.softmax(base_att[bi][l].masked_fill(bos_mask, -1e9), dim=-1)
                    dsc_ns = dsc.masked_fill(bos_mask, 0.0)
                    fns = (pns * (dsc_ns - (pns * dsc_ns).sum(-1, keepdim=True))).masked_fill(bos_mask, 0.0)
                    f_tot = (ff + fns) * wt_n[..., None]
                surr = surr + lw_of[l] * (f_tot.detach() * sc_map[l]).sum()
            ((surr / w_sum) / n_att).backward()
        for bi, (ids, am) in enumerate(ret_batches):
            ids_d, am_d = ids.to(devR), am.to(devR)
            vm_t = am_d[:, :-1].bool() & am_d[:, 1:].bool()
            lg = ret_logits(ids_d, am_d)
            with torch.no_grad():
                dlg = (pert_ret[bi] - base_ret[bi]) / eps
                p_cur = F.softmax(base_ret[bi], dim=-1)
                fl = p_cur * (dlg - (p_cur * dlg).sum(-1, keepdim=True))
                fl = fl * vm_t[..., None].float() / vm_t.float().sum().clamp(min=1.0)
            ((lam_kl / n_ret) * (fl.detach() * lg).sum()).backward()
        out = []
        for p, v, (_, _, w, _) in zip(params, v_list, wrapped):
            hv = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            if w.row_mask is not None:
                hv.mul_(w.row_mask)
            hv.add_(cur_mu * v)
            out.append(hv)
        return out

    history: List[Dict[str, float]] = []
    cur_mu = mu
    for k in range(gn_steps):
        loss0, att0, kl0, g = eval_lg(True)
        with torch.no_grad():
            base_att = [get_att_scores(ids.to(devR), am.to(devR)) for ids, am in att_batches]
            base_ret = [ret_logits(ids.to(devR), am.to(devR)) for ids, am in ret_batches]
        accepted, rec = False, {"step": k + 1, "loss0": loss0, "att0": att0, "kl0": kl0}
        for _lm in range(lm_tries):
            x = [torch.zeros_like(gi) for gi in g]
            r = [-gi.clone() for gi in g]
            p_cg = [ri.clone() for ri in r]
            rs_old = sum(float(ri.pow(2).sum().item()) for ri in r)
            for _ in range(cg_iters):
                if rs_old < 1e-10:
                    break
                Ap = ggn_vp(p_cg, base_att, base_ret, cur_mu)
                pAp = sum(float((pi * api).sum().item()) for pi, api in zip(p_cg, Ap))
                if pAp <= 1e-10:
                    break
                a = rs_old / pAp
                for xi, pi in zip(x, p_cg):
                    xi.add_(pi, alpha=a)
                for ri, api in zip(r, Ap):
                    ri.add_(api, alpha=-a)
                rs_new = sum(float(ri.pow(2).sum().item()) for ri in r)
                for pi, ri in zip(p_cg, r):
                    pi.mul_(rs_new / max(rs_old, 1e-12)).add_(ri)
                rs_old = rs_new
            if sum(float((gi * xi).sum().item()) for gi, xi in zip(g, x)) >= 0.0:
                cur_mu *= 4.0
                continue
            step = 1.0
            for _ls in range(ls_tries):
                with torch.no_grad():
                    for p, xi in zip(params, x):
                        p.add_(xi, alpha=step)
                loss1, att1, kl1, _ = eval_lg(False)
                if loss1 < loss0:
                    accepted = True
                    rec.update({"mu": cur_mu, "alpha": step, "loss1": loss1, "att1": att1, "kl1": kl1})
                    if log:
                        log(f"    [GN {k+1}/{gn_steps}] mu={cur_mu:.2f} a={step:.3f} | loss {loss0:.4f}->{loss1:.4f} "
                            f"(att {att0:.4f}->{att1:.4f}, retKL {kl0:.4f}->{kl1:.4f})")
                    if step == 1.0:
                        cur_mu = max(mu * mu_floor_frac, cur_mu * 0.5)
                    break
                with torch.no_grad():
                    for p, xi in zip(params, x):
                        p.add_(xi, alpha=-step)
                step *= 0.5
            if accepted:
                break
            cur_mu *= 4.0
        rec["accepted"] = accepted
        history.append(rec)
        del base_att, base_ret
        if not accepted:
            if log:
                log(f"    [GN {k+1}/{gn_steps}] line search stopped at loss={loss0:.4f}")
            break

    deltas = {name: w.dw().detach().float().cpu().clone() for _, _, w, name in wrapped}
    for parent, attr, w, _ in wrapped:
        setattr(parent, attr, w.fold())
    for p in mc.parameters():
        p.requires_grad_(False)
    free_cache(devR)
    cfg = dict(target_groups=list(map(tuple, target_groups)), up_layers=up_layers, edit_qk=edit_qk, edit_vo=edit_vo,
               edit_mlp=edit_mlp, gn_steps=gn_steps, cg_iters=cg_iters, mu=mu, lam_kl=lam_kl, heavy_ls=list(heavy_ls),
               heavy_w=heavy_w, self_sharp_beta=self_sharp_beta,
               teacher_map={f"{a}": list(b) for a, b in teacher_map.items()}, fd_eps=fd_eps)
    return GNResult(model=mc, deltas=deltas, history=history, config=cfg)


def compile_coupled_gn_bosfix(mR, mT, att_batches, ret_batches, target_groups, up_layers=range(10, 20), gn_steps=5,
                              cg_iters=10, mu=0.5, lam_kl=4.0, heavy_ls=(17, 19)):
    """Drop-in for exp_gn5_bosfix_probe.compile_coupled_gn_bosfix (returns the folded model only)."""
    return compile_coupled_gn(mR, mT, att_batches, ret_batches, target_groups, up_layers=up_layers, gn_steps=gn_steps,
                              cg_iters=cg_iters, mu=mu, lam_kl=lam_kl, heavy_ls=heavy_ls).model


# ------------------------------------------------------------------------------------------------ dose / KL matching
@torch.no_grad()
def materialize(mR, deltas: Dict[str, torch.Tensor], alpha: float = 1.0):
    """Copy of mR with W <- W + bf16(alpha * ΔW), the same rounding as DenseDeltaWrap.fold at alpha = 1.
    alpha == 0 returns an exact bit copy of mR."""
    mc = copy.deepcopy(mR)
    sd = dict(mc.named_parameters())
    if alpha != 0.0:
        for n, d in deltas.items():
            p = sd[n]
            p.copy_((p.float() + (alpha * d).to(p.dtype).float().to(p.device)).to(p.dtype))
    for p in mc.parameters():
        p.requires_grad_(False)
    return mc


def delta_budget(deltas: Dict[str, torch.Tensor]) -> Dict[str, float]:
    fro = math.sqrt(sum(float(d.double().pow(2).sum()) for d in deltas.values()))
    nnz = sum(int((d != 0).sum()) for d in deltas.values())
    return {"frobenius": fro, "nnz": nnz, "n_tensors": len(deltas)}


def alpha_sweep(mR, deltas, alphas: Sequence[float], metric_fn: Callable[[nn.Module], Any]) -> List[Tuple[float, Any]]:
    out = []
    for a in alphas:
        m = materialize(mR, deltas, a)
        out.append((float(a), metric_fn(m)))
        del m
        free_cache(_dev(mR))
    return out


def kl_matched_alpha(mR, deltas, kl_fn: Callable[[nn.Module], float], target_kl: float, alpha_hi: float = 1.0,
                     alpha_max: float = 8.0, iters: int = 14, rtol: float = 0.05,
                     strict: bool = False) -> Dict[str, Any]:
    """Bisection on the dose alpha so that kl_fn(materialize(alpha)) ~= target_kl (assumes KL increases with alpha).
    When strict=True, raises RuntimeError if target_kl is unreachable or the achieved KL exceeds rtol."""
    trace = []

    def f(a):
        m = materialize(mR, deltas, a)
        v = float(kl_fn(m))
        trace.append((a, v))
        return m, v

    m_hi, k_hi = f(alpha_hi)
    while k_hi < target_kl and alpha_hi < alpha_max:
        del m_hi
        alpha_hi = min(alpha_hi * 2.0, alpha_max)
        m_hi, k_hi = f(alpha_hi)
    if k_hi < target_kl:
        rel_err = abs(k_hi - target_kl) / max(target_kl, 1e-12)
        if strict:
            del m_hi
            raise RuntimeError(f"kl_matched_alpha: target_kl={target_kl:.6g} unreachable up to alpha_max={alpha_max} (got {k_hi:.6g})")
        return {"alpha": alpha_hi, "kl": k_hi, "model": m_hi, "reachable": False,
                "within_tol": False, "rel_err": rel_err, "trace": trace}
    lo, hi, best = 0.0, alpha_hi, (alpha_hi, k_hi, m_hi)
    for _ in range(iters):
        if abs(best[1] - target_kl) <= rtol * target_kl:
            break
        mid = 0.5 * (lo + hi)
        m_mid, k_mid = f(mid)
        if abs(k_mid - target_kl) < abs(best[1] - target_kl):
            best = (mid, k_mid, m_mid)
        else:
            del m_mid
        if k_mid < target_kl:
            lo = mid
        else:
            hi = mid
    rel_err = abs(best[1] - target_kl) / max(target_kl, 1e-12)
    within_tol = bool(rel_err <= rtol)
    if strict and not within_tol:
        del best
        raise RuntimeError(f"kl_matched_alpha: achieved rel_err={rel_err:.4f} > rtol={rtol:.4f} (target={target_kl:.6g})")
    return {"alpha": best[0], "kl": best[1], "model": best[2], "reachable": True,
            "within_tol": within_tol, "rel_err": rel_err, "trace": trace}
