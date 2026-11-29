#!/usr/bin/env python3
"""Phase B: Simultaneous +Head / +MLP Quiet-Lane Expansion with Per-Layer Residual-Drift Monitoring.

Builds a 100% VANILLA HuggingFace `Qwen3ForCausalLM` with:
  - +Head expansion: num_attention_heads 16 -> 20 (+4 Q heads), num_key_value_heads 8 -> 10 (+2 KV groups), head_dim=128
  - +MLP  expansion: intermediate_size 3072 -> 3328 (+256 SwiGLU neurons per layer)
  - ZERO gating, ZERO trigger switches, ZERO runtime hooks, ZERO AdamW/SGD!
  - ALL original Qwen3-0.6B weights [0:orig] stay 100% FROZEN and BYTE-IDENTICAL!
  - Exact 0.0 initial residual drift (appended o_proj & down_proj output columns start at exact 0.0;
    appended q/k/v and gate/up input rows initialized deterministically from generic-text low-variance /
    nullspace SVD directions so the quiet lane is organically quiet on generic text).
  - Exact 0.0 bit-exact rollback by pure tensor slicing (20Q/10KV, d_ff=3328 -> 16Q/8KV, d_ff=3072) AND
    offline reload parity via stock `AutoModelForCausalLM.from_pretrained(..., local_files_only=True)`.

Tests TWO regimes with full L0..L27 per-layer residual-drift monitoring (`drift_gen[l]`, `drift_task[l]`,
and selectivity `drift_task[l] / drift_gen[l]`):
  1. HOP2 Quiet-Lane Ablation (frozen base weights! `cal_64` varied demos, ZERO answer labels):
       - PB-HOP2-HEAD-ONLY    : ONLY appended +2 KV groups (+4 Q heads) across L8..L19 trainable
       - PB-HOP2-MLP-ONLY     : ONLY appended +256 MLP quiet-lane neurons across L8..L19 trainable
       - PB-HOP2-SIMULTANEOUS : BOTH appended +Head AND +MLP quiet lanes across L8..L19 simultaneously!
  2. Caesar +3 Late-Layer Quiet-Lane (frozen base weights! L20..L27 +Head/+MLP, donor-logit KL supervision on
     discovery shifts +2/+4 -> held-out shift +3 evaluation! Tests whether quiet-lane expansion solves the
     late-MLP KL-explosion wall where in-place dense replacement gave CodeKL=0.33-1.02!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import sysconfig
import tempfile
import time
from contextlib import ExitStack
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402

BRIDGE7: List[Tuple[int, int]] = [(11, 1), (16, 2), (17, 4), (17, 7), (18, 3), (18, 7), (19, 2)]


def build_quiet_lane_model(mR: Qwen3ForCausalLM, add_kv: int = 2, add_mlp: int = 256,
                           z_gen_by_layer: Optional[Dict[int, torch.Tensor]] = None,
                           post_z_gen_by_layer: Optional[Dict[int, torch.Tensor]] = None,
                           active_layers: Sequence[int] = range(8, 28),
                           init_scale_head: float = 0.50, init_scale_mlp: float = 1.00) -> Qwen3ForCausalLM:
    """Construct a stock Qwen3ForCausalLM with +add_kv KV groups (+2*add_kv Q heads) and +add_mlp MLP neurons.
    Original [0:orig] slices copy mR bit-for-bit; appended output projections (o_proj cols, down_proj cols)
    are initialized to EXACT 0.0 -> exact 0.0 initial logit and per-layer residual drift!
    Appended input rows (q/k/v, gate/up) are initialized deterministically from the bottom singular vectors
    (lowest-variance subspace) of generic Q_T=0 layer inputs so they are organically quiet on generic text."""
    dev = next(mR.parameters()).device
    cfg0 = mR.config
    cfg1 = copy.deepcopy(cfg0)
    n_rep = cfg0.num_attention_heads // cfg0.num_key_value_heads
    hd = getattr(cfg0, "head_dim", cfg0.hidden_size // cfg0.num_attention_heads)
    cfg1.num_key_value_heads = cfg0.num_key_value_heads + add_kv
    cfg1.num_attention_heads = cfg0.num_attention_heads + n_rep * add_kv
    cfg1.intermediate_size = cfg0.intermediate_size + add_mlp

    m1 = Qwen3ForCausalLM(cfg1).eval()
    with torch.no_grad():
        for p in m1.parameters():
            p.data = p.data.to(dtype=torch.bfloat16)
            p.requires_grad_(False)
        sd0, sd1 = mR.state_dict(), m1.state_dict()
        for k, v0 in sd0.items():
            v1 = sd1[k]
            v1.zero_()
            sl = tuple(slice(0, s) for s in v0.shape)
            v1[sl].copy_(v0.cpu())

        # Deterministic nullspace / low-variance SVD initialization for appended input rows on active layers
        q0 = cfg0.num_attention_heads * hd
        k0 = cfg0.num_key_value_heads * hd
        f0 = cfg0.intermediate_size
        dq = n_rep * add_kv * hd
        dk = add_kv * hd
        act_set = set(active_layers)
        for l in sorted(act_set):
            # Attention input low-variance subspace
            if z_gen_by_layer is not None and l in z_gen_by_layer and add_kv > 0:
                Z = z_gen_by_layer[l].float()  # [N_tok, d]
                _, _, Vh = torch.linalg.svd(Z, full_matrices=True)
                # Bottom singular vectors (smallest variance on generic text!)
                V_quiet = Vh[-max(dq, dk):].flip(0)  # [M, d]
                attn = m1.model.layers[l].self_attn
                # Normalize rows to match RMS scale of stock weights * init_scale
                attn.q_proj.weight[q0:q0 + dq].copy_((V_quiet[:dq] * init_scale_head).to(torch.bfloat16))
                attn.k_proj.weight[k0:k0 + dk].copy_((V_quiet[:dk] * init_scale_head).to(torch.bfloat16))
                attn.v_proj.weight[k0:k0 + dk].copy_((V_quiet[:dk] * init_scale_head).to(torch.bfloat16))
            # MLP input low-variance subspace (SwiGLU is quadratic in init_scale -> use init_scale_mlp=0.35 so
            # SiLU(g)*u has O(0.1) non-zero activation while down_proj[:, f0:]=0 keeps exact 0.0 initial drift!)
            if post_z_gen_by_layer is not None and l in post_z_gen_by_layer and add_mlp > 0:
                Zm = post_z_gen_by_layer[l].float()
                _, _, Vhm = torch.linalg.svd(Zm, full_matrices=True)
                Vm_quiet = Vhm[-add_mlp:].flip(0)
                mlp = m1.model.layers[l].mlp
                mlp.gate_proj.weight[f0:f0 + add_mlp].copy_((Vm_quiet * init_scale_mlp).to(torch.bfloat16))
                mlp.up_proj.weight[f0:f0 + add_mlp].copy_((Vm_quiet * init_scale_mlp).to(torch.bfloat16))
                # down_proj[:, f0:] remains EXACT 0.0!
    return m1.to(dev).eval()


@torch.no_grad()
def collect_generic_layer_inputs(mR, batches, layers, max_tokens=1024):
    """Collect post-input_layernorm & post-attention_layernorm generic states for deterministic quiet-lane SVD init."""
    dev = next(mR.parameters()).device
    z_attn: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    z_mlp: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    with ExitStack() as stk:
        for l in layers:
            stk.callback(mR.model.layers[l].input_layernorm.register_forward_hook(
                lambda _m, _i, o, li=l: z_attn[li].append(o.detach().float().cpu().reshape(-1, o.shape[-1]))).remove)
            stk.callback(mR.model.layers[l].post_attention_layernorm.register_forward_hook(
                lambda _m, _i, o, li=l: z_mlp[li].append(o.detach().float().cpu().reshape(-1, o.shape[-1]))).remove)
        for ids, am in batches:
            mR(ids.to(dev), attention_mask=am.to(dev), use_cache=False)
    out_a = {l: torch.cat(z_attn[l], dim=0)[:max_tokens] for l in layers}
    out_m = {l: torch.cat(z_mlp[l], dim=0)[:max_tokens] for l in layers}
    return out_a, out_m


@torch.no_grad()
def monitor_residual_drift(mod, mR, gen_batches, task_batches) -> Dict[str, Any]:
    """Measure per-layer relative residual drift ||h_l(mod) - h_l(mR)||_F / ||h_l(mR)||_F across all 28 layers
    on generic Q_T=0 text vs. target task prompts, plus selectivity ratio drift_task / drift_gen."""
    dev = next(mR.parameters()).device
    n_layers = mR.config.num_hidden_layers

    def run_stream(batches):
        num = np.zeros(n_layers, dtype=np.float64)
        den = np.zeros(n_layers, dtype=np.float64)
        max_abs = np.zeros(n_layers, dtype=np.float64)
        for ids, am in batches:
            ids_d, am_d = ids.to(dev), am.to(dev)
            hR, hM = {}, {}
            with ExitStack() as stk:
                for l in range(n_layers):
                    stk.callback(mR.model.layers[l].register_forward_hook(
                        lambda _m, _i, o, li=l: hR.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach().float())).remove)
                    stk.callback(mod.model.layers[l].register_forward_hook(
                        lambda _m, _i, o, li=l: hM.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach().float())).remove)
                mR(ids_d, attention_mask=am_d, use_cache=False)
                mod(ids_d, attention_mask=am_d, use_cache=False)
            vm = am_d.bool().unsqueeze(-1)
            for l in range(n_layers):
                diff = (hM[l] - hR[l]) * vm
                ref = hR[l] * vm
                num[l] += float(diff.pow(2).sum().item())
                den[l] += float(ref.pow(2).sum().item())
                max_abs[l] = max(max_abs[l], float(diff.abs().max().item()))
        rel = [float(math.sqrt(num[l] / max(den[l], 1e-12))) for l in range(n_layers)]
        return rel, [float(x) for x in max_abs]

    gen_rel, gen_max = run_stream(gen_batches)
    task_rel, task_max = run_stream(task_batches)
    sel = [float(t / max(g, 1e-8)) if t > 0 else 0.0 for t, g in zip(task_rel, gen_rel)]
    return {
        "drift_gen_rel": gen_rel, "drift_task_rel": task_rel, "selectivity_task_over_gen": sel,
        "drift_gen_max": gen_max, "drift_task_max": task_max,
        "max_gen_rel": float(max(gen_rel)), "max_task_rel": float(max(task_rel)),
        "final_layer_gen_rel": gen_rel[-1], "final_layer_task_rel": task_rel[-1],
        "final_layer_selectivity": sel[-1],
    }


class MaskedDeltaWrap(nn.Module):
    """Exact ΔW = 0 wrapper supporting BOTH row_mask (out_features, 1) and col_mask (1, in_features)
    so original [0:orig] base weights remain 100% FROZEN and BYTE-IDENTICAL."""
    def __init__(self, base: nn.Linear, row_mask: Optional[torch.Tensor] = None, col_mask: Optional[torch.Tensor] = None):
        super().__init__()
        self.base = base
        self.row_mask = row_mask
        self.col_mask = col_mask
        self.delta = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.float32))

    def dw(self):
        d = self.delta
        if self.row_mask is not None: d = d * self.row_mask
        if self.col_mask is not None: d = d * self.col_mask
        return d

    def forward(self, x):
        y = F.linear(x, self.base.weight, self.base.bias)
        return (y.float() + F.linear(x.float(), self.dw())).to(x.dtype)

    @torch.no_grad()
    def fold(self) -> nn.Linear:
        self.base.weight.add_(self.dw().to(self.base.weight.dtype))
        return self.base


def compile_quiet_lane_gn(
    m_exp: Qwen3ForCausalLM, mR: Qwen3ForCausalLM, mD: Qwen3ForCausalLM,
    att_batches, ret_batches, target_groups: Sequence[Tuple[int, int]],
    active_layers: Sequence[int], edit_head_lane: bool = True, edit_mlp_lane: bool = True,
    gn_steps: int = 7, cg_iters: int = 10, mu: float = 0.25, lam_kl: float = 2.0,
    heavy_ls: Sequence[int] = (17, 19), objective: str = "attention",
    logit_batches=None, log=print,
):
    """Deterministic coupled damped Gauss-Newton STRICTLY on the appended quiet-lane slices!
    ALL original [0:orig] Qwen3-0.6B weights remain 100% FROZEN and BIT-IDENTICAL.
    Supports objective='attention' (HOP2, zero query answer labels) OR objective='donor_logit_kl' (Caesar)."""
    dev = next(mR.parameters()).device
    mc = copy.deepcopy(m_exp)
    for p in mc.parameters(): p.requires_grad_(False)
    cfg0, cfg1 = mR.config, m_exp.config
    n_rep = cfg0.num_attention_heads // cfg0.num_key_value_heads
    hd = getattr(cfg0, "head_dim", cfg0.hidden_size // cfg0.num_attention_heads)
    q0, q1 = cfg0.num_attention_heads * hd, cfg1.num_attention_heads * hd
    k0, k1 = cfg0.num_key_value_heads * hd, cfg1.num_key_value_heads * hd
    f0, f1 = cfg0.intermediate_size, cfg1.intermediate_size

    wrapped, params = [], []
    def _wrap(parent, attr, rm=None, cm=None):
        base = getattr(parent, attr)
        w = MaskedDeltaWrap(base, row_mask=rm, col_mask=cm)
        setattr(parent, attr, w)
        wrapped.append((parent, attr, w))
        params.append(w.delta)

    for l in active_layers:
        attn, mlp = mc.model.layers[l].self_attn, mc.model.layers[l].mlp
        if edit_head_lane and q1 > q0:
            rm_q = torch.zeros((q1, 1), device=dev); rm_q[q0:] = 1.0
            rm_k = torch.zeros((k1, 1), device=dev); rm_k[k0:] = 1.0
            cm_o = torch.zeros((1, q1), device=dev); cm_o[:, q0:] = 1.0
            _wrap(attn, "q_proj", rm=rm_q)
            _wrap(attn, "k_proj", rm=rm_k)
            _wrap(attn, "v_proj", rm=rm_k)
            _wrap(attn, "o_proj", cm=cm_o)
        if edit_mlp_lane and f1 > f0:
            rm_m = torch.zeros((f1, 1), device=dev); rm_m[f0:] = 1.0
            cm_d = torch.zeros((1, f1), device=dev); cm_d[:, f0:] = 1.0
            _wrap(mlp, "gate_proj", rm=rm_m)
            _wrap(mlp, "up_proj", rm=rm_m)
            _wrap(mlp, "down_proj", cm=cm_d)
    assert wrapped, "nothing to edit in quiet lane"

    by_l: Dict[int, List[int]] = {}
    for l, g in target_groups: by_l.setdefault(l, []).append(g)
    tgt_ls = sorted(by_l)

    if objective == "attention":
        pT_cache = GN._teacher_cache(mD, att_batches, by_l, {}, None)
        lw_of = {l: (3.0 if l in heavy_ls else 1.0) for l in tgt_ls}
        w_sum = max(sum(lw_of.values()), 1.0)
        n_att = max(len(att_batches), 1)
    else:
        # donor_logit_kl on last token position (e.g., Caesar transfer without hard labels — donor distribution KL!)
        pD_log_cache = []
        with torch.no_grad():
            for ids, am in logit_batches:
                lgD = mD(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, -1, :].float()
                pD_log_cache.append(F.softmax(lgD, dim=-1).cpu())
        n_att = max(len(logit_batches), 1)
    n_ret = max(len(ret_batches), 1)

    def get_att_scores(ids_d, am_d):
        z_box = {}
        with ExitStack() as stk:
            for l in tgt_ls:
                stk.callback(mc.model.layers[l].input_layernorm.register_forward_hook(
                    lambda _m, _i, o, li=l: z_box.__setitem__(li, o)).remove)
            mc(ids_d, attention_mask=am_d, use_cache=False)
        return {l: GN.group_scores(mc, l, z_box[l], am_d, by_l[l]) for l in tgt_ls}

    def eval_lg(need_grad=True):
        if need_grad:
            for p in params:
                if p.grad is not None: p.grad.zero_()
        tot_task, tot_kl = 0.0, 0.0
        if objective == "attention":
            for bi, (ids, am) in enumerate(att_batches):
                ids_d, am_d = ids.to(dev), am.to(dev)
                with torch.set_grad_enabled(need_grad):
                    sc_map = get_att_scores(ids_d, am_d)
                    att_l = sum(lw_of[l] * GN.bos_nonsink_kl_and_fisher(sc_map[l], pT_cache[bi][l].to(dev).float(), am_d)[0] for l in tgt_ls)
                    bl = (att_l / w_sum) / n_att
                tot_task += float(bl.detach().item())
                if need_grad: bl.backward()
        else:
            for bi, (ids, am) in enumerate(logit_batches):
                ids_d, am_d = ids.to(dev), am.to(dev)
                pD = pD_log_cache[bi].to(dev)
                with torch.set_grad_enabled(need_grad):
                    lp = F.log_softmax(mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float(), dim=-1)
                    kl_l = (pD * (pD.clamp_min(1e-9).log() - lp)).sum(-1).mean() / n_att
                tot_task += float(kl_l.detach().item())
                if need_grad: kl_l.backward()
        for ids, am in ret_batches:
            ids_d, am_d = ids.to(dev), am.to(dev)
            with torch.no_grad():
                lp_ref = F.log_softmax(mR(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
            with torch.set_grad_enabled(need_grad):
                lp_cur = F.log_softmax(mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
                vm_t = am_d[:, :-1].bool() & am_d[:, 1:].bool()
                kl_b = (lp_ref.exp() * (lp_ref - lp_cur)).sum(-1)[vm_t].mean()
            tot_kl += float((kl_b / n_ret).detach().item())
            if need_grad: ((lam_kl * kl_b) / n_ret).backward()
        reg = 0.5 * mu * sum(float(w.dw().detach().pow(2).sum().item()) for _, _, w in wrapped)
        g = None
        if need_grad:
            g = []
            for p, (_, _, w) in zip(params, wrapped):
                gp = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                if w.row_mask is not None: gp.mul_(w.row_mask)
                if w.col_mask is not None: gp.mul_(w.col_mask)
                gp.add_(mu * w.dw().detach())
                g.append(gp)
        return tot_task + lam_kl * tot_kl + reg, tot_task, tot_kl, g

    def ggn_vp(v_list, base_task, base_ret, cur_mu):
        v_norm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in v_list))
        if v_norm < 1e-12: return [torch.zeros_like(v) for v in v_list]
        eps = 0.05 / v_norm
        with torch.no_grad():
            for p, v in zip(params, v_list): p.add_(v, alpha=eps)
            if objective == "attention":
                pert_task = [get_att_scores(ids.to(dev), am.to(dev)) for ids, am in att_batches]
            else:
                pert_task = [mc(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, -1, :].float() for ids, am in logit_batches]
            pert_ret = [mc(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float() for ids, am in ret_batches]
            for p, v in zip(params, v_list): p.add_(v, alpha=-eps)
        for p in params:
            if p.grad is not None: p.grad.zero_()
        if objective == "attention":
            for bi, (ids, am) in enumerate(att_batches):
                ids_d, am_d = ids.to(dev), am.to(dev)
                sc_map = get_att_scores(ids_d, am_d)
                surr = 0.0
                for l in tgt_ls:
                    with torch.no_grad():
                        pT = pT_cache[bi][l].to(dev).float()
                        _, wt, bos_mask = GN.bos_nonsink_kl_and_fisher(base_task[bi][l], pT, am_d)
                        wt_n = wt / wt.sum().clamp(min=1.0)
                        dsc = (pert_task[bi][l] - base_task[bi][l]) / eps
                        pf = F.softmax(base_task[bi][l], dim=-1)
                        ff = pf * (dsc - (pf * dsc).sum(-1, keepdim=True))
                        pns = F.softmax(base_task[bi][l].masked_fill(bos_mask, -1e9), dim=-1)
                        dsc_ns = dsc.masked_fill(bos_mask, 0.0)
                        fns = (pns * (dsc_ns - (pns * dsc_ns).sum(-1, keepdim=True))).masked_fill(bos_mask, 0.0)
                        f_tot = (ff + fns) * wt_n[..., None]
                    surr = surr + lw_of[l] * (f_tot.detach() * sc_map[l]).sum()
                ((surr / w_sum) / n_att).backward()
        else:
            for bi, (ids, am) in enumerate(logit_batches):
                ids_d, am_d = ids.to(dev), am.to(dev)
                lg = mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
                with torch.no_grad():
                    dlg = (pert_task[bi] - base_task[bi]) / eps
                    pc = F.softmax(base_task[bi], dim=-1)
                    fl = pc * (dlg - (pc * dlg).sum(-1, keepdim=True)) / lg.shape[0]
                ((fl.detach() * lg).sum() / n_att).backward()
        for bi, (ids, am) in enumerate(ret_batches):
            ids_d, am_d = ids.to(dev), am.to(dev)
            vm_t = am_d[:, :-1].bool() & am_d[:, 1:].bool()
            lg = mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
            with torch.no_grad():
                dlg = (pert_ret[bi] - base_ret[bi]) / eps
                pc = F.softmax(base_ret[bi], dim=-1)
                fl = pc * (dlg - (pc * dlg).sum(-1, keepdim=True))
                fl = fl * vm_t[..., None].float() / vm_t.float().sum().clamp(min=1.0)
            ((lam_kl / n_ret) * (fl.detach() * lg).sum()).backward()
        out = []
        for p, v, (_, _, w) in zip(params, v_list, wrapped):
            hv = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            if w.row_mask is not None: hv.mul_(w.row_mask)
            if w.col_mask is not None: hv.mul_(w.col_mask)
            hv.add_(cur_mu * v)
            out.append(hv)
        return out

    hist = []
    cur_mu = mu
    for k in range(gn_steps):
        loss0, t0_l, kl0, g = eval_lg(True)
        with torch.no_grad():
            if objective == "attention":
                base_task = [get_att_scores(ids.to(dev), am.to(dev)) for ids, am in att_batches]
            else:
                base_task = [mc(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, -1, :].float() for ids, am in logit_batches]
            base_ret = [mc(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float() for ids, am in ret_batches]
        accepted = False
        for _lm in range(3):
            x = [torch.zeros_like(gi) for gi in g]
            r = [-gi.clone() for gi in g]
            pc = [ri.clone() for ri in r]
            rs_old = sum(float(ri.pow(2).sum().item()) for ri in r)
            for _ in range(cg_iters):
                if rs_old < 1e-10: break
                Ap = ggn_vp(pc, base_task, base_ret, cur_mu)
                pAp = sum(float((pi * api).sum().item()) for pi, api in zip(pc, Ap))
                if pAp <= 1e-10: break
                a = rs_old / pAp
                for xi, pi in zip(x, pc): xi.add_(pi, alpha=a)
                for ri, api in zip(r, Ap): ri.add_(api, alpha=-a)
                rs_new = sum(float(ri.pow(2).sum().item()) for ri in r)
                for pi, ri in zip(pc, r): pi.mul_(rs_new / max(rs_old, 1e-12)).add_(ri)
                rs_old = rs_new
            if sum(float((gi * xi).sum().item()) for gi, xi in zip(g, x)) >= 0.0:
                cur_mu *= 4.0; continue
            step = 1.0
            for _ls in range(6):
                with torch.no_grad():
                    for p, xi in zip(params, x): p.add_(xi, alpha=step)
                loss1, t1_l, kl1, _ = eval_lg(False)
                if loss1 < loss0:
                    accepted = True
                    log(f"    [QL-GN {k+1}/{gn_steps}] mu={cur_mu:.3f} a={step:.3f} | loss {loss0:.4f}->{loss1:.4f} "
                        f"(task {t0_l:.4f}->{t1_l:.4f}, retKL {kl0:.4f}->{kl1:.4f})")
                    hist.append(dict(step=k + 1, mu=cur_mu, alpha=step, loss0=loss0, loss1=loss1, task0=t0_l, task1=t1_l, kl0=kl0, kl1=kl1))
                    if step == 1.0: cur_mu = max(mu * 0.25, cur_mu * 0.5)
                    break
                with torch.no_grad():
                    for p, xi in zip(params, x): p.add_(xi, alpha=-step)
                step *= 0.5
            if accepted: break
            cur_mu *= 4.0
        del base_task, base_ret
        if not accepted: break

    for parent, attr, w in wrapped:
        setattr(parent, attr, w.fold())
    for p in mc.parameters(): p.requires_grad_(False)
    GN.free_cache(dev)
    return mc, hist


@torch.no_grad()
def verify_quiet_lane_slicing_and_reload(mod: Qwen3ForCausalLM, mR: Qwen3ForCausalLM, tok, ck_dir: str) -> Dict[str, Any]:
    """Verify: (1) ALL original [0:orig] base weight slices are 100% BIT-IDENTICAL to stock Qwen3-0.6B,
    (2) vanilla offline AutoModelForCausalLM reload has 0.0 logit diff & 0 hooks, and
    (3) slicing back to 16Q/8KV, d_ff=3072 yields bit-exact 0.0 rollback!"""
    dev = next(mR.parameters()).device
    sd0, sd1 = mR.state_dict(), mod.state_dict()
    base_exact = True
    n_base_tensors = 0
    for k, v0 in sd0.items():
        sl = tuple(slice(0, s) for s in v0.shape)
        if not torch.equal(sd1[k][sl].cpu(), v0.cpu()):
            base_exact = False
        n_base_tensors += 1
    if os.path.isdir(ck_dir): shutil.rmtree(ck_dir)
    mod.save_pretrained(ck_dir, safe_serialization=True)
    tok.save_pretrained(ck_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    ids = tok("The quick brown fox jumped over the lazy dog.", return_tensors="pt")["input_ids"].to(dev)
    am = torch.ones_like(ids)
    reload_diff = float((reloaded(ids, attention_mask=am).logits.float() - mod(ids, attention_mask=am).logits.float()).abs().max().item())
    # Pure tensor-slice rollback back to stock config
    sliced = Qwen3ForCausalLM(copy.deepcopy(mR.config)).eval()
    for p in sliced.parameters(): p.data = p.data.to(torch.bfloat16)
    sdr, sds = reloaded.state_dict(), sliced.state_dict()
    for k, v in sds.items():
        sl = tuple(slice(0, s) for s in v.shape)
        v.copy_(sdr[k][sl].cpu())
    sliced = sliced.to(dev).eval()
    rb_bits = H.max_bit_diff(sliced, mR)["max_bit_diff"]
    rb_logits = float((sliced(ids, attention_mask=am).logits.float() - mR(ids, attention_mask=am).logits.float()).abs().max().item())
    rep = {
        "reload_class": type(reloaded).__name__,
        "reload_hooks": H.count_hooks(reloaded)["total"],
        "base_weights_100pct_bit_identical": base_exact,
        "n_base_tensors_checked": n_base_tensors,
        "reload_max_logit_diff": reload_diff,
        "slice_rollback_max_bit_diff": rb_bits,
        "slice_rollback_max_logit_diff": rb_logits,
        "all_pass": bool(type(reloaded) is Qwen3ForCausalLM and H.count_hooks(reloaded)["total"] == 0
                         and base_exact and reload_diff == 0.0 and rb_bits == 0 and rb_logits == 0.0),
    }
    del reloaded, sliced; GN.free_cache(dev)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-qt0-jsonl", default="/content/work/qt0_wiki_corpus.jsonl")
    ap.add_argument("--out-dir", default="/content/work/phaseB_out")
    ap.add_argument("--n-eval", type=int, default=128)
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--gn-steps", type=int, default=7)
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== PHASE B: SIMULTANEOUS +HEAD (+{args.add_kv}KV) / +MLP (+{args.add_mlp}) QUIET-LANE EXPANSION (DEV={dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters(): p.requires_grad_(False)

    # Generic strict Q_T=0 texts (disjoint from val)
    from experiments.phaseA_donor_mined_qt0 import load_strict_qt0_pools
    _, ret_txt, km_txt, val_code, val_prose = load_strict_qt0_pools(args.extra_qt0_jsonl)
    tok.padding_side = "right"
    ret_b = GN.make_batches(tok(ret_txt, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    gen_drift_b = GN.make_batches(tok([x["text"] for x in val_code[:16]] + [x["text"] for x in val_prose[:16]],
                                      return_tensors="pt", padding=True, truncation=True, max_length=128), 8)

    # Discovery eval splits ONLY (never touches sealed_suite_v1!)
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(args.n_eval, 10, 2, 80001)
    p9, t9, v9, _, _ = H.make_hop2_sealed(args.n_eval, 9, 5, 80002)
    p1, t1, v1, _, _ = H.make_hop2_sealed(args.n_eval, 10, 2, 80003, one_hop=True)
    disc_hop = {
        "HOP2_10KV_SEALED": H._hop_items("PB10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items("PBF", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items("PB9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items("PB1", p1, t1, v1),
    }
    tok.padding_side = "left"
    p_cal64, _, _, _, _ = H.make_hop2_sealed(64, 10, 2, 70001)
    p_1hg16, _, _, _, _ = H.make_hop2_sealed(16, 10, 2, 70002, one_hop=True)
    cal_b = GN.make_batches(tok(p_cal64, return_tensors="pt", padding=True), 8)
    hg_b = GN.make_batches(tok(p_1hg16, return_tensors="pt", padding=True), 8)
    hop_drift_b = GN.make_batches(tok(p10[:16], return_tensors="pt", padding=True), 8)

    # Caesar calibration (shifts +2 and +4 ONLY) -> held-out shift +3 evaluation!
    cp2, _ = H.make_caesar_discovery(2); cp4, _ = H.make_caesar_discovery(4)
    cp3, ct3 = H.make_caesar_discovery(3)
    caesar_cal_b = GN.make_batches(tok(cp2 + cp4, return_tensors="pt", padding=True), 8)
    caesar_eval_items = [{"id": f"C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp3, ct3))]
    caesar_drift_b = GN.make_batches(tok(cp3[:16], return_tensors="pt", padding=True), 8)

    # Collect generic layer inputs for deterministic nullspace quiet-lane initialization
    z_a, z_m = collect_generic_layer_inputs(mR, ret_b, list(range(8, 28)))
    m_init = build_quiet_lane_model(mR, add_kv=args.add_kv, add_mlp=args.add_mlp,
                                    z_gen_by_layer=z_a, post_z_gen_by_layer=z_m, active_layers=range(8, 28))
    init_drift = monitor_residual_drift(m_init, mR, gen_drift_b[:2], hop_drift_b[:2])
    print(f"[init quiet-lane] max_gen_rel={init_drift['max_gen_rel']:.2e} max_task_rel={init_drift['max_task_rel']:.2e} (must be 0.0!)", flush=True)

    rec = {"mode": "PHASE_B_QUIET_LANE_EXPANSION", "add_kv": args.add_kv, "add_mlp": args.add_mlp,
           "init_max_gen_rel": init_drift["max_gen_rel"], "arms": {}}

    def eval_b(tag, mod, drift_task_b):
        t0 = time.time()
        P = H.evaluate_arm(mod, tok, disc_hop, ref_mod=None, bs=32,
                           splits=["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"])
        cae = H.eval_caesar_items(mod, tok, caesar_eval_items, bs=32)
        rc = H.eval_retention_pair(mod, mR, tok, val_code, bs=16)
        rp = H.eval_retention_pair(mod, mR, tok, val_prose, bs=16)
        dr = monitor_residual_drift(mod, mR, gen_drift_b, drift_task_b)
        acc = {
            "10KV": float(P["HOP2_10KV_SEALED"]["correct"].mean()),
            "Flip": float(P["HOP2_EDGE_FLIP_SEALED"]["correct"].mean()),
            "Both": float(P["HOP2_PAIRED_BOTH"]["correct"].mean()),
            "9KV5s": float(P["HOP2_9KV_5s_SEALED"]["correct"].mean()),
            "1Hop": float(P["HOP1_RETENTION_SEALED"]["correct"].mean()),
            "Caesar3": float(cae["correct"].mean()),
        }
        met = {
            "acc": acc,
            "code_kl": rc["kl_mean"], "code_p99": rc["kl_p99"], "code_ppl": rc["ppl_ratio"],
            "prose_kl": rp["kl_mean"], "prose_p99": rp["kl_p99"], "prose_ppl": rp["ppl_ratio"],
            "residual_drift": dr, "sec": round(time.time() - t0, 1),
        }
        print(f"  [{tag:22s}] 10KV={acc['10KV']:.3f} Flip={acc['Flip']:.3f} Both={acc['Both']:.3f} "
              f"9KV5s={acc['9KV5s']:.3f} 1Hop={acc['1Hop']:.3f} Caes3={acc['Caesar3']:.3f} | "
              f"CodeKL={met['code_kl']:.4f}(PPL={met['code_ppl']:.4f}x) ProseKL={met['prose_kl']:.4f}(PPL={met['prose_ppl']:.4f}x) | "
              f"drift_L27(gen={dr['final_layer_gen_rel']:.4f}, task={dr['final_layer_task_rel']:.4f}, sel={dr['final_layer_selectivity']:.2f}x)",
              flush=True)
        rec["arms"][tag] = met
        with open(os.path.join(args.out_dir, "phaseB_results.json"), "w") as f:
            json.dump(rec, f, indent=2)
        return met

    eval_b("STOCK", mR, hop_drift_b)

    # 1. HOP2 Quiet-Lane Ablation: +Head only vs +MLP only vs Simultaneous +Head/+MLP (ALL base weights 100% FROZEN!)
    for tag, eh, em in [
        ("PB-HOP2-HEAD-ONLY", True, False),
        ("PB-HOP2-MLP-ONLY", False, True),
        ("PB-HOP2-SIMULTANEOUS", True, True),
    ]:
        print(f"\n--- Compiling {tag} (base 100% FROZEN, +Head={eh}, +MLP={em}, L8..L19) ---", flush=True)
        mod, hist = compile_quiet_lane_gn(m_init, mR, mD, cal_b, ret_b + hg_b, BRIDGE7,
                                          active_layers=range(8, 20), edit_head_lane=eh, edit_mlp_lane=em,
                                          gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.10, lam_kl=2.0,
                                          objective="attention")
        met = eval_b(tag, mod, hop_drift_b)
        met["gn_steps_done"] = len(hist)
        if tag == "PB-HOP2-SIMULTANEOUS":
            vrep = verify_quiet_lane_slicing_and_reload(mod, mR, tok, os.path.join(args.out_dir, "ckpt_pb_hop2_sim"))
            rec["hop2_simultaneous_verify"] = vrep
            print(f"  [PB-HOP2-SIMULTANEOUS verify] {vrep}", flush=True)
        del mod; GN.free_cache(torch.device(dev))

    # 2. Caesar +3 Late-Layer Quiet-Lane (L20..L27 +Head/+MLP, base weights 100% FROZEN, donor logit-KL on shifts +2/+4 -> eval +3!)
    print("\n--- Compiling PB-CAESAR-SIMULTANEOUS (base 100% FROZEN, L20..L27 +Head/+MLP, donor KL on shifts +2/+4 -> eval +3!) ---", flush=True)
    mod_c, hist_c = compile_quiet_lane_gn(m_init, mR, mD, [], ret_b, BRIDGE7,
                                          active_layers=range(20, 28), edit_head_lane=True, edit_mlp_lane=True,
                                          gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.05, lam_kl=2.0,
                                          objective="donor_logit_kl", logit_batches=caesar_cal_b)
    met_c = eval_b("PB-CAESAR-SIMULTANEOUS", mod_c, caesar_drift_b)
    met_c["gn_steps_done"] = len(hist_c)
    vrep_c = verify_quiet_lane_slicing_and_reload(mod_c, mR, tok, os.path.join(args.out_dir, "ckpt_pb_caesar_sim"))
    rec["caesar_simultaneous_verify"] = vrep_c
    print(f"  [PB-CAESAR-SIMULTANEOUS verify] {vrep_c}", flush=True)
    del mod_c; GN.free_cache(torch.device(dev))

    rec["total_sec"] = round(time.time() - t_all, 1)
    with open(os.path.join(args.out_dir, "phaseB_results.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print(f"\nPHASE B DONE in {rec['total_sec']}s -> {os.path.join(args.out_dir, 'phaseB_results.json')}", flush=True)


if __name__ == "__main__":
    main()
