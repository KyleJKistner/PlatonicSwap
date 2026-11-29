#!/usr/bin/env python3
"""lora_rank64.py — stock-shape rank-64 LoRA on gate/up/down (Phase F Exp F2, arm c).

Parameter budget: on Qwen3-0.6B (d=1024, d_ff=3072) a rank-r LoRA on one projection has r*(1024+3072) scalars, so
rank 64 on gate/up/down in 12 layers is 12*3*64*4096 = 9,437,184 = exactly the +256-unit MLP quiet lane
(12*3*256*1024). `lora_param_count` verifies this at runtime.

Objective: `LoRAProblem` subclasses `QuietLaneProblem` and INHERITS its `eval_loss_and_grad` / `_att_scores` /
`eval_folded_loss`, so the routing KL to the donor on BRIDGE7, the lambda-weighted forward-KL retention, batches and
FP32 eager graph are the GN v2 code paths. Only the parameterisation and the ridge differ:
  * forward:  y = W0 x + B (A x)    (scale 1, B = 0 at init -> exact stock function at init),
  * ridge:    0.5 * gamma * ||B A||_F^2   on the EFFECTIVE weight change (same gamma as the lane's 0.5*gamma*||delta||^2),
    added to the loss, the gradient and the folded-BF16 objective; AdamW weight decay must be 0.
`__init__` deliberately does not call `super().__init__` (that wraps appended quiet-lane slices); it mirrors the
parent's objective-setup block. The driver checks that the LoRA objective at init equals the lane objective at init.

Merging: `fold_lora(mR, factors, alpha)` adds alpha * B A to the stock weights (FP32 add, cast to the stock dtype) and
returns a stock-shape vanilla Qwen3ForCausalLM. Scoring always uses the merged model.

Never imported by `platonicswap/`.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from platonicswap import deterministic_gn as GN
from platonicswap import quiet_lane_gn as QGN

LORA_TARGETS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
_SHORT = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
_LONG = {v: k for k, v in _SHORT.items()}


class LoRALinear(nn.Module):
    """Frozen FP32 base + trainable B @ A (scale 1). A ~ U(-1/sqrt(in), 1/sqrt(in)) (PEFT's kaiming_uniform(a=sqrt 5)), B = 0."""

    def __init__(self, base: nn.Linear, rank: int, block_name: str, gen: torch.Generator):
        super().__init__()
        self.base = base
        self.block_name = block_name
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        bound = 1.0 / math.sqrt(in_f)
        a0 = (torch.rand((rank, in_f), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * bound
        self.A = nn.Parameter(a0.to(dev))
        self.B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        b_f = self.base.bias.float() if self.base.bias is not None else None
        y = F.linear(x_f, self.base.weight.float(), b_f)
        return y + F.linear(F.linear(x_f, self.A), self.B)

    def delta_w(self) -> torch.Tensor:
        return self.B @ self.A


def lora_param_count(n_layers: int, d_model: int, d_ff: int, rank: int, n_targets: int = 3) -> int:
    """Each of gate/up (d->d_ff) and down (d_ff->d) costs rank*(d+d_ff)."""
    return int(n_layers * n_targets * rank * (d_model + d_ff))


class LoRAProblem(QGN.QuietLaneProblem):
    """Stock-shape LoRA problem sharing the GN v2 objective implementation (see module docstring)."""

    def __init__(self, mR, mD, att_batches, ret_group_batches, target_groups, cfg: "QGN.QuietLaneGNConfig",
                 rank: int = 64, seed: int = 0, targets: Sequence[str] = LORA_TARGETS,
                 logit_batches=None, teacher_att_cache=None):
        if cfg.edit_head_lane:
            raise ValueError("LoRAProblem currently targets MLP projections only (cfg.edit_head_lane must be False)")
        self.gamma_eff = float(cfg.gamma_ridge)
        # Parent code paths see gamma=0 (no ridge on A/B themselves); the effective-weight ridge is added below.
        self.cfg = dataclasses.replace(cfg, gamma_ridge=0.0)
        self.rank = int(rank)
        self.seed = int(seed)
        self.dev = next(mR.parameters()).device
        self.m_exp_ref = mR
        self.mR_cfg = mR.config
        self.mc = QGN._copy_model_to_fp32_eager(mR)
        self.att_batches = list(att_batches)
        self.ret_batches = list(ret_group_batches)
        self.logit_batches = list(logit_batches) if logit_batches is not None else []
        self.matvec_count = 0
        self.wrapped = []          # parent's quiet-lane slice bookkeeping is unused (its ridge loops then add 0)

        gen = torch.Generator(device="cpu").manual_seed(20261129 + 7919 * self.seed)
        self.lora_modules: List[LoRALinear] = []
        for l in cfg.active_layers:
            mlp = self.mc.model.layers[l].mlp
            for attr in targets:
                m = LoRALinear(getattr(mlp, attr), self.rank, f"L{l}.mlp.{_SHORT[attr]}", gen)
                setattr(mlp, attr, m)
                self.lora_modules.append(m)
        self.params: List[nn.Parameter] = [p for m in self.lora_modules for p in (m.A, m.B)]
        self.roles: List[str] = ["in", "out"] * len(self.lora_modules)
        self.block_names: List[str] = [f"{m.block_name}.{ab}" for m in self.lora_modules for ab in ("A", "B")]

        # ---- objective setup: mirrors QuietLaneProblem.__init__ (target_mode="stock") ----
        if getattr(cfg, "target_mode", "stock") != "stock":
            raise ValueError("LoRAProblem supports target_mode='stock' only (no appended KV groups in stock shape)")
        self.by_l: Dict[int, List[int]] = {}
        for l, g in target_groups:
            self.by_l.setdefault(l, []).append(g)
        self.tgt_ls = sorted(self.by_l)
        self.student_by_l = {l: list(gs) for l, gs in self.by_l.items()}
        self.lw_of = {l: (3.0 if l in cfg.heavy_layers else 1.0) for l in self.tgt_ls}
        self.w_sum = max(sum(self.lw_of.values()), 1.0)
        self.n_att = max(len(self.att_batches), 1)
        self.n_logit = max(len(self.logit_batches), 1)
        self.pT_cache = None
        self.pD_log_cache = None
        if cfg.objective == "attention":
            if teacher_att_cache is not None:
                self.pT_cache = teacher_att_cache
            else:
                if mD is None:
                    raise ValueError("objective='attention' requires mD or teacher_att_cache")
                self.pT_cache = GN._teacher_cache(mD, self.att_batches, self.by_l, {}, None)
            for bi in range(len(self.pT_cache)):
                for l in self.tgt_ls:
                    pt = self.pT_cache[bi][l].float()
                    self.pT_cache[bi][l] = pt / pt.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        elif cfg.objective == "donor_logit_kl":
            if mD is None:
                raise ValueError("objective='donor_logit_kl' requires mD")
            self.pD_log_cache = []
            with torch.no_grad():
                for ids, am in self.logit_batches:
                    lgD = mD(ids.to(self.dev), attention_mask=am.to(self.dev), use_cache=False).logits[:, -1, :].float()
                    self.pD_log_cache.append(F.softmax(lgD, dim=-1).cpu())
        elif cfg.objective != "none":
            raise ValueError(f"Unknown objective: {cfg.objective!r}")

    # ---- effective-weight ridge ----
    def _ridge(self, need_grad: bool):
        reg = 0.0
        grads: List[torch.Tensor] = []
        for m in self.lora_modules:
            if need_grad:
                with torch.enable_grad():
                    r = 0.5 * self.gamma_eff * m.delta_w().pow(2).sum()
                    gA, gB = torch.autograd.grad(r, [m.A, m.B])
                grads += [gA.detach(), gB.detach()]
            else:
                with torch.no_grad():
                    r = 0.5 * self.gamma_eff * m.delta_w().pow(2).sum()
            reg += float(r.detach().item())
        return reg, grads

    def eval_loss_and_grad(self, need_grad: bool = True, active_idxs: Optional[Sequence[int]] = None):
        total, task, ret, _reg0, g_list, diag = super().eval_loss_and_grad(need_grad=need_grad, active_idxs=None)
        reg, rg = self._ridge(need_grad)
        if need_grad:
            g_list = [g.add_(r) for g, r in zip(g_list, rg)]
            if active_idxs is not None:
                g_list = [g_list[i] for i in active_idxs]
        return total + reg, task, ret, reg, g_list, diag

    def factors(self, snap: Optional[Sequence[torch.Tensor]] = None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        vals = list(snap) if snap is not None else [p.detach() for p in self.params]
        return {m.block_name: (vals[2 * i].detach().cpu().clone(), vals[2 * i + 1].detach().cpu().clone())
                for i, m in enumerate(self.lora_modules)}

    @torch.no_grad()
    def materialize_folded_model(self, dtype: Optional[torch.dtype] = None):
        return fold_lora(self.m_exp_ref, self.factors(), alpha=1.0, dtype=dtype).to(self.dev)

    @torch.no_grad()
    def eval_folded_loss(self, folded) -> Tuple[float, float, float]:
        tot, task, ret = super().eval_folded_loss(folded)        # gamma=0 and no wrapped slices -> no ridge yet
        reg = 0.0
        for m in self.lora_modules:
            lpart, _, blk = m.block_name.split(".")
            l = int(lpart[1:])
            wf = getattr(folded.model.layers[l].mlp, _LONG[blk]).weight.float()
            w0 = getattr(self.m_exp_ref.model.layers[l].mlp, _LONG[blk]).weight.float()
            reg += 0.5 * self.gamma_eff * float((wf - w0).pow(2).sum().item())
        return tot + reg, task, ret


@torch.no_grad()
def fold_lora(mR, factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]], alpha: float = 1.0,
              dtype: Optional[torch.dtype] = None):
    """Merge alpha * B @ A into a fresh copy of the stock model (FP32 add, cast back). alpha=0 -> stock exactly."""
    out = copy.deepcopy(mR)
    if dtype is not None:
        for p in out.parameters():
            p.data = p.data.to(dtype=dtype)
    for name, (A, B) in factors.items():
        lpart, _, blk = name.split(".")
        lin = getattr(out.model.layers[int(lpart[1:])].mlp, _LONG[blk])
        w = lin.weight.float()
        dw = B.to(device=w.device, dtype=torch.float32) @ A.to(device=w.device, dtype=torch.float32)
        w.add_(dw, alpha=float(alpha))
        lin.weight.copy_(w.to(lin.weight.dtype))
    for p in out.parameters():
        p.requires_grad_(False)
    return out.eval()
