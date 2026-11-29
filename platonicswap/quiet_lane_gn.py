#!/usr/bin/env python3
"""quiet_lane_gn.py — Repaired deterministic Gauss-Newton solver for expanded quiet lanes.

Implements every numerical and structural repair identified by the Astra 6.2 Ultra audit of
`experiments/phaseB_quiet_lane_expansion.py`:

  1. Masked, source-balanced generic state collection (`collect_masked_layer_inputs`):
     strictly filters out padding tokens (`attention_mask.bool()`) and balances sources evenly.
     Supports both `masked_svd` (distinct orthogonal low-variance subspaces for gate vs up) and
     `spectrum_matched_random` (generic-independent control).
  2. Compact active-slice parameterization (`ActiveSliceLinear`):
     parameterizes ONLY the appended rows (`q/k/v/gate/up`) or appended columns (`o_proj/down_proj`)
     in FP32 while keeping 100% of original `[0:orig]` stock weights frozen and bit-identical.
  3. Exact AD JVP + VJP Gauss-Newton-vector product (`exact_ggn_vp`):
     uses PyTorch forward-mode AD (`torch.autograd.forward_ad.dual_level`) for exact analytical JVP
     in FP32 eager (no finite-difference BF16 noise!) paired with exact analytical VJP and exact PSD
     curvature operators from `retention_objectives.py`. Guarantees machine-precision adjoint identity
     `<J v, u> = <v, J^T u>` and GGN symmetry `u^T H v = v^T H u`.
  4. Separated fixed ridge `gamma` vs positive LM trust-region damping `tau` + block-Jacobi
     preconditioning `S` (estimated via deterministic fixed Rademacher +/-1 probes per block):
         g = grad L_data(delta) + gamma * delta
         H = J_task^T C_task J_task + lam_ret * J_ret^T C_ret J_ret + gamma * I
         (H + tau * S) s = -g
     Solved via relative-residual PCG (`rtol`, `max_cg_iters`) logging exact exit status.
  5. Schedules & zero-gradient awareness:
     - `alternating`: step 0 solves `O/down` writes only (exact non-zero grad block at O=0),
       step 1 solves `input` blocks (`q/k/v/gate/up`) with writes fixed, step 2+ runs coupled polish.
     - `joint`: repaired coupled GN on all active blocks from step 0 (for equal-matvec comparison).
     - `target_mode`: `"stock"` (legacy BRIDGE7 stock groups 0..7) or `"appended"` (directly supervises
       appended KV groups `orig_kv..new_kv-1`).
  6. Trust-region ratio acceptance `rho = (L0 - L1) / (-g^T s - 0.5 s^T H s)` with snapshot rollback,
     plus folded-BF16 feasibility check and full per-step/trial diagnostics + `replay_step_diagnostic`.
"""
from __future__ import annotations

import copy
import math
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from platonicswap import deterministic_gn as GN
from platonicswap import retention_objectives as RO


# ------------------------------------------------------------------------------------------------ compact slice wrapper
class ActiveSliceLinear(nn.Module):
    """Wraps a frozen nn.Linear and adds a compact FP32 delta ONLY on appended rows or appended columns.

    Supports exact forward-mode AD JVP via `self._tangent` inside `torch.autograd.forward_ad.dual_level()`.
    Original `[0:orig]` weights are NEVER modified.
    """

    def __init__(self, base: nn.Linear, axis: str, start: int, block_name: str):
        super().__init__()
        if axis not in ("rows", "cols"):
            raise ValueError(f"axis must be 'rows' or 'cols', got {axis!r}")
        self.base = base
        self.axis = axis
        self.start = int(start)
        self.block_name = block_name
        out_f, in_f = base.weight.shape
        if axis == "rows":
            self.length = out_f - self.start
            shape = (self.length, in_f)
        else:
            self.length = in_f - self.start
            shape = (out_f, self.length)
        if self.length <= 0:
            raise ValueError(f"Empty active slice for {block_name}: start={start}, shape={base.weight.shape}")
        self.delta = nn.Parameter(torch.zeros(shape, dtype=torch.float32, device=base.weight.device))
        self._tangent: Optional[torch.Tensor] = None

    def _effective_delta(self) -> torch.Tensor:
        if self._tangent is not None:
            return torch.autograd.forward_ad.make_dual(self.delta, self._tangent)
        return self.delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        w_f = self.base.weight.float()
        b_f = self.base.bias.float() if self.base.bias is not None else None
        y = F.linear(x_f, w_f, b_f)
        d = self._effective_delta()
        if self.axis == "rows":
            dy_slice = F.linear(x_f, d)
            # Construct without in-place slice assignment so both forward_ad and reverse_ad stay exact
            prefix = y[..., :self.start]
            suffix = y[..., self.start:] + dy_slice
            y = torch.cat((prefix, suffix), dim=-1)
        else:
            x_slice = x_f[..., self.start:]
            y = y + F.linear(x_slice, d)
        return y

    @torch.no_grad()
    def fold_into_copy(self, target_linear: nn.Linear) -> None:
        """Fold FP32 active slice into a target nn.Linear (preserving its dtype, e.g. bf16)."""
        orig_dtype = target_linear.weight.dtype
        w = target_linear.weight.float()
        if self.axis == "rows":
            w[self.start:].add_(self.delta.detach().float())
        else:
            w[:, self.start:].add_(self.delta.detach().float())
        target_linear.weight.copy_(w.to(orig_dtype))

    @torch.no_grad()
    def fold(self) -> nn.Linear:
        self.fold_into_copy(self.base)
        return self.base


# ------------------------------------------------------------------------------------------------ masked quiet-lane init
@torch.no_grad()
def collect_masked_layer_inputs(
    mR: Qwen3ForCausalLM,
    source_batches: Dict[str, Sequence[GN.Batch]],
    layers: Sequence[int],
    max_tokens_per_source: int = 1024,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Collect MASKED (strictly non-padding) and SOURCE-BALANCED post-layernorm states per layer.

    Fixes two Phase B v1/v2 bugs caught by Astra 6.2 Ultra:
      1. Flattening padded positions without applying `attention_mask.bool()`.
      2. Taking the first 1,024 rows when code appeared before prose.
    """
    dev = next(mR.parameters()).device
    layers_list = sorted(set(layers))
    per_src_a: Dict[str, Dict[int, List[torch.Tensor]]] = {
        s: {l: [] for l in layers_list} for s in source_batches
    }
    per_src_m: Dict[str, Dict[int, List[torch.Tensor]]] = {
        s: {l: [] for l in layers_list} for s in source_batches
    }
    for src, batches in source_batches.items():
        collected = 0
        for ids, am in batches:
            if collected >= max_tokens_per_source:
                break
            ids_d, am_d = ids.to(dev), am.to(dev)
            mask = am_d.bool().reshape(-1).cpu()
            box_a: Dict[int, torch.Tensor] = {}
            box_m: Dict[int, torch.Tensor] = {}
            with ExitStack() as stk:
                for l in layers_list:
                    stk.callback(mR.model.layers[l].input_layernorm.register_forward_hook(
                        lambda _m, _i, o, li=l: box_a.__setitem__(li, o.detach().float().cpu())).remove)
                    stk.callback(mR.model.layers[l].post_attention_layernorm.register_forward_hook(
                        lambda _m, _i, o, li=l: box_m.__setitem__(li, o.detach().float().cpu())).remove)
                mR(ids_d, attention_mask=am_d, use_cache=False)
            for l in layers_list:
                fa = box_a[l].reshape(-1, box_a[l].shape[-1])[mask]
                fm = box_m[l].reshape(-1, box_m[l].shape[-1])[mask]
                per_src_a[src][l].append(fa)
                per_src_m[src][l].append(fm)
            collected += int(mask.sum().item())

    out_a: Dict[int, torch.Tensor] = {}
    out_m: Dict[int, torch.Tensor] = {}
    for l in layers_list:
        parts_a = [torch.cat(per_src_a[s][l], dim=0)[:max_tokens_per_source] for s in source_batches if per_src_a[s][l]]
        parts_m = [torch.cat(per_src_m[s][l], dim=0)[:max_tokens_per_source] for s in source_batches if per_src_m[s][l]]
        out_a[l] = torch.cat(parts_a, dim=0)
        out_m[l] = torch.cat(parts_m, dim=0)
    return out_a, out_m


def _orthonormal_rows(n_rows: int, dim: int, seed: int) -> torch.Tensor:
    """Deterministic orthonormal rows (or stacked orthogonal blocks if n_rows > dim) for generic-independent control."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    blocks = []
    rem = n_rows
    while rem > 0:
        k = min(rem, dim)
        mat = torch.randn((dim, k), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        blocks.append(q.T[:k])
        rem -= k
    return torch.cat(blocks, dim=0)


def build_quiet_lane_model_v2(
    mR: Qwen3ForCausalLM,
    add_kv: int = 2,
    add_mlp: int = 256,
    z_attn_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    z_mlp_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    active_layers: Sequence[int] = range(8, 28),
    init_mode: str = "masked_svd",
    init_scale_head: float = 0.50,
    init_scale_mlp: float = 1.00,
    split_gate_up_subspace: bool = True,
    seed: int = 20261129,
) -> Qwen3ForCausalLM:
    """Build a vanilla Qwen3ForCausalLM with expanded quiet lanes and exact 0.0 initial drift.

    - All `[0:orig]` slices are copied bit-identically from `mR` (including stock FP32 rotary buffers).
    - Appended output columns (`o_proj[:, q0:]`, `down_proj[:, f0:]`) start at EXACT 0.0.
    - `init_mode="masked_svd"`: uses bottom singular vectors of masked source-balanced generic states.
      When `split_gate_up_subspace=True` and `2*add_mlp <= hidden_size`, assigns interleaved distinct bottom
      singular vectors to `gate_proj` vs `up_proj` instead of identical rows (`a * SiLU(a)` bias).
    - `init_mode="spectrum_matched_random"`: generic-independent orthonormal rows matched to the same
      row-norm scale (control isolating SVD quiet-subspace effect from solver effect).
    """
    dev = next(mR.parameters()).device
    base_dtype = next(mR.parameters()).dtype
    cfg0 = mR.config
    cfg1 = copy.deepcopy(cfg0)
    n_rep = cfg0.num_attention_heads // cfg0.num_key_value_heads
    hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
    cfg1.num_key_value_heads = cfg0.num_key_value_heads + add_kv
    cfg1.num_attention_heads = cfg0.num_attention_heads + n_rep * add_kv
    cfg1.intermediate_size = cfg0.intermediate_size + add_mlp

    m1 = Qwen3ForCausalLM(cfg1).eval()
    with torch.no_grad():
        for p in m1.parameters():
            p.data = p.data.to(dtype=base_dtype)
            p.requires_grad_(False)
        sd0, sd1 = mR.state_dict(), m1.state_dict()
        for k, v0 in sd0.items():
            v1 = sd1[k]
            v1.zero_()
            sl = tuple(slice(0, s) for s in v0.shape)
            v1[sl].copy_(v0.cpu())
        # Preserve exact FP32 rotary buffers
        for (nb0, b0), (nb1, b1) in zip(mR.named_buffers(), m1.named_buffers()):
            if nb0 == nb1 and b0.shape == b1.shape:
                b1.copy_(b0.cpu())

        q0 = cfg0.num_attention_heads * hd
        k0 = cfg0.num_key_value_heads * hd
        f0 = cfg0.intermediate_size
        dq = n_rep * add_kv * hd
        dk = add_kv * hd
        d_model = cfg0.hidden_size

        for l in sorted(set(active_layers)):
            attn = m1.model.layers[l].self_attn
            mlp = m1.model.layers[l].mlp
            if add_kv > 0:
                if init_mode == "masked_svd" and z_attn_by_layer is not None and l in z_attn_by_layer:
                    Z = z_attn_by_layer[l].float()
                    _, _, Vh = torch.linalg.svd(Z, full_matrices=True)
                    n_need = max(dq, dk)
                    if n_need <= d_model:
                        V_quiet = Vh[-n_need:].flip(0)
                    else:
                        V_quiet = torch.cat([Vh.flip(0)] * math.ceil(n_need / d_model), dim=0)[:n_need]
                    vq, vk, vv = V_quiet[:dq], V_quiet[:dk], V_quiet[:dk]
                elif init_mode == "spectrum_matched_random":
                    vq = _orthonormal_rows(dq, d_model, seed + 1000 * l + 1)
                    vk = _orthonormal_rows(dk, d_model, seed + 1000 * l + 2)
                    vv = _orthonormal_rows(dk, d_model, seed + 1000 * l + 3)
                else:
                    vq = vk = vv = None
                if vq is not None:
                    attn.q_proj.weight[q0:q0 + dq].copy_((vq * init_scale_head).to(base_dtype))
                    attn.k_proj.weight[k0:k0 + dk].copy_((vk * init_scale_head).to(base_dtype))
                    attn.v_proj.weight[k0:k0 + dk].copy_((vv * init_scale_head).to(base_dtype))

            if add_mlp > 0:
                if init_mode == "masked_svd" and z_mlp_by_layer is not None and l in z_mlp_by_layer:
                    Zm = z_mlp_by_layer[l].float()
                    _, _, Vhm = torch.linalg.svd(Zm, full_matrices=True)
                    if split_gate_up_subspace and 2 * add_mlp <= d_model:
                        Vm_pool = Vhm[-(2 * add_mlp):].flip(0)
                        vg = Vm_pool[0::2]
                        vu = Vm_pool[1::2]
                    else:
                        vg = Vhm[-add_mlp:].flip(0)
                        vu = vg.clone()
                elif init_mode == "spectrum_matched_random":
                    vg = _orthonormal_rows(add_mlp, d_model, seed + 1000 * l + 11)
                    vu = _orthonormal_rows(add_mlp, d_model, seed + 1000 * l + 12)
                else:
                    vg = vu = None
                if vg is not None:
                    mlp.gate_proj.weight[f0:f0 + add_mlp].copy_((vg * init_scale_mlp).to(base_dtype))
                    mlp.up_proj.weight[f0:f0 + add_mlp].copy_((vu * init_scale_mlp).to(base_dtype))
    return m1.to(dev).eval()


# ------------------------------------------------------------------------------------------------ helper math
def _dot_list(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    return sum(float((x * y).sum().item()) for x, y in zip(a, b))


def _norm_list(a: Sequence[torch.Tensor]) -> float:
    return math.sqrt(max(_dot_list(a, a), 0.0))


def _set_eager_attention(mod: nn.Module) -> None:
    """Force eager attention so PyTorch forward_ad JVP is exact on all backends."""
    if hasattr(mod, "config"):
        mod.config._attn_implementation = "eager"
    for m in mod.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "eager"


def _copy_model_to_fp32_eager(m: Qwen3ForCausalLM) -> Qwen3ForCausalLM:
    """Return an FP32 eager copy of m (preserving stock FP32 rotary buffers and device)."""
    dev = next(m.parameters()).device
    mc = copy.deepcopy(m)
    _set_eager_attention(mc)
    with torch.no_grad():
        for p in mc.parameters():
            p.data = p.data.float()
            p.requires_grad_(False)
    return mc.to(dev).eval()


@dataclass
class QuietLaneGNConfig:
    active_layers: Tuple[int, ...] = tuple(range(8, 20))
    edit_head_lane: bool = True
    edit_mlp_lane: bool = True
    objective: str = "attention"            # "attention" | "donor_logit_kl" | "none" (for Arm E generic-KD-only)
    target_mode: str = "stock"              # "stock" (stock BRIDGE7 groups) | "appended" (appended KV groups)
    retention_mode: str = "forward_kl"      # "forward_kl" | "nll_guard" | "donor_kl_guard" | "fisher_segment" | "generic_kd"
    schedule: str = "alternating"           # "alternating" (O/down -> in -> coupled) | "joint"
    gn_steps: int = 8
    max_cg_iters: int = 24
    cg_rtol: float = 1e-2
    gamma_ridge: float = 0.05               # FIXED ridge in objective & H (NEVER conflated with LM damping!)
    tau_init: float = 0.10                  # Positive LM trust-region damping in (H + tau S) s = -g
    tau_min: float = 1e-4
    tau_max: float = 1e4
    lam_ret: float = 2.0
    kd_beta: float = 1.0
    heavy_layers: Tuple[int, ...] = (17, 19)
    rho_accept: float = 0.10
    rho_good: float = 0.75
    max_lm_trials: int = 5
    use_block_jacobi: bool = True
    n_diag_probes: int = 4
    s_floor: float = 1e-4
    probe_seed: int = 20261129
    check_folded_bf16: bool = True
    bf16_dtype: torch.dtype = torch.bfloat16


@dataclass
class QuietLaneGNResult:
    model: Qwen3ForCausalLM                 # Folded vanilla Qwen3ForCausalLM (best folded-feasible checkpoint)
    fp32_deltas: Dict[str, torch.Tensor]    # Compact active-slice FP32 deltas keyed by block_name
    history: List[Dict[str, Any]]           # Full per-step & per-trial diagnostics
    config: Dict[str, Any]
    total_matvecs: int
    total_sec: float


class QuietLaneProblem:
    """Encapsulates the FP32 eager functional model, exact JVP/VJP GGN operator, and block structure."""

    def __init__(
        self,
        m_exp: Qwen3ForCausalLM,
        mR: Qwen3ForCausalLM,
        mD: Optional[Qwen3ForCausalLM],
        att_batches: Sequence[GN.Batch],
        ret_group_batches: Sequence[RO.RetentionGroupBatch],
        target_groups: Sequence[GN.HeadSel],
        cfg: QuietLaneGNConfig,
        logit_batches: Optional[Sequence[GN.Batch]] = None,
        teacher_att_cache: Optional[List[Dict[int, torch.Tensor]]] = None,
    ):
        self.cfg = cfg
        self.dev = next(m_exp.parameters()).device
        self.m_exp_ref = m_exp
        self.mR_cfg = mR.config
        self.mc = _copy_model_to_fp32_eager(m_exp)
        self.att_batches = list(att_batches)
        self.ret_batches = list(ret_group_batches)
        self.logit_batches = list(logit_batches) if logit_batches is not None else []
        self.matvec_count = 0

        cfg0, cfg1 = mR.config, m_exp.config
        hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
        q0, q1 = cfg0.num_attention_heads * hd, cfg1.num_attention_heads * hd
        k0, k1 = cfg0.num_key_value_heads * hd, cfg1.num_key_value_heads * hd
        f0, f1 = cfg0.intermediate_size, cfg1.intermediate_size

        self.wrapped: List[Tuple[nn.Module, str, ActiveSliceLinear, str]] = []
        # role is "out" (o_proj, down_proj) or "in" (q/k/v, gate/up)
        def _wrap(parent, attr, axis, start, bname, role):
            base = getattr(parent, attr)
            w = ActiveSliceLinear(base, axis=axis, start=start, block_name=bname)
            setattr(parent, attr, w)
            self.wrapped.append((parent, attr, w, role))

        for l in cfg.active_layers:
            attn = self.mc.model.layers[l].self_attn
            mlp = self.mc.model.layers[l].mlp
            if cfg.edit_head_lane and q1 > q0:
                _wrap(attn, "q_proj", "rows", q0, f"L{l}.attn.q", "in")
                _wrap(attn, "k_proj", "rows", k0, f"L{l}.attn.k", "in")
                _wrap(attn, "v_proj", "rows", k0, f"L{l}.attn.v", "in")
                _wrap(attn, "o_proj", "cols", q0, f"L{l}.attn.o", "out")
            if cfg.edit_mlp_lane and f1 > f0:
                _wrap(mlp, "gate_proj", "rows", f0, f"L{l}.mlp.gate", "in")
                _wrap(mlp, "up_proj", "rows", f0, f"L{l}.mlp.up", "in")
                _wrap(mlp, "down_proj", "cols", f0, f"L{l}.mlp.down", "out")
        if not self.wrapped:
            raise ValueError("No active quiet-lane slices to edit.")

        self.params: List[nn.Parameter] = [w.delta for _, _, w, _ in self.wrapped]
        self.roles: List[str] = [r for _, _, _, r in self.wrapped]
        self.block_names: List[str] = [w.block_name for _, _, w, _ in self.wrapped]

        # Routing targets
        self.by_l: Dict[int, List[int]] = {}
        self.student_by_l: Dict[int, List[int]] = {}
        for l, g in target_groups:
            self.by_l.setdefault(l, []).append(g)
        self.tgt_ls = sorted(self.by_l)
        if cfg.target_mode == "appended":
            n_app = cfg1.num_key_value_heads - cfg0.num_key_value_heads
            for l, gs in self.by_l.items():
                if len(gs) > n_app:
                    raise ValueError(f"Layer {l} requests {len(gs)} appended groups but only {n_app} exist")
                self.student_by_l[l] = [cfg0.num_key_value_heads + i for i in range(len(gs))]
        else:
            self.student_by_l = {l: list(gs) for l, gs in self.by_l.items()}

        self.lw_of = {l: (3.0 if l in cfg.heavy_layers else 1.0) for l in self.tgt_ls}
        self.w_sum = max(sum(self.lw_of.values()), 1.0)
        self.n_att = max(len(self.att_batches), 1)
        self.n_logit = max(len(self.logit_batches), 1)

        self.pT_cache: Optional[List[Dict[int, torch.Tensor]]] = None
        self.pD_log_cache: Optional[List[torch.Tensor]] = None
        if cfg.objective == "attention":
            if teacher_att_cache is not None:
                self.pT_cache = teacher_att_cache
            else:
                if mD is None:
                    raise ValueError("objective='attention' requires mD or teacher_att_cache")
                self.pT_cache = GN._teacher_cache(mD, self.att_batches, self.by_l, {}, None)
            # Normalize cached teacher probabilities in FP32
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

    def active_indices(self, subset: str) -> List[int]:
        if subset == "all":
            return list(range(len(self.params)))
        return [i for i, r in enumerate(self.roles) if r == subset]

    def snapshot(self) -> List[torch.Tensor]:
        return [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def restore(self, snap: Sequence[torch.Tensor]) -> None:
        for p, s in zip(self.params, snap):
            p.copy_(s)

    @torch.no_grad()
    def apply_step(self, idxs: Sequence[int], step_vecs: Sequence[torch.Tensor], alpha: float = 1.0) -> None:
        for i, v in zip(idxs, step_vecs):
            self.params[i].add_(v, alpha=alpha)

    def _att_scores(self, ids_d: torch.Tensor, am_d: torch.Tensor) -> Dict[int, torch.Tensor]:
        z_box: Dict[int, torch.Tensor] = {}
        with ExitStack() as stk:
            for l in self.tgt_ls:
                stk.callback(self.mc.model.layers[l].input_layernorm.register_forward_hook(
                    lambda _m, _i, o, li=l: z_box.__setitem__(li, o)).remove)
            self.mc(ids_d, attention_mask=am_d, use_cache=False)
        return {l: GN.group_scores(self.mc, l, z_box[l], am_d, self.student_by_l[l]) for l in self.tgt_ls}

    def eval_loss_and_grad(
        self,
        need_grad: bool = True,
        active_idxs: Optional[Sequence[int]] = None,
    ) -> Tuple[float, float, float, float, Optional[List[torch.Tensor]], Dict[str, Any]]:
        """Evaluate total loss = L_task + lam_ret * L_ret + 0.5 * gamma * ||delta||^2 and optional exact FP32 grad."""
        idxs = list(range(len(self.params))) if active_idxs is None else list(active_idxs)
        if need_grad:
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()
        tot_task = 0.0
        tot_ret = 0.0
        ret_diags: List[Dict[str, float]] = []

        if self.cfg.objective == "attention":
            for bi, (ids, am) in enumerate(self.att_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                with torch.set_grad_enabled(need_grad):
                    sc_map = self._att_scores(ids_d, am_d)
                    att_l = sum(
                        self.lw_of[l] * GN.bos_nonsink_kl_and_fisher(sc_map[l], self.pT_cache[bi][l].to(self.dev), am_d)[0]
                        for l in self.tgt_ls
                    )
                    bl = (att_l / self.w_sum) / self.n_att
                tot_task += float(bl.detach().item())
                if need_grad:
                    bl.backward()
        elif self.cfg.objective == "donor_logit_kl":
            for bi, (ids, am) in enumerate(self.logit_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                pD = self.pD_log_cache[bi].to(self.dev)
                with torch.set_grad_enabled(need_grad):
                    lg = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
                    lp = F.log_softmax(lg, dim=-1)
                    kl_l = (pD * (pD.clamp_min(1e-9).log() - lp)).sum(dim=-1).mean() / self.n_logit
                tot_task += float(kl_l.detach().item())
                if need_grad:
                    kl_l.backward()

        for gb in self.ret_batches:
            ids_d, am_d = gb.input_ids.to(self.dev), gb.attention_mask.to(self.dev)
            with torch.set_grad_enabled(need_grad):
                z = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
                rl, _, rd = RO.retention_loss_and_cvp(self.cfg.retention_mode, z, gb, dz=None, kd_beta=self.cfg.kd_beta)
            tot_ret += float(rl.detach().item())
            ret_diags.append({"group": gb.group_name, **rd})
            if need_grad and rl.requires_grad:
                (self.cfg.lam_ret * rl).backward()

        reg = 0.5 * self.cfg.gamma_ridge * sum(float(p.detach().pow(2).sum().item()) for p in self.params)
        total = tot_task + self.cfg.lam_ret * tot_ret + reg
        g_list = None
        if need_grad:
            g_list = []
            for i in idxs:
                p = self.params[i]
                gp = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                gp.add_(p.detach(), alpha=self.cfg.gamma_ridge)
                g_list.append(gp)
        return total, tot_task, tot_ret, reg, g_list, {"ret_groups": ret_diags}

    def exact_jvp_logits(self, ids_d: torch.Tensor, am_d: torch.Tensor, idxs: Sequence[int], v_list: Sequence[torch.Tensor],
                         slice_mode: str = "shifted") -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact analytical forward-mode AD JVP of model logits in FP32 eager."""
        for i, v in zip(idxs, v_list):
            self.wrapped[i][2]._tangent = v
        try:
            with torch.no_grad(), torch.autograd.forward_ad.dual_level():
                out = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits
                if slice_mode == "shifted":
                    out = out[:, :-1, :]
                elif slice_mode == "last":
                    out = out[:, -1, :]
                primal, tangent = torch.autograd.forward_ad.unpack_dual(out)
                if tangent is None:
                    tangent = torch.zeros_like(primal)
                return primal.float(), tangent.float()
        finally:
            for i in idxs:
                self.wrapped[i][2]._tangent = None

    def exact_jvp_att_scores(self, ids_d: torch.Tensor, am_d: torch.Tensor, idxs: Sequence[int],
                             v_list: Sequence[torch.Tensor]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Exact analytical forward-mode AD JVP of target attention scores in FP32 eager."""
        for i, v in zip(idxs, v_list):
            self.wrapped[i][2]._tangent = v
        try:
            with torch.no_grad(), torch.autograd.forward_ad.dual_level():
                sc_map = self._att_scores(ids_d, am_d)
                primals, tangents = {}, {}
                for l, sc in sc_map.items():
                    p, t = torch.autograd.forward_ad.unpack_dual(sc)
                    primals[l] = p.float()
                    tangents[l] = t.float() if t is not None else torch.zeros_like(p, dtype=torch.float32)
                return primals, tangents
        finally:
            for i in idxs:
                self.wrapped[i][2]._tangent = None

    def exact_ggn_vp(
        self,
        idxs: Sequence[int],
        v_list: Sequence[torch.Tensor],
        include_ridge: bool = True,
    ) -> List[torch.Tensor]:
        """Exact analytical Gauss-Newton-vector product H v = (J^T C J + gamma I) v in FP32 eager."""
        self.matvec_count += 1
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

        if self.cfg.objective == "attention":
            for bi, (ids, am) in enumerate(self.att_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                prim_map, tang_map = self.exact_jvp_att_scores(ids_d, am_d, idxs, v_list)
                sc_map = self._att_scores(ids_d, am_d)
                surr = torch.zeros((), dtype=torch.float32, device=self.dev)
                for l in self.tgt_ls:
                    with torch.no_grad():
                        pT = self.pT_cache[bi][l].to(self.dev)
                        _, wt, bos_mask = GN.bos_nonsink_kl_and_fisher(prim_map[l], pT, am_d)
                        wt_n = wt / wt.sum().clamp(min=1.0)
                        dsc = tang_map[l]
                        pf = F.softmax(prim_map[l], dim=-1)
                        ff = pf * (dsc - (pf * dsc).sum(dim=-1, keepdim=True))
                        pns = F.softmax(prim_map[l].masked_fill(bos_mask, -1e9), dim=-1)
                        dsc_ns = dsc.masked_fill(bos_mask, 0.0)
                        fns = (pns * (dsc_ns - (pns * dsc_ns).sum(dim=-1, keepdim=True))).masked_fill(bos_mask, 0.0)
                        f_tot = (ff + fns) * wt_n[..., None]
                    surr = surr + self.lw_of[l] * (f_tot.detach() * sc_map[l]).sum()
                if surr.requires_grad:
                    ((surr / self.w_sum) / self.n_att).backward()

        elif self.cfg.objective == "donor_logit_kl":
            for bi, (ids, am) in enumerate(self.logit_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                prim, tang = self.exact_jvp_logits(ids_d, am_d, idxs, v_list, slice_mode="last")
                with torch.no_grad():
                    pc = F.softmax(prim, dim=-1)
                    cvp = RO.softmax_fisher_vp(pc, tang) / max(prim.shape[0], 1)
                lg = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
                surr = (cvp.detach() * lg).sum() / self.n_logit
                if surr.requires_grad:
                    surr.backward()

        for gb in self.ret_batches:
            ids_d, am_d = gb.input_ids.to(self.dev), gb.attention_mask.to(self.dev)
            prim, tang = self.exact_jvp_logits(ids_d, am_d, idxs, v_list, slice_mode="shifted")
            _, cvp, _ = RO.retention_loss_and_cvp(self.cfg.retention_mode, prim, gb, dz=tang, kd_beta=self.cfg.kd_beta)
            if cvp is not None and float(cvp.abs().max().item()) > 0.0:
                lg = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
                surr = self.cfg.lam_ret * (cvp.detach() * lg).sum()
                if surr.requires_grad:
                    surr.backward()

        out: List[torch.Tensor] = []
        for i, v in zip(idxs, v_list):
            p = self.params[i]
            hv = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(v)
            if include_ridge:
                hv.add_(v, alpha=self.cfg.gamma_ridge)
            out.append(hv)
        return out

    def estimate_block_jacobi_scales(self, idxs: Sequence[int]) -> List[float]:
        """Deterministic Hutchinson diagonal-trace estimator tr(H_bb)/dim(b) per active block using fixed +/-1 probes."""
        if not self.cfg.use_block_jacobi:
            return [1.0] * len(idxs)
        g_cpu = torch.Generator(device="cpu").manual_seed(self.cfg.probe_seed)
        accum = [0.0] * len(idxs)
        n_p = max(int(self.cfg.n_diag_probes), 1)
        for _ in range(n_p):
            probes = []
            for i in idxs:
                r = torch.randint(0, 2, self.params[i].shape, generator=g_cpu, dtype=torch.int8)
                probes.append((r.float() * 2.0 - 1.0).to(self.dev))
            hv = self.exact_ggn_vp(idxs, probes, include_ridge=True)
            for bi, (pr, hvi) in enumerate(zip(probes, hv)):
                accum[bi] += float((pr * hvi).sum().item()) / max(pr.numel(), 1)
        return [max(a / n_p, self.cfg.s_floor) for a in accum]

    @torch.no_grad()
    def materialize_folded_model(self, dtype: Optional[torch.dtype] = None) -> Qwen3ForCausalLM:
        """Fold current FP32 deltas into a fresh copy of `m_exp_ref` at `dtype` (default: m_exp_ref's dtype)."""
        folded = copy.deepcopy(self.m_exp_ref)
        if dtype is not None:
            for p in folded.parameters():
                p.data = p.data.to(dtype=dtype)
        for l in self.cfg.active_layers:
            for _, attr, w, _ in self.wrapped:
                if w.block_name.startswith(f"L{l}."):
                    sub = folded.model.layers[l].self_attn if ".attn." in w.block_name else folded.model.layers[l].mlp
                    w.fold_into_copy(getattr(sub, attr))
        for p in folded.parameters():
            p.requires_grad_(False)
        return folded.to(self.dev).eval()

    @torch.no_grad()
    def eval_folded_loss(self, folded: Qwen3ForCausalLM) -> Tuple[float, float, float]:
        """Evaluate exact total objective (L_task + lam_ret * L_ret + ridge) on a materialized BF16 folded model."""
        tot_task = 0.0
        tot_ret = 0.0
        if self.cfg.objective == "attention":
            for bi, (ids, am) in enumerate(self.att_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                z_box: Dict[int, torch.Tensor] = {}
                with ExitStack() as stk:
                    for l in self.tgt_ls:
                        stk.callback(folded.model.layers[l].input_layernorm.register_forward_hook(
                            lambda _m, _i, o, li=l: z_box.__setitem__(li, o)).remove)
                    folded(ids_d, attention_mask=am_d, use_cache=False)
                sc_map = {l: GN.group_scores(folded, l, z_box[l], am_d, self.student_by_l[l]) for l in self.tgt_ls}
                att_l = sum(
                    self.lw_of[l] * GN.bos_nonsink_kl_and_fisher(sc_map[l], self.pT_cache[bi][l].to(self.dev), am_d)[0]
                    for l in self.tgt_ls
                )
                tot_task += float(((att_l / self.w_sum) / self.n_att).item())
        elif self.cfg.objective == "donor_logit_kl":
            for bi, (ids, am) in enumerate(self.logit_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                pD = self.pD_log_cache[bi].to(self.dev)
                lg = folded(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
                lp = F.log_softmax(lg, dim=-1)
                tot_task += float(((pD * (pD.clamp_min(1e-9).log() - lp)).sum(dim=-1).mean() / self.n_logit).item())

        for gb in self.ret_batches:
            ids_d, am_d = gb.input_ids.to(self.dev), gb.attention_mask.to(self.dev)
            z = folded(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
            rl, _, _ = RO.retention_loss_and_cvp(self.cfg.retention_mode, z, gb, dz=None, kd_beta=self.cfg.kd_beta)
            tot_ret += float(rl.item())

        # True folded delta ridge norm
        reg = 0.0
        for l in self.cfg.active_layers:
            for _, attr, w, _ in self.wrapped:
                if w.block_name.startswith(f"L{l}."):
                    sub_f = folded.model.layers[l].self_attn if ".attn." in w.block_name else folded.model.layers[l].mlp
                    sub_0 = self.m_exp_ref.model.layers[l].self_attn if ".attn." in w.block_name else self.m_exp_ref.model.layers[l].mlp
                    wf = getattr(sub_f, attr).weight.float()
                    w0 = getattr(sub_0, attr).weight.float()
                    diff = (wf[w.start:] - w0[w.start:]) if w.axis == "rows" else (wf[:, w.start:] - w0[:, w.start:])
                    reg += 0.5 * self.cfg.gamma_ridge * float(diff.pow(2).sum().item())
        return tot_task + self.cfg.lam_ret * tot_ret + reg, tot_task, tot_ret


def solve_pcg(
    matvec: Callable[[List[torch.Tensor]], List[torch.Tensor]],
    rhs: List[torch.Tensor],
    inv_M: List[float],
    rtol: float = 1e-2,
    max_iters: int = 24,
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    """Preconditioned Conjugate Gradient with relative residual stopping and explicit exit logging."""
    x = [torch.zeros_like(b) for b in rhs]
    r = [b.clone() for b in rhs]
    b_norm = _norm_list(rhs)
    if b_norm < 1e-12:
        return x, {"exit": "zero_grad", "iters": 0, "rel_res": 0.0, "b_norm": b_norm}
    z = [ri * m for ri, m in zip(r, inv_M)]
    p = [zi.clone() for zi in z]
    rz_old = _dot_list(r, z)
    exit_reason = "budget"
    rel_res = 1.0
    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        Ap = matvec(p)
        pAp = _dot_list(p, Ap)
        if pAp <= 1e-12 * max(_dot_list(p, p), 1e-12):
            exit_reason = "non_pos_curv"
            break
        alpha = rz_old / pAp
        for xi, pi in zip(x, p):
            xi.add_(pi, alpha=alpha)
        for ri, api in zip(r, Ap):
            ri.add_(api, alpha=-alpha)
        r_norm = _norm_list(r)
        rel_res = r_norm / b_norm
        if rel_res <= rtol:
            exit_reason = "converged"
            break
        z = [ri * m for ri, m in zip(r, inv_M)]
        rz_new = _dot_list(r, z)
        beta = rz_new / max(rz_old, 1e-30)
        for pi, zi in zip(p, z):
            pi.mul_(beta).add_(zi)
        rz_old = rz_new
    return x, {"exit": exit_reason, "iters": iters_done, "rel_res": rel_res, "b_norm": b_norm}


def compile_quiet_lane_gn_v2(
    m_exp: Qwen3ForCausalLM,
    mR: Qwen3ForCausalLM,
    mD: Optional[Qwen3ForCausalLM],
    att_batches: Sequence[GN.Batch],
    ret_group_batches: Sequence[RO.RetentionGroupBatch],
    target_groups: Sequence[GN.HeadSel],
    cfg: QuietLaneGNConfig,
    logit_batches: Optional[Sequence[GN.Batch]] = None,
    teacher_att_cache: Optional[List[Dict[int, torch.Tensor]]] = None,
    log: Callable[[str], None] = print,
) -> QuietLaneGNResult:
    """Run the repaired deterministic quiet-lane Gauss-Newton compiler with full trial logging."""
    t_start = time.time()
    prob = QuietLaneProblem(
        m_exp=m_exp, mR=mR, mD=mD,
        att_batches=att_batches, ret_group_batches=ret_group_batches,
        target_groups=target_groups, cfg=cfg,
        logit_batches=logit_batches, teacher_att_cache=teacher_att_cache,
    )

    # Track best folded-BF16 feasible snapshot
    best_snap = prob.snapshot()
    best_folded_loss = float("inf")
    if cfg.check_folded_bf16:
        f0 = prob.materialize_folded_model(dtype=cfg.bf16_dtype)
        best_folded_loss, _, _ = prob.eval_folded_loss(f0)
        del f0

    history: List[Dict[str, Any]] = []
    tau = cfg.tau_init

    for k in range(cfg.gn_steps):
        if cfg.schedule == "alternating":
            if k == 0:
                subset = "out"
            elif k == 1:
                subset = "in"
            else:
                subset = "all"
        else:
            subset = "all"
        idxs = prob.active_indices(subset)
        if not idxs:
            idxs = prob.active_indices("all")

        loss0, task0, ret0, reg0, g_list, diag0 = prob.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
        g_norm = _norm_list(g_list)
        block_gnorms = {prob.block_names[i]: round(float(g.norm().item()), 6) for i, g in zip(idxs, g_list)}
        scales = prob.estimate_block_jacobi_scales(idxs)

        snap0 = prob.snapshot()
        trials: List[Dict[str, Any]] = []
        accepted = False

        for trial_idx in range(cfg.max_lm_trials):
            def _damped_mv(v_in: List[torch.Tensor]) -> List[torch.Tensor]:
                hv = prob.exact_ggn_vp(idxs, v_in, include_ridge=True)
                for j, sc in enumerate(scales):
                    hv[j].add_(v_in[j], alpha=tau * sc)
                return hv

            inv_M = [1.0 / (sc + tau * sc) for sc in scales]
            rhs = [-gi for gi in g_list]
            s_vec, cg_info = solve_pcg(_damped_mv, rhs, inv_M, rtol=cfg.cg_rtol, max_iters=cfg.max_cg_iters)
            g_dot_s = _dot_list(g_list, s_vec)
            Hs = prob.exact_ggn_vp(idxs, s_vec, include_ridge=True)
            sHs = _dot_list(s_vec, Hs)
            pred_red = -g_dot_s - 0.5 * sHs
            s_norm = _norm_list(s_vec)

            if g_dot_s >= 0.0 or pred_red <= 1e-12:
                trials.append({
                    "trial": trial_idx, "tau": tau, "status": "non_descent",
                    "g_dot_s": g_dot_s, "pred_red": pred_red, "s_norm": s_norm, "cg": cg_info,
                })
                tau = min(cfg.tau_max, tau * 4.0)
                continue

            # Trust-region step + optional backtracking halving if full step fails rho_accept
            step_alpha = 1.0
            trial_accepted = False
            for ls_i in range(4):
                prob.restore(snap0)
                prob.apply_step(idxs, s_vec, alpha=step_alpha)
                loss1, task1, ret1, reg1, _, _ = prob.eval_loss_and_grad(need_grad=False, active_idxs=idxs)
                actual_red = loss0 - loss1
                pred_scaled = -step_alpha * g_dot_s - 0.5 * (step_alpha ** 2) * sHs
                rho = actual_red / max(pred_scaled, 1e-12)
                t_rec = {
                    "trial": trial_idx, "ls": ls_i, "tau": tau, "alpha": step_alpha,
                    "loss0": loss0, "loss1": loss1, "task1": task1, "ret1": ret1, "reg1": reg1,
                    "actual_red": actual_red, "pred_red": pred_scaled, "rho": rho,
                    "s_norm": s_norm * step_alpha, "cg": cg_info,
                }
                if actual_red > 0.0 and rho >= cfg.rho_accept:
                    t_rec["status"] = "accepted"
                    if cfg.check_folded_bf16:
                        f_cand = prob.materialize_folded_model(dtype=cfg.bf16_dtype)
                        floss, ftask, fret = prob.eval_folded_loss(f_cand)
                        t_rec["folded_loss"] = floss
                        t_rec["folded_task"] = ftask
                        t_rec["folded_ret"] = fret
                        t_rec["fold_gap"] = floss - loss1
                        if floss < best_folded_loss:
                            best_folded_loss = floss
                            best_snap = prob.snapshot()
                        del f_cand
                    else:
                        best_snap = prob.snapshot()
                    trials.append(t_rec)
                    trial_accepted = True
                    accepted = True
                    if step_alpha == 1.0 and rho >= cfg.rho_good:
                        tau = max(cfg.tau_min, tau * 0.5)
                    elif rho < 0.25:
                        tau = min(cfg.tau_max, tau * 2.0)
                    log(f"    [QL-GNv2 {k+1}/{cfg.gn_steps} {subset:3s}] tau={t_rec['tau']:.4f} a={step_alpha:.2f} "
                        f"rho={rho:.2f} cg={cg_info['iters']}({cg_info['exit']}) | "
                        f"loss {loss0:.4f}->{loss1:.4f} (task {task0:.4f}->{task1:.4f}, ret {ret0:.4f}->{ret1:.4f})")
                    break
                else:
                    t_rec["status"] = "rejected_ls"
                    trials.append(t_rec)
                    step_alpha *= 0.5

            if trial_accepted:
                break
            prob.restore(snap0)
            tau = min(cfg.tau_max, tau * 4.0)

        history.append({
            "step": k + 1, "subset": subset, "accepted": accepted,
            "loss0": loss0, "task0": task0, "ret0": ret0, "reg0": reg0,
            "g_norm": g_norm, "block_gnorms": block_gnorms, "scales": [round(s, 6) for s in scales],
            "trials": trials, "ret_diag0": diag0["ret_groups"],
        })
        if not accepted:
            prob.restore(snap0)
            if k < 2 and cfg.schedule == "alternating":
                # Do not terminate prematurely if a single alternating sub-block was stationary
                continue
            break

    # Restore best folded-feasible snapshot and fold cleanly
    prob.restore(best_snap)
    deltas = {w.block_name: w.delta.detach().cpu().clone() for _, _, w, _ in prob.wrapped}
    folded_final = prob.materialize_folded_model(dtype=next(m_exp.parameters()).dtype)
    GN.free_cache(prob.dev)
    return QuietLaneGNResult(
        model=folded_final,
        fp32_deltas=deltas,
        history=history,
        config={
            "active_layers": list(cfg.active_layers),
            "edit_head_lane": cfg.edit_head_lane,
            "edit_mlp_lane": cfg.edit_mlp_lane,
            "objective": cfg.objective,
            "target_mode": cfg.target_mode,
            "retention_mode": cfg.retention_mode,
            "schedule": cfg.schedule,
            "gamma_ridge": cfg.gamma_ridge,
            "lam_ret": cfg.lam_ret,
            "use_block_jacobi": cfg.use_block_jacobi,
        },
        total_matvecs=prob.matvec_count,
        total_sec=round(time.time() - t_start, 2),
    )


def verify_jvp_vjp_and_symmetry(prob: QuietLaneProblem, seed: int = 12345) -> Dict[str, float]:
    """Verify exact JVP/VJP adjoint identity and GGN symmetry u^T H v = v^T H u on fixed random probes."""
    idxs = prob.active_indices("all")
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    u = [torch.randn(prob.params[i].shape, generator=g_cpu, dtype=torch.float32).to(prob.dev) for i in idxs]
    v = [torch.randn(prob.params[i].shape, generator=g_cpu, dtype=torch.float32).to(prob.dev) for i in idxs]

    # 1. GGN symmetry: u^T H v vs v^T H u
    Hv = prob.exact_ggn_vp(idxs, v, include_ridge=True)
    Hu = prob.exact_ggn_vp(idxs, u, include_ridge=True)
    uHv = _dot_list(u, Hv)
    vHu = _dot_list(v, Hu)
    sym_rel_err = abs(uHv - vHu) / max(abs(uHv), abs(vHu), 1e-12)

    # 2. Positivity of damped curvature: v^T H v > 0
    vHv = _dot_list(v, Hv)

    # 3. Direct JVP/VJP adjoint identity on first available batch
    adj_rel_err = 0.0
    if prob.ret_batches:
        gb = prob.ret_batches[0]
        ids_d, am_d = gb.input_ids.to(prob.dev), gb.attention_mask.to(prob.dev)
        prim, jv = prob.exact_jvp_logits(ids_d, am_d, idxs, v, slice_mode="shifted")
        w_out = torch.randn(prim.shape, generator=g_cpu, dtype=torch.float32).to(prob.dev)
        lhs = float((w_out * jv).sum().item())
        for p in prob.params:
            if p.grad is not None:
                p.grad.zero_()
        lg = prob.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float()
        (w_out * lg).sum().backward()
        jtw = [prob.params[i].grad.detach().clone() if prob.params[i].grad is not None else torch.zeros_like(v[k])
               for k, i in enumerate(idxs)]
        rhs = _dot_list(v, jtw)
        adj_rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)

    return {
        "uHv": uHv,
        "vHu": vHu,
        "ggn_symmetry_rel_err": sym_rel_err,
        "vHv": vHv,
        "jvp_vjp_adjoint_rel_err": adj_rel_err,
    }


def replay_step_diagnostic(
    prob: QuietLaneProblem,
    doses: Sequence[float] = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125),
    tau: float = 0.10,
) -> Dict[str, Any]:
    """Astra's Stage-1 replay diagnostic: from the current immutable snapshot, compare PCG direction vs
    normalized -g across a dose grid in both FP32 eager and materialized folded BF16."""
    idxs = prob.active_indices("all")
    snap = prob.snapshot()
    loss0, task0, ret0, reg0, g_list, _ = prob.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
    g_norm = _norm_list(g_list)
    scales = prob.estimate_block_jacobi_scales(idxs)

    def _mv(v_in: List[torch.Tensor]) -> List[torch.Tensor]:
        hv = prob.exact_ggn_vp(idxs, v_in, include_ridge=True)
        for j, sc in enumerate(scales):
            hv[j].add_(v_in[j], alpha=tau * sc)
        return hv

    inv_M = [1.0 / (sc + tau * sc) for sc in scales]
    s_cg, cg_info = solve_pcg(_mv, [-gi for gi in g_list], inv_M, rtol=prob.cfg.cg_rtol, max_iters=prob.cfg.max_cg_iters)
    s_neg_g = [-gi / max(g_norm, 1e-12) * max(_norm_list(s_cg), 1e-3) for gi in g_list]

    grid: Dict[str, List[Dict[str, float]]] = {"pcg": [], "neg_g": []}
    for name, direction in [("pcg", s_cg), ("neg_g", s_neg_g)]:
        for a in doses:
            prob.restore(snap)
            prob.apply_step(idxs, direction, alpha=a)
            l_fp32, t_fp32, r_fp32, _, _, _ = prob.eval_loss_and_grad(need_grad=False, active_idxs=idxs)
            f_bf16 = prob.materialize_folded_model(dtype=prob.cfg.bf16_dtype)
            l_bf16, t_bf16, r_bf16 = prob.eval_folded_loss(f_bf16)
            del f_bf16
            grid[name].append({
                "dose": float(a),
                "fp32_loss": l_fp32, "fp32_delta": l_fp32 - loss0, "fp32_task": t_fp32, "fp32_ret": r_fp32,
                "bf16_loss": l_bf16, "bf16_delta": l_bf16 - loss0, "bf16_task": t_bf16, "bf16_ret": r_bf16,
            })
    prob.restore(snap)
    return {
        "loss0": loss0, "task0": task0, "ret0": ret0, "reg0": reg0,
        "g_norm": g_norm, "cg_info": cg_info,
        "block_gnorms": {prob.block_names[i]: float(g.norm().item()) for i, g in zip(idxs, g_list)},
        "grid": grid,
    }
