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
  7. Exact frozen-prefix / suffix caching (`QuietLaneGNConfig.use_prefix_cache`, default on). Every decoder layer below
     the first one holding a trainable parameter or wrapped slice (and `embed_tokens`) is frozen during a solve, so the
     residual entering that layer -- together with the exact causal mask, rotary (cos, sin) and position arguments
     Qwen3 hands each decoder layer -- is captured ONCE per batch from the legacy forward call itself and replayed.
     Attention batches stop at the last target layer's `input_layernorm` (no later layer, no final norm, no lm_head);
     last-token logit batches apply `norm` + `lm_head` to that one row only. Attention and retention ("shifted") values
     are bit-identical to the legacy full forward; last-token logits differ only by GEMM rounding. Every cached batch
     is replay-checked against its reference forward when built, and the cache turns itself off (exact legacy
     fallback, RuntimeWarning) on any mismatch or unsupported structure. `eval_folded_loss` keeps the full forward of
     the folded (deployed) model on purpose: an FP32 prefix would not be that model's prefix.
  8. Selectable JVP engine (`QuietLaneGNConfig.jvp_mode`): "forward_ad" (exact forward-mode AD; what "auto" means on
     CUDA/CPU and, until benchmarked otherwise, on MPS), "double_reverse" (exact VJP-of-VJP), "central_fd" (FP32 central
     differences; NOT exact, see AUTO_JVP_MODE_MPS). `benchmark_jvp_modes` times them and re-runs the exactness checks.
  9. Single-pass GGN (`QuietLaneGNConfig.single_pass_ggn`, default on; forward_ad engine only). `exact_ggn_vp` used to
     run two primal forwards per batch: the detached dual forward of the JVP, then a second graph-building forward for
     the VJP. It now runs ONE grad-enabled forward-AD traversal per batch: `unpack_dual` gives the primal with its reverse
     graph to `self.params` intact plus the detached tangent, the backward runs after the dual level has closed (no
     dual tensor ever reaches reverse autograd), and the primal values are those of the two-pass path bit for bit (same
     ops, same kernels). Retention batches stop at the frozen lm_head input and stream head + curvature per position
     chunk, g_h = (C[dh W^T]) W (`RO.retention_head_cvp`); modes with an active set or mask still read the exact full-row
     logits, so guard active sets / segment interiors are unchanged. Cost: the forward also records the tangent
     computation's reverse graph (freed when the forward returns) against one fewer primal forward, one fewer
     vocabulary GEMM and no (B, T-1, V) tangent / curvature tensors; set False when memory-bound. Subclasses that
     override a JVP / forward hook, and the double_reverse / central_fd engines, keep the two-pass path. Curvature is
     curvature-only throughout (`RO.retention_cvp_only`: no retention loss, no diagnostics, no stock reference copy for
     forward_kl) and the routing weights / BOS masks are built once per batch (`_att_route`), not per matvec.
 10. Reusable folded workspace: the folded-BF16 checks of `compile_quiet_lane_gn_v2` (and `replay_step_diagnostic`) fold
     into ONE persistent copy (`materialize_folded_model(..., reuse_workspace=True)`), restoring each written region to
     its immutable initial value and re-folding in the canonical order (overlapping seam / lane blocks included), so the
     folded weights -- hence every folded loss and the selected checkpoint -- are bit-identical to a fresh deepcopy. The
     returned model is always a fresh, independently owned fold.
 11. Batched host syncs: `_dot_list` / `_norm_list`, the probe traces, block gradient norms and the folded ridge stack
     their per-block scalars on device and transfer them once, then sum in the original order in Python double.
 12. CUDA FP32 GEMM policy (`QuietLaneGNConfig.cuda_fp32_precision`, default "tf32"): `compile_quiet_lane_gn_v2` scopes
     cuBLAS / cuDNN TF32 with `cuda_fp32_precision(...)`, restores the previous global policy on exit and records it in
     `res.config`. No-op on CPU / MPS. Elementwise ops, reductions, (log-)softmax, PCG vectors, dot products and
     trust-ratio bookkeeping are FP32 regardless; only FP32 GEMM / conv inputs are rounded to TF32 on Ampere+.
"""
from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import time
import warnings
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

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
def _host_floats(ts: Sequence[torch.Tensor]) -> List[float]:
    """Python floats of 0-dim tensors with ONE device->host transfer instead of one `.item()` sync per tensor. The values
    equal `[float(t.item()) for t in ts]` exactly (stack copies them, `tolist` converts exactly to double)."""
    ts = list(ts)
    if not ts:
        return []
    try:
        return [float(x) for x in torch.stack(ts).tolist()]
    except (RuntimeError, TypeError):          # mixed devices: per-tensor transfer, same values
        return [float(t.item()) for t in ts]


def _dot_list(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    """sum_i <a_i, b_i>: per-block device sums, ONE host transfer (was one sync per block, 84 for a 12-layer lane), then
    summed in block order in Python double -- the same value as the per-block `.item()` loop it replaces."""
    return sum(_host_floats([(x * y).sum() for x, y in zip(a, b)]))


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


# ------------------------------------------------------------------------------------------------ JVP engine selection
JVP_MODES: Tuple[str, ...] = ("auto", "forward_ad", "double_reverse", "central_fd")

# What jvp_mode="auto" means on Apple-Silicon MPS. CUDA and CPU ALWAYS resolve "auto" to "forward_ad" (exact analytical
# forward-mode JVP). On MPS "forward_ad" is exact as well: PyTorch 2.15 has no MPS forward-AD rule for aten::linear, so
# F.linear is routed through torch.matmul (which has one) for the duration of each JVP. It stays the MPS default until
# `benchmark_jvp_modes` has been run on the real lane on MPS:
#   * switch this to "double_reverse" if that is faster there -- it is exact too (VJP-of-VJP, no patch, more memory);
#   * "central_fd" is deliberately NOT eligible: in FP32 its error is dominated by rounding, not by the O(eps^2)
#     truncation term. Rounding the perturbed parameters alone costs ~3.5e-8 * ||theta|| / fd_eps relative error, and
#     forward rounding adds ~u_eff * ||f|| / (fd_eps * ||J v_hat||): ~1e-4..1e-3 relative on Qwen3-0.6B lanes at the
#     default fd_eps=1e-3, so it cannot guarantee the 1e-4 adjoint / symmetry bar of `verify_jvp_vjp_and_symmetry`.
AUTO_JVP_MODE_MPS: str = "forward_ad"


def resolve_jvp_mode(mode: Optional[str], device: Any) -> str:
    """Concrete JVP engine for `QuietLaneGNConfig.jvp_mode` on `device` (see AUTO_JVP_MODE_MPS for "auto")."""
    m = "auto" if mode is None else str(mode)
    if m not in JVP_MODES:
        raise ValueError(f"jvp_mode must be one of {JVP_MODES}, got {mode!r}")
    if m != "auto":
        return m
    return AUTO_JVP_MODE_MPS if torch.device(device).type == "mps" else "forward_ad"


def _linear_via_matmul(input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """F.linear computed through torch.matmul, whose forward-AD rule exists on MPS (aten::linear's does not)."""
    out = torch.matmul(input, weight.t())
    return out + bias if bias is not None else out


@contextmanager
def _forward_ad_linear_patch(enabled: bool) -> Iterator[None]:
    """Temporarily route F.linear (nn.Linear, ActiveSliceLinear, seam wrappers, ...) through `_linear_via_matmul`."""
    if not enabled:
        yield
        return
    orig = F.linear
    F.linear = _linear_via_matmul
    try:
        yield
    finally:
        F.linear = orig


def _slice_seq(x: torch.Tensor, slice_mode: Optional[str]) -> torch.Tensor:
    """Sequence slicing shared by every logit consumer: "shifted" -> [:, :-1], "last" -> [:, -1], anything else -> all."""
    if slice_mode == "shifted":
        return x[:, :-1]
    if slice_mode == "last":
        return x[:, -1]
    return x


def _device_sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b|, counting positions that are NaN in both or the same infinity in both as equal."""
    a, b = a.detach().float(), b.detach().float()
    if a.numel() == 0:
        return 0.0
    same = (torch.isnan(a) & torch.isnan(b)) | (torch.isinf(a) & (a == b))
    return float(torch.where(same, torch.zeros_like(a), (a - b).abs()).max().item())


def _finite_abs_max(b: torch.Tensor) -> float:
    fin = b.detach().float()
    fin = fin[torch.isfinite(fin)]
    return float(fin.abs().max().item()) if fin.numel() else 0.0


# ------------------------------------------------------------------------------------------------ CUDA FP32 GEMM policy
CUDA_FP32_PRECISIONS: Tuple[str, ...] = ("tf32", "ieee", "inherit")


def _read_cuda_tf32() -> Optional[Dict[str, Any]]:
    """The process-wide CUDA TF32 policy, read through ONE API family: the legacy booleans the repo's other runners set
    (`allow_tf32`; their setters keep PyTorch's legacy and per-backend precision state consistent), or, where those are
    gone / refuse, the per-backend `fp32_precision` strings. None if neither exists."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                        # the legacy API is deprecated in newer PyTorch
        try:
            return {"api": "allow_tf32", "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                    "cudnn": bool(torch.backends.cudnn.allow_tf32)}
        except (AttributeError, RuntimeError):
            pass
        try:
            return {"api": "fp32_precision", "matmul": str(torch.backends.cuda.matmul.fp32_precision),
                    "cudnn_conv": str(torch.backends.cudnn.conv.fp32_precision),
                    "cudnn_rnn": str(torch.backends.cudnn.rnn.fp32_precision)}
        except (AttributeError, RuntimeError):
            return None


def _write_cuda_tf32(state: Dict[str, Any]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if state["api"] == "allow_tf32":
            torch.backends.cuda.matmul.allow_tf32 = bool(state["matmul"])
            torch.backends.cudnn.allow_tf32 = bool(state["cudnn"])
        else:
            torch.backends.cuda.matmul.fp32_precision = state["matmul"]
            torch.backends.cudnn.conv.fp32_precision = state["cudnn_conv"]
            torch.backends.cudnn.rnn.fp32_precision = state["cudnn_rnn"]


def _tf32_mode(state: Dict[str, Any]) -> str:
    if state["api"] == "allow_tf32":
        return "tf32" if state["matmul"] else "ieee"
    return str(state["matmul"])


@contextmanager
def cuda_fp32_precision(mode: Optional[str], device: Any = "cuda") -> Iterator[Dict[str, Any]]:
    """Scope the CUDA FP32 GEMM policy of cuBLAS matmuls and cuDNN convs / RNNs: "tf32" (TF32 tensor cores: FP32 storage,
    GEMM inputs rounded to a 10-bit mantissa, ~2x+ end-to-end on A100 / H100 GEMM-bound work) or "ieee" (true FP32).
    "inherit" / None leaves the global policy untouched. The previous policy is restored on exit (also on error).

    No-op off CUDA (CPU / MPS have no such switch). Elementwise ops, reductions, (log-)softmax, PCG vectors, dot products
    and trust-ratio bookkeeping are FP32 under either policy. Yields a JSON-able record of what was requested, what is
    active, the API family used and the device name (`compile_quiet_lane_gn_v2` stores it in `res.config`)."""
    m = "inherit" if mode is None else str(mode).lower()
    if m not in CUDA_FP32_PRECISIONS:
        raise ValueError(f"cuda_fp32_precision must be one of {CUDA_FP32_PRECISIONS}, got {mode!r}")
    dev = torch.device(device)
    info: Dict[str, Any] = {"requested": m, "device": str(dev), "applied": False}
    if dev.type != "cuda":
        info.update(mode="native", device_name=dev.type, note="CUDA-only switch: no effect on this device")
        yield info
        return
    try:
        info["device_name"] = torch.cuda.get_device_name(dev)
    except Exception:  # noqa: BLE001 -- the name is provenance only
        info["device_name"] = str(dev)
    prev = _read_cuda_tf32()
    if prev is None:
        info.update(mode="unknown", error="no CUDA TF32 control API found; the global policy is left as is")
        warnings.warn(f"cuda_fp32_precision: {info['error']}", RuntimeWarning, stacklevel=3)
        yield info
        return
    info.update(api=prev["api"], previous=_tf32_mode(prev))
    if m == "inherit":
        info["mode"] = _tf32_mode(prev)
        yield info
        return
    want = dict(prev)
    if prev["api"] == "allow_tf32":
        want.update(matmul=(m == "tf32"), cudnn=(m == "tf32"))
    else:
        want.update(matmul=m, cudnn_conv=m, cudnn_rnn=m)
    try:
        _write_cuda_tf32(want)
    except Exception as exc:  # noqa: BLE001 -- refuse cleanly: run on the unchanged global policy
        try:
            _write_cuda_tf32(prev)
        except Exception:  # noqa: BLE001
            pass
        info.update(mode=_tf32_mode(prev), error=f"could not set {m}: {type(exc).__name__}: {exc}")
        warnings.warn(f"cuda_fp32_precision: {info['error']}", RuntimeWarning, stacklevel=3)
        yield info
        return
    try:
        info.update(applied=True, mode=_tf32_mode(_read_cuda_tf32() or want))
        yield info
    finally:
        try:
            _write_cuda_tf32(prev)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"cuda_fp32_precision: could not restore the previous CUDA TF32 policy {prev}: {exc}",
                          RuntimeWarning, stacklevel=3)


# ------------------------------------------------------------------------------------------------ exact frozen-prefix cache
PREFIX_SELFCHECK_RTOL = 1e-5      # replay vs reference forward (the replay is op-for-op, so expect exactly 0)


@dataclass(eq=False)
class PrefixCacheEntry:
    """Exact frozen-prefix state of ONE batch (module docstring item 7).

    `h_start` is the FP32 residual stream entering `mc.model.layers[start]`, captured from the very call the legacy
    path makes, `mc(ids, attention_mask=am, use_cache=False)`. `layer_args` / `layer_kwargs` are the exact extra
    positional / keyword arguments `Qwen3Model.forward` passed to each decoder layer `start..stop` for this batch (4-D
    causal + padding mask, rotary `position_embeddings` (cos, sin), `position_ids`, `cache_position`, ...), cloned at
    capture time. Replaying `layers[start..stop]` from `h_start` with them repeats the legacy computation op for op;
    nothing below `start` holds a trainable parameter, so none of it can change during a solve."""
    kind: str                                   # "att" | "logit" | "ret"
    start: int
    stop: int                                   # last decoder layer whose call arguments are cached (inclusive)
    h_start: torch.Tensor
    layer_args: Dict[int, Tuple[Any, ...]]
    layer_kwargs: Dict[int, Dict[str, Any]]
    src_ids: torch.Tensor                       # the batch tensors this entry was built from (identity lookup key)
    src_am: torch.Tensor
    selfcheck_max_abs: float = 0.0

    def nbytes(self) -> int:
        seen: Dict[int, int] = {}

        def _walk(o: Any) -> None:
            if isinstance(o, torch.Tensor):
                seen[id(o)] = o.numel() * o.element_size()
            elif isinstance(o, (tuple, list)):
                for x in o:
                    _walk(x)
            elif isinstance(o, dict):
                for x in o.values():
                    _walk(x)

        _walk(self.h_start)
        _walk(list(self.layer_args.values()))
        _walk(list(self.layer_kwargs.values()))
        return int(sum(seen.values()))


@dataclass
class _PrefixPlan:
    signature: Tuple[Any, ...]
    enabled: bool
    reason: str
    start: int = -1          # first decoder layer holding a trainable parameter / wrapped slice (the frozen boundary)
    att_start: int = -1      # min(start, first target layer): attention batches must reach every target layer
    att_end: int = -1        # last target layer (attention batches stop right after its input_layernorm)
    n_layers: int = 0


_PASSTHROUGH_ARG_TYPES = (bool, int, float, str, torch.dtype, torch.device, torch.Size)
_PREFIX_HOOK_SUPPORT: Dict[Tuple[type, str], bool] = {}


def _clone_call_args(obj: Any, memo: Dict[int, Tuple[Any, Any]]) -> Any:
    """Detached clones of decoder-layer call arguments (each tensor cloned once, sharing preserved). Anything that could
    carry state from one call to the next (e.g. a KV `Cache` object) raises TypeError, which disables the prefix cache."""
    if obj is None or isinstance(obj, _PASSTHROUGH_ARG_TYPES):
        return obj
    if isinstance(obj, torch.Tensor):
        if id(obj) not in memo:
            memo[id(obj)] = (obj, obj.detach().clone())      # keep the original alive so its id cannot be reused
        return memo[id(obj)][1]
    if isinstance(obj, tuple):
        items = [_clone_call_args(x, memo) for x in obj]
        return type(obj)(*items) if hasattr(obj, "_fields") else tuple(items)
    if isinstance(obj, list):
        return [_clone_call_args(x, memo) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_call_args(v, memo) for k, v in obj.items()}
    raise TypeError(f"unsupported decoder-layer call argument of type {type(obj).__name__}")


def _has_kwarg(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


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
    # --- Phase D Stage 2 additions (defaults keep legacy semantics; chunking does not change the math) ---
    guard_granularity: str = "group"        # "group" (legacy group-mean one-sided guard) | "token" (per-token guard)
    ret_chunk_elems: int = 1 << 24          # max vocab elems per retention temporary (~64 MB FP32); 0 = legacy dense
    # --- Solver speedups (module docstring items 7-8). Configs pickled before these fields existed read as legacy. ---
    use_prefix_cache: bool = True           # exact frozen-prefix cache + suffix / lm_head skipping; False = full forwards
    jvp_mode: str = "auto"                  # "auto" | "forward_ad" | "double_reverse" | "central_fd" (resolve_jvp_mode)
    fd_eps: float = 1e-3                    # central_fd only: parameter-space step NORM, theta +/- (fd_eps / ||v||) v
    # --- Perf speedups (module docstring items 9-12). Same curvature to FP32 rounding, same active sets. ---
    single_pass_ggn: bool = True            # exact_ggn_vp: ONE grad-enabled dual forward per batch + streamed lm_head
    cuda_fp32_precision: str = "tf32"       # compile_quiet_lane_gn_v2 CUDA GEMM policy: "tf32" | "ieee" | "inherit"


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
        resolve_jvp_mode(getattr(cfg, "jvp_mode", "auto"), self.dev)      # fail fast on an unknown jvp_mode
        # Exact frozen-prefix cache: planned and filled lazily on first use, so subclasses that wrap more modules after
        # this __init__ (SeamProblem) are covered. Subclasses that skip this __init__ (NativeMLPProblem, LoRAProblem)
        # get the same behaviour because every accessor goes through self.__dict__ with defaults.
        self._pfx_plan: Optional[_PrefixPlan] = None
        self._pfx_cache: Dict[Tuple[str, int], PrefixCacheEntry] = {}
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

    def _ret_kwargs(self) -> Dict[str, Any]:
        """Retention-objective options (getattr keeps configs pickled before these fields existed working)."""
        return {
            "guard_granularity": getattr(self.cfg, "guard_granularity", "group"),
            "chunk_elems": int(getattr(self.cfg, "ret_chunk_elems", 0) or 0) or None,
        }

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

    # ---------------------------------------------------------------- Speedup A: exact frozen-prefix cache
    def _prefix_signature(self) -> Tuple[Any, ...]:
        return (id(self.mc), tuple(id(w) for _, _, w, _ in self.wrapped), tuple(id(p) for p in self.params),
                tuple(int(l) for l in getattr(self, "tgt_ls", ())))

    def _prefix_plan(self) -> _PrefixPlan:
        """Frozen boundary of the CURRENT structure; re-planned (and the cache emptied) whenever the wrapped slices, the
        parameter list, the target layers or `mc` itself change."""
        sig = self._prefix_signature()
        plan = self.__dict__.get("_pfx_plan")
        if plan is None or plan.signature != sig:
            plan = self._make_prefix_plan(sig)
            self.__dict__["_pfx_plan"] = plan
            self.__dict__["_pfx_cache"] = {}
            if not plan.enabled:
                warnings.warn(f"QuietLaneProblem: exact prefix cache off ({plan.reason}); using the legacy full forward.",
                              RuntimeWarning, stacklevel=3)
        return plan

    def _make_prefix_plan(self, sig: Tuple[Any, ...]) -> _PrefixPlan:
        """The boundary is the first decoder layer holding ANY wrapped module, any entry of `self.params` or any
        parameter with requires_grad -- not min(cfg.active_layers): SeamProblem wraps more modules after __init__ and
        LoRAProblem keeps its trainable factors only in `self.params` (its `self.wrapped` is empty)."""
        def _off(reason: str) -> _PrefixPlan:
            return _PrefixPlan(signature=sig, enabled=False, reason=reason)

        base = getattr(self.mc, "model", None)
        layers = getattr(base, "layers", None)
        if layers is None or getattr(base, "norm", None) is None or getattr(self.mc, "lm_head", None) is None:
            return _off("model has no model.layers / model.norm / lm_head")
        for mod in (self.mc, base):
            if mod._forward_hooks or mod._forward_pre_hooks:
                return _off("forward hooks are registered on the CausalLM / base model and a replay would bypass them")
        mod_layer: Dict[int, int] = {}
        par_layer: Dict[int, int] = {}
        for i, layer in enumerate(layers):
            for m in layer.modules():
                mod_layer[id(m)] = i
            for p in layer.parameters():
                par_layer[id(p)] = i
        hit: List[int] = []
        for _, _, w, _ in self.wrapped:
            if id(w) not in mod_layer:
                return _off(f"wrapped module {getattr(w, 'block_name', type(w).__name__)} is outside model.layers")
            hit.append(mod_layer[id(w)])
        for p in list(self.params) + [q for q in self.mc.parameters() if q.requires_grad]:
            if id(p) not in par_layer:
                return _off("a trainable parameter lives outside model.layers (embeddings / final norm / lm_head)")
            hit.append(par_layer[id(p)])
        if not hit:
            return _off("no trainable parameter found inside model.layers")
        start = min(hit)
        tgt = sorted(int(l) for l in getattr(self, "tgt_ls", ()))
        return _PrefixPlan(signature=sig, enabled=True, reason="ok", start=start,
                           att_start=min([start] + tgt[:1]), att_end=tgt[-1] if tgt else -1, n_layers=len(layers))

    def _prefix_entry(self, kind: str, bi: int, ids: torch.Tensor, am: torch.Tensor) -> Optional[PrefixCacheEntry]:
        """Cached prefix of batch `bi` of `kind` ("att" | "logit" | "ret"), built on first use. None -> legacy path."""
        if not bool(getattr(self.cfg, "use_prefix_cache", False)):
            return None
        plan = self._prefix_plan()
        if not plan.enabled:
            return None
        if kind == "att":
            if plan.att_end < 0:
                return None
            start, stop = plan.att_start, plan.att_end - 1
        else:
            start, stop = plan.start, plan.n_layers - 1
        cache = self.__dict__.setdefault("_pfx_cache", {})
        key = (kind, int(bi))
        e = cache.get(key)
        if e is not None and e.src_ids is ids and e.src_am is am and e.start == start and e.stop == stop:
            return e
        e = self._build_prefix_entry(kind, ids, am, start, stop)
        if e is not None:
            cache[key] = e
        return e

    def _att_prefix(self, hooks: Sequence[str], bi: int, ids: torch.Tensor,
                    am: torch.Tensor) -> Optional[PrefixCacheEntry]:
        """Attention-batch prefix, only built when at least one of `hooks` will actually receive it."""
        if not any(self._accepts_prefix(h) for h in hooks):
            return None
        return self._prefix_entry("att", bi, ids, am)

    @torch.no_grad()
    def _build_prefix_entry(self, kind: str, ids: torch.Tensor, am: torch.Tensor, start: int,
                            stop: int) -> Optional[PrefixCacheEntry]:
        """Capture one batch's frozen prefix from the legacy forward call itself, then replay-check it."""
        base = self.mc.model
        layers = base.layers
        hooked = list(range(start, max(start, stop) + 1))
        memo: Dict[int, Tuple[Any, Any]] = {}
        h0: Dict[str, torch.Tensor] = {}
        got_args: Dict[int, Tuple[Any, ...]] = {}
        got_kw: Dict[int, Dict[str, Any]] = {}
        ref: Dict[Any, torch.Tensor] = {}

        def _record(l: int):
            def hook(_m, args, kwargs):
                if l not in got_kw:
                    if l == start:
                        h = args[0] if args else kwargs.get("hidden_states")
                        if isinstance(h, torch.Tensor):
                            h0["h"] = h.detach().clone()
                    got_args[l] = _clone_call_args(tuple(args[1:]), memo)
                    got_kw[l] = _clone_call_args({k: v for k, v in kwargs.items() if k != "hidden_states"}, memo)
                return None
            return hook

        def _keep(key: Any):
            def hook(_m, _inp, out):
                if key not in ref:
                    ref[key] = out.detach().clone()
                return None
            return hook

        try:
            with ExitStack() as stk:
                for l in hooked:
                    stk.callback(layers[l].register_forward_pre_hook(_record(l), with_kwargs=True).remove)
                if kind == "att":
                    for l in self.tgt_ls:
                        stk.callback(layers[l].input_layernorm.register_forward_hook(_keep(int(l))).remove)
                else:
                    stk.callback(base.norm.register_forward_hook(_keep("norm")).remove)
                self.mc(ids.to(self.dev), attention_mask=am.to(self.dev), use_cache=False)
            if "h" not in h0 or any(l not in got_kw for l in hooked):
                raise RuntimeError("the reference forward did not call every decoder layer of the cached range")
            entry = PrefixCacheEntry(kind=kind, start=start, stop=stop, h_start=h0["h"],
                                     layer_args={l: got_args[l] for l in range(start, stop + 1)},
                                     layer_kwargs={l: got_kw[l] for l in range(start, stop + 1)},
                                     src_ids=ids, src_am=am)
            err, scale = self._prefix_selfcheck(entry, ref)
        except Exception as exc:  # noqa: BLE001 -- any capture problem must fall back to the exact legacy path
            self._disable_prefix_cache(f"capture failed: {type(exc).__name__}: {exc}")
            return None
        if not err <= PREFIX_SELFCHECK_RTOL * max(1.0, scale):
            self._disable_prefix_cache(f"replay self-check failed: max|diff|={err:.3e} at scale {scale:.3e}")
            return None
        entry.selfcheck_max_abs = err
        return entry

    def _prefix_selfcheck(self, entry: PrefixCacheEntry, ref: Dict[Any, torch.Tensor]) -> Tuple[float, float]:
        """Replay `entry` and compare it with the reference forward's own tensors: (max |diff|, max |reference|)."""
        if entry.kind == "att":
            layers = self.mc.model.layers
            got: Dict[int, torch.Tensor] = {}

            def _grab(l: int):
                def hook(_m, _inp, out):
                    got.setdefault(l, out.detach())
                    return None
                return hook

            with ExitStack() as stk:
                for l in self.tgt_ls:
                    stk.callback(layers[l].input_layernorm.register_forward_hook(_grab(int(l))).remove)
                h = self._forward_from_prefix(entry, apply_norm_and_head=False)
                layers[entry.stop + 1].input_layernorm(h)
            pairs = [(got[int(l)], ref[int(l)]) for l in self.tgt_ls]
        else:
            h = self._forward_from_prefix(entry, apply_norm_and_head=False)
            pairs = [(self.mc.model.norm(h), ref["norm"])]
        return max(_max_abs_diff(a, b) for a, b in pairs), max(_finite_abs_max(b) for _, b in pairs)

    def _disable_prefix_cache(self, reason: str) -> None:
        plan = self.__dict__.get("_pfx_plan")
        if plan is not None:
            plan.enabled, plan.reason = False, reason
        self.__dict__["_pfx_cache"] = {}
        warnings.warn(f"QuietLaneProblem: exact prefix cache off ({reason}); using the legacy full forward.",
                      RuntimeWarning, stacklevel=3)

    def invalidate_prefix_cache(self) -> None:
        """Drop every cached prefix and re-plan. Call after mutating anything the cache treats as frozen (decoder layers
        below the boundary, embeddings, rotary buffers) or a cached batch tensor in place."""
        self.__dict__["_pfx_plan"] = None
        self.__dict__["_pfx_cache"] = {}

    def prefix_cache_for(self, kind: str, bi: int) -> Optional[PrefixCacheEntry]:
        """Public lookup of batch `bi` of `kind` ("att" -> att_batches, "logit" -> logit_batches, "ret" -> ret_batches),
        built if needed. Pass it as `prefix_cache=` to `exact_jvp_logits` / `exact_jvp_att_scores` / `_att_scores`."""
        if kind == "att":
            ids, am = self.att_batches[bi]
        elif kind == "logit":
            ids, am = self.logit_batches[bi]
        elif kind == "ret":
            ids, am = self.ret_batches[bi].input_ids, self.ret_batches[bi].attention_mask
        else:
            raise ValueError(f"kind must be 'att', 'logit' or 'ret', got {kind!r}")
        return self._prefix_entry(kind, bi, ids, am)

    def build_prefix_cache(self) -> Dict[str, Any]:
        """Eagerly build every prefix the current objective uses (otherwise each one is built on first use)."""
        if self.cfg.objective == "attention":
            for bi in range(len(self.att_batches)):
                self.prefix_cache_for("att", bi)
        elif self.cfg.objective == "donor_logit_kl":
            for bi in range(len(self.logit_batches)):
                self.prefix_cache_for("logit", bi)
        for bi in range(len(self.ret_batches)):
            self.prefix_cache_for("ret", bi)
        return self.prefix_cache_info()

    def prefix_cache_info(self) -> Dict[str, Any]:
        """JSON-able status: enabled / reason, frozen boundary, attention range, entries, bytes, worst self-check diff."""
        if not bool(getattr(self.cfg, "use_prefix_cache", False)):
            return {"enabled": False, "reason": "use_prefix_cache=False", "n_entries": 0, "bytes": 0}
        plan = self._prefix_plan()
        entries = list(self.__dict__.get("_pfx_cache", {}).values())
        return {"enabled": bool(plan.enabled), "reason": plan.reason, "start": plan.start, "att_start": plan.att_start,
                "att_end": plan.att_end, "n_layers": plan.n_layers, "n_entries": len(entries),
                "bytes": int(sum(e.nbytes() for e in entries)),
                "selfcheck_max_abs": float(max((e.selfcheck_max_abs for e in entries), default=0.0))}

    def _accepts_prefix(self, name: str) -> bool:
        """True if hook `name` (as resolved on this instance) takes `prefix_cache=`. Overrides written against the old
        signature are called exactly as before, without the new keyword, so they keep working unchanged."""
        fn = self.__dict__.get(name)
        if fn is not None:
            return _has_kwarg(fn, "prefix_cache")
        key = (type(self), name)
        if key not in _PREFIX_HOOK_SUPPORT:
            cls_fn = getattr(type(self), name)
            _PREFIX_HOOK_SUPPORT[key] = cls_fn is getattr(QuietLaneProblem, name) or _has_kwarg(cls_fn, "prefix_cache")
        return _PREFIX_HOOK_SUPPORT[key]

    def _call_prefix_hook(self, name: str, *args: Any, prefix_cache: Optional[PrefixCacheEntry] = None,
                          **kwargs: Any) -> Any:
        fn = getattr(self, name)
        if prefix_cache is not None and self._accepts_prefix(name):
            return fn(*args, prefix_cache=prefix_cache, **kwargs)
        return fn(*args, **kwargs)

    def _forward_from_prefix(
        self,
        prefix_cache: PrefixCacheEntry,
        start_layer: Optional[int] = None,
        end_layer_inclusive: Optional[int] = None,
        apply_norm_and_head: bool = True,
        slice_mode: Optional[str] = "full",
    ) -> torch.Tensor:
        """Run ONLY `mc.model.layers[start_layer : end_layer_inclusive + 1]` from the cached residual, with the exact
        per-layer call arguments of the legacy forward (defaults: the entry's whole cached range). Returns the residual
        after `end_layer_inclusive`, or with `apply_norm_and_head` (last layer only) the logits `slice_mode` keeps:
          * "last": norm + lm_head on that ONE row only (both act row-wise, so this is exact) -- skips (T-1)/T of the
            vocabulary GEMM, the big win for last-token objectives;
          * "shifted" / "full": norm + lm_head on all rows, then slice -- the legacy op order, so these logits are
            bit-identical to the full forward (pre-slicing would save only 1/T of the GEMM, but could move FP32
            rounding, and the one-sided retention guards' exact zeros at stock depend on bit-identical logits)."""
        e = prefix_cache
        s = e.start if start_layer is None else int(start_layer)
        end = e.stop if end_layer_inclusive is None else int(end_layer_inclusive)
        if s != e.start or end > e.stop:
            raise ValueError(f"prefix entry covers layers {e.start}..{e.stop}; requested {s}..{end}")
        layers = self.mc.model.layers
        if apply_norm_and_head and end != len(layers) - 1:
            raise ValueError(f"norm + lm_head need the last decoder layer ({len(layers) - 1}), not {end}")
        h = e.h_start
        for l in range(s, end + 1):
            out = layers[l](h, *e.layer_args[l], **e.layer_kwargs[l])
            h = out[0] if isinstance(out, tuple) else out
        if not apply_norm_and_head:
            return h
        if slice_mode == "last":
            return self.mc.lm_head(self.mc.model.norm(h[:, -1]))
        return _slice_seq(self.mc.lm_head(self.mc.model.norm(h)), slice_mode)

    def _logits(self, ids_d: torch.Tensor, am_d: torch.Tensor, slice_mode: Optional[str] = "full",
                prefix_cache: Optional[PrefixCacheEntry] = None) -> torch.Tensor:
        """Sliced logits of the FP32 eager copy: the legacy full forward, or the exact prefix replay when cached."""
        if prefix_cache is None:
            return _slice_seq(self.mc(ids_d, attention_mask=am_d, use_cache=False).logits, slice_mode)
        return self._forward_from_prefix(prefix_cache, apply_norm_and_head=True, slice_mode=slice_mode)

    def _normed_hidden(self, ids_d: torch.Tensor, am_d: torch.Tensor, slice_mode: Optional[str] = "full",
                       prefix_cache: Optional[PrefixCacheEntry] = None) -> torch.Tensor:
        """Sliced final-norm hidden states, i.e. the lm_head input (logits == lm_head(this))."""
        if prefix_cache is None:
            h = self.mc.model(input_ids=ids_d, attention_mask=am_d, use_cache=False).last_hidden_state
            return _slice_seq(h, slice_mode)
        if prefix_cache.stop != len(self.mc.model.layers) - 1:
            raise ValueError("final hidden states need a prefix entry that runs to the last decoder layer")
        h = self._forward_from_prefix(prefix_cache, apply_norm_and_head=False)
        if slice_mode == "last":
            return self.mc.model.norm(h[:, -1])
        return _slice_seq(self.mc.model.norm(h), slice_mode)

    def _att_scores(self, ids_d: torch.Tensor, am_d: torch.Tensor,
                    prefix_cache: Optional[PrefixCacheEntry] = None) -> Dict[int, torch.Tensor]:
        """Pre-softmax target-group scores. With a cached prefix only layers[start .. last target - 1] run, plus the
        last target layer's input_layernorm: no later layer, no final norm and no lm_head (none of them reach a score)."""
        z_box: Dict[int, torch.Tensor] = {}
        with ExitStack() as stk:
            for l in self.tgt_ls:
                stk.callback(self.mc.model.layers[l].input_layernorm.register_forward_hook(
                    lambda _m, _i, o, li=l: z_box.__setitem__(li, o)).remove)
            if prefix_cache is None:
                self.mc(ids_d, attention_mask=am_d, use_cache=False)
            else:
                l_end = max(self.tgt_ls)
                if prefix_cache.start > min(self.tgt_ls) or prefix_cache.stop < l_end - 1:
                    raise ValueError(f"prefix entry (layers {prefix_cache.start}..{prefix_cache.stop}) does not reach "
                                     f"target layers {self.tgt_ls}")
                h = self._forward_from_prefix(prefix_cache, end_layer_inclusive=l_end - 1, apply_norm_and_head=False)
                self.mc.model.layers[l_end].input_layernorm(h)
        return {l: GN.group_scores(self.mc, l, z_box[l], am_d, self.student_by_l[l]) for l in self.tgt_ls}

    # ---------------------------------------------------------------- Speedup B: JVP engines
    def resolved_jvp_mode(self) -> str:
        return resolve_jvp_mode(getattr(self.cfg, "jvp_mode", "auto"), self.dev)

    def _head_is_frozen_linear(self) -> bool:
        lm = getattr(self.mc, "lm_head", None)
        return (isinstance(self.mc, Qwen3ForCausalLM) and type(lm) is nn.Linear
                and not any(p.requires_grad for p in lm.parameters()))

    def _jvp_outputs(self, fn: Callable[[], Sequence[torch.Tensor]], idxs: Sequence[int],
                     v_list: Sequence[torch.Tensor], mode: Optional[str] = None
                     ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """(primals, tangents) in FP32 of the tensors returned by `fn()` along direction v on params[idxs]."""
        mode = mode or self.resolved_jvp_mode()
        if mode == "forward_ad":
            return self._jvp_forward_ad(fn, idxs, v_list)
        if mode == "double_reverse":
            return self._jvp_double_reverse(fn, idxs, v_list)
        if mode == "central_fd":
            return self._jvp_central_fd(fn, idxs, v_list)
        raise ValueError(f"unknown resolved jvp_mode {mode!r}")

    # ---------------------------------------------------------------- single-pass GGN (module docstring item 9)
    _SINGLE_PASS_ENGINE_HOOKS: Tuple[str, ...] = ("_jvp_outputs", "_jvp_forward_ad")

    def _single_pass_ok(self, hooks: Sequence[str]) -> bool:
        """True when `exact_ggn_vp` may fuse JVP and VJP into one traversal for a batch kind whose two-pass path calls
        `hooks`: cfg.single_pass_ggn, the exact forward_ad engine, one wrapped slice per parameter, and none of those
        hooks (nor the forward-AD engine itself) overridden -- an override is honoured by the two-pass path, unchanged."""
        if not bool(getattr(self.cfg, "single_pass_ggn", False)) or self.resolved_jvp_mode() != "forward_ad":
            return False
        if len(getattr(self, "wrapped", ())) != len(self.params):
            return False
        for name in tuple(hooks) + self._SINGLE_PASS_ENGINE_HOOKS:
            if name in self.__dict__ or getattr(type(self), name, None) is not getattr(QuietLaneProblem, name):
                return False
        return True

    def _count_ggn_pass(self, single: bool) -> None:
        counts = self.__dict__.setdefault("_ggn_pass_counts", {"single": 0, "two": 0})
        counts["single" if single else "two"] += 1

    def ggn_pass_counts(self) -> Dict[str, int]:
        """Batches whose GGN contribution took the single-pass / two-pass path so far (provenance, tests)."""
        return dict(self.__dict__.get("_ggn_pass_counts", {"single": 0, "two": 0}))

    def _dual_forward(self, fn: Callable[[], Sequence[torch.Tensor]], idxs: Sequence[int],
                      v_list: Sequence[torch.Tensor]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """ONE grad-enabled forward-mode traversal along v on params[idxs]: for every tensor `fn()` returns, (FP32 primal
        STILL attached to the reverse-mode graph of self.params, detached FP32 tangent). The primal values are those of
        `_jvp_forward_ad` / a plain forward bit for bit (same ops). Run the backward only after this returns: the dual
        level is closed by then, so every saved forward gradient is cleared and no dual tensor reaches reverse autograd;
        the tangent is detached, so its own (recorded) graph is freed as soon as the forward is done."""
        tagged: List[int] = []
        try:
            for i, v in zip(idxs, v_list):
                self.wrapped[i][2]._tangent = v
                tagged.append(i)
            out: List[Tuple[torch.Tensor, torch.Tensor]] = []
            with _forward_ad_linear_patch(self.dev.type == "mps"), torch.enable_grad(), \
                    torch.autograd.forward_ad.dual_level():
                for o in fn():
                    p, t = torch.autograd.forward_ad.unpack_dual(o)
                    out.append((p.float(), torch.zeros_like(p, dtype=torch.float32) if t is None
                                else t.detach().float()))
            return out
        finally:
            for i in tagged:
                self.wrapped[i][2]._tangent = None

    def _att_route(self, bi: int, l: int, am: torch.Tensor, am_d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Routing GGN weights wt / wt.sum().clamp(1) and BOS mask of attention batch `bi`, target layer `l`. They depend
        only on the immutable teacher pT and the attention mask, so they are computed ONCE (with the canonical
        `GN.bos_nonsink_kl_and_fisher`, whose KL is discarded) and reused by every matvec -- the very tensors the
        per-matvec computation produced, and no per-matvec host->device copy of pT."""
        cache = self.__dict__.setdefault("_att_route_cache", {})
        pT_src = self.pT_cache[bi][l]
        e = cache.get((int(bi), int(l)))
        if e is not None and e[0] is pT_src and e[1] is am:
            return e[2], e[3]
        with torch.no_grad():
            pT = pT_src.to(self.dev)
            _, wt, bos_mask = GN.bos_nonsink_kl_and_fisher(pT, pT, am_d)     # wt / bos_mask never read the scores
            wt_n = wt / wt.sum().clamp(min=1.0)
        cache[(int(bi), int(l))] = (pT_src, am, wt_n, bos_mask)
        return wt_n, bos_mask

    def _ret_ggn_single_pass(self, gb: RO.RetentionGroupBatch, ids_d: torch.Tensor, am_d: torch.Tensor,
                             pfx: Optional[PrefixCacheEntry], idxs: Sequence[int],
                             v_list: Sequence[torch.Tensor]) -> None:
        """One retention batch of the single-pass GGN: dual forward to the frozen lm_head INPUT (h, dh), then the
        streamed head + curvature g_h = lam * (C[dh W^T]) W per position chunk, then <g_h, h> back-propagated through
        the forward's own graph. Modes with an active set or mask read the exact logits of the two-pass path (the same
        full-row lm_head GEMM on the same hidden states), so their masks are bit-identical; forward_kl streams them."""
        mode = self.cfg.retention_mode
        ((hn, dhn),) = self._dual_forward(lambda: [self._normed_hidden(ids_d, am_d, "full", pfx)], idxs, v_list)
        lm = self.mc.lm_head
        with torch.no_grad():
            hd = hn.detach()
            z = None
            if mode != "forward_kl":
                with _forward_ad_linear_patch(self.dev.type == "mps"):      # MPS: the two-pass JVP's own kernel
                    z = _slice_seq(lm(hd), "shifted")
            g_h = RO.retention_head_cvp(mode, gb, _slice_seq(hd, "shifted"), _slice_seq(dhn, "shifted"), lm.weight,
                                        lm.bias, z=z, scale=self.cfg.lam_ret, kd_beta=self.cfg.kd_beta,
                                        **self._ret_kwargs())
            del z, hd, dhn
        if g_h is not None and hn.requires_grad and bool(g_h.any()):
            # == backward of <g_h.detach(), h[:, :-1]> without materialising the product
            _slice_seq(hn, "shifted").backward(g_h)
        del hn, g_h

    def _jvp_forward_ad(self, fn, idxs, v_list):
        """Exact forward-mode AD (the legacy engine): tangents ride on the wrapped slices via `_tangent`."""
        tagged: List[int] = []
        try:
            for i, v in zip(idxs, v_list):
                self.wrapped[i][2]._tangent = v
                tagged.append(i)
            with _forward_ad_linear_patch(self.dev.type == "mps"), torch.no_grad(), \
                    torch.autograd.forward_ad.dual_level():
                prims: List[torch.Tensor] = []
                tans: List[torch.Tensor] = []
                for o in fn():
                    p, t = torch.autograd.forward_ad.unpack_dual(o)
                    prims.append(p.float())
                    tans.append(t.float() if t is not None else torch.zeros_like(p, dtype=torch.float32))
                return prims, tans
        finally:
            for i in tagged:
                self.wrapped[i][2]._tangent = None

    def _jvp_double_reverse(self, fn, idxs, v_list):
        """Exact Pearlmutter-style double reverse: g(u) = J^T u with a graph (u = 0 dummies), then J v = d<g, v>/du."""
        params = [self.params[i] for i in idxs]
        flipped = [p for p in params if not p.requires_grad]
        for p in flipped:
            p.requires_grad_(True)
        try:
            with torch.enable_grad():
                outs = list(fn())
                prims = [o.detach().float() for o in outs]
                tans: List[Optional[torch.Tensor]] = [None] * len(outs)
                live = [k for k, o in enumerate(outs) if o.requires_grad]
                if live and params:
                    dummies = [torch.zeros_like(outs[k], requires_grad=True) for k in live]
                    g = torch.autograd.grad([outs[k] for k in live], params, grad_outputs=dummies, create_graph=True,
                                            allow_unused=True)
                    pairs = [(gi, vi) for gi, vi in zip(g, v_list) if gi is not None and gi.requires_grad]
                    if pairs:
                        jv = torch.autograd.grad([gi for gi, _ in pairs], dummies,
                                                 grad_outputs=[vi.to(dtype=gi.dtype) for gi, vi in pairs],
                                                 allow_unused=True)
                        for k, t in zip(live, jv):
                            if t is not None:
                                tans[k] = t.detach().float()
                del outs
        finally:
            for p in flipped:
                p.requires_grad_(False)
        return prims, [t if t is not None else torch.zeros_like(p) for t, p in zip(tans, prims)]

    def _jvp_central_fd(self, fn, idxs, v_list):
        """FP32 central differences (f(theta + eps v) - f(theta - eps v)) / (2 eps), eps = fd_eps / ||v||, plus the exact
        primal f(theta). Plain forwards only (no dual tensors, no patch). NOT exact: see AUTO_JVP_MODE_MPS."""
        params = [self.params[i] for i in idxs]
        with torch.no_grad():
            prims = [o.detach().float() for o in fn()]
            v_norm = _norm_list(v_list)
            if not params or v_norm == 0.0:
                return prims, [torch.zeros_like(p) for p in prims]
            step = float(getattr(self.cfg, "fd_eps", 1e-3))
            if not (step > 0.0 and math.isfinite(step)):
                raise ValueError(f"fd_eps must be a positive finite float, got {step!r}")
            eps = step / v_norm
            saved = [p.detach().clone() for p in params]
            try:
                # `.data` keeps these exact, fully restored edits invisible to autograd version counters.
                for p, s, v in zip(params, saved, v_list):
                    p.data.copy_(s).add_(v, alpha=eps)
                plus = [o.detach().float() for o in fn()]
                for p, s, v in zip(params, saved, v_list):
                    p.data.copy_(s).add_(v, alpha=-eps)
                minus = [o.detach().float() for o in fn()]
            finally:
                for p, s in zip(params, saved):
                    p.data.copy_(s)
            tans = [(a - b).mul_(0.5 / eps) for a, b in zip(plus, minus)]
        return prims, tans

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
                pfx = self._att_prefix(("_att_scores",), bi, ids, am)
                with torch.set_grad_enabled(need_grad):
                    sc_map = self._call_prefix_hook("_att_scores", ids_d, am_d, prefix_cache=pfx)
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
                pfx = self._prefix_entry("logit", bi, ids, am)
                with torch.set_grad_enabled(need_grad):
                    lg = self._logits(ids_d, am_d, "last", pfx).float()
                    lp = F.log_softmax(lg, dim=-1)
                    kl_l = (pD * (pD.clamp_min(1e-9).log() - lp)).sum(dim=-1).mean() / self.n_logit
                tot_task += float(kl_l.detach().item())
                if need_grad:
                    kl_l.backward()

        for bi, gb in enumerate(self.ret_batches):
            ids_d, am_d = gb.input_ids.to(self.dev), gb.attention_mask.to(self.dev)
            pfx = self._prefix_entry("ret", bi, gb.input_ids, gb.attention_mask)
            with torch.set_grad_enabled(need_grad):
                z = self._logits(ids_d, am_d, "shifted", pfx).float()
                rl, _, rd = RO.retention_loss_and_cvp(self.cfg.retention_mode, z, gb, dz=None, kd_beta=self.cfg.kd_beta,
                                                      **self._ret_kwargs())
            tot_ret += float(rl.detach().item())
            ret_diags.append({"group": gb.group_name, **rd})
            if need_grad and rl.requires_grad:
                (self.cfg.lam_ret * rl).backward()
            del z, rl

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
                         slice_mode: str = "shifted", prefix_cache: Optional[PrefixCacheEntry] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
        """JVP (primal, tangent) of the FP32 eager logits ("shifted" -> [:, :-1], "last" -> [:, -1], else all rows).

        Engine: `cfg.jvp_mode` (resolve_jvp_mode). `prefix_cache` (from `prefix_cache_for`, kind "logit"/"ret") replays
        only the non-frozen layers; without it this is the legacy full forward. "double_reverse" / "central_fd"
        differentiate the lm_head INPUT and map the tangent through the frozen lm_head (exactly linear), which keeps
        their (B, T, V) temporaries and vocabulary GEMMs to the minimum."""
        mode = self.resolved_jvp_mode()
        if mode != "forward_ad" and self._head_is_frozen_linear():
            prims, tans = self._jvp_outputs(lambda: [self._normed_hidden(ids_d, am_d, slice_mode, prefix_cache)],
                                            idxs, v_list, mode)
            lm = self.mc.lm_head
            with torch.no_grad():
                return lm(prims[0]).float(), F.linear(tans[0], lm.weight).float()
        prims, tans = self._jvp_outputs(lambda: [self._logits(ids_d, am_d, slice_mode, prefix_cache)], idxs, v_list, mode)
        return prims[0], tans[0]

    def exact_jvp_att_scores(self, ids_d: torch.Tensor, am_d: torch.Tensor, idxs: Sequence[int],
                             v_list: Sequence[torch.Tensor], prefix_cache: Optional[PrefixCacheEntry] = None
                             ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """JVP (primals, tangents) of the target attention scores in FP32 eager (engine: `cfg.jvp_mode`). With
        `prefix_cache` (kind "att", or any entry starting at or below the first target layer) only the layers up to
        the last target layer's input_layernorm run."""
        ls = list(self.tgt_ls)

        def _scores() -> List[torch.Tensor]:
            sc = self._call_prefix_hook("_att_scores", ids_d, am_d, prefix_cache=prefix_cache)
            return [sc[l] for l in ls]

        prims, tans = self._jvp_outputs(_scores, idxs, v_list)
        return dict(zip(ls, prims)), dict(zip(ls, tans))

    def exact_ggn_vp(
        self,
        idxs: Sequence[int],
        v_list: Sequence[torch.Tensor],
        include_ridge: bool = True,
    ) -> List[torch.Tensor]:
        """Exact analytical Gauss-Newton-vector product H v = (J^T C J + gamma I) v in FP32 eager.

        Per batch either ONE grad-enabled forward-AD traversal (cfg.single_pass_ggn with the forward_ad engine and no
        overridden hook; retention batches stream lm_head + curvature per position chunk) or the two-pass reference
        (JVP forward, then a graph-building forward for the VJP). Both use the same exact curvature operators (the
        retention one curvature-only) and the same active sets; they differ by FP32 rounding only."""
        self.matvec_count += 1
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

        if self.cfg.objective == "attention":
            att_hooks = ("exact_jvp_att_scores", "_att_scores")
            single = self._single_pass_ok(att_hooks)
            for bi, (ids, am) in enumerate(self.att_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                pfx = self._att_prefix(att_hooks, bi, ids, am)
                self._count_ggn_pass(single)
                if single:
                    def _scores(ids_d=ids_d, am_d=am_d, pfx=pfx) -> List[torch.Tensor]:
                        sc = self._att_scores(ids_d, am_d, prefix_cache=pfx)
                        return [sc[l] for l in self.tgt_ls]

                    dual = self._dual_forward(_scores, idxs, v_list)
                    sc_map = {l: prim for l, (prim, _) in zip(self.tgt_ls, dual)}          # graph attached
                    prim_map = {l: prim.detach() for l, prim in sc_map.items()}
                    tang_map = {l: tang for l, (_, tang) in zip(self.tgt_ls, dual)}
                    del dual
                else:
                    prim_map, tang_map = self._call_prefix_hook("exact_jvp_att_scores", ids_d, am_d, idxs, v_list,
                                                                prefix_cache=pfx)
                    sc_map = self._call_prefix_hook("_att_scores", ids_d, am_d, prefix_cache=pfx)
                surr = torch.zeros((), dtype=torch.float32, device=self.dev)
                for l in self.tgt_ls:
                    with torch.no_grad():
                        wt_n, bos_mask = self._att_route(bi, l, am, am_d)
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
            single = self._single_pass_ok(("exact_jvp_logits", "_logits"))
            for bi, (ids, am) in enumerate(self.logit_batches):
                ids_d, am_d = ids.to(self.dev), am.to(self.dev)
                pfx = self._prefix_entry("logit", bi, ids, am)
                self._count_ggn_pass(single)
                if single:
                    ((lg, tang),) = self._dual_forward(lambda: [self._logits(ids_d, am_d, "last", pfx)], idxs, v_list)
                    prim = lg.detach()
                else:
                    prim, tang = self._call_prefix_hook("exact_jvp_logits", ids_d, am_d, idxs, v_list,
                                                        slice_mode="last", prefix_cache=pfx)
                    lg = None
                with torch.no_grad():
                    pc = F.softmax(prim, dim=-1)
                    cvp = RO.softmax_fisher_vp(pc, tang) / max(prim.shape[0], 1)
                if lg is None:
                    lg = self._logits(ids_d, am_d, "last", pfx).float()
                surr = (cvp.detach() * lg).sum() / self.n_logit
                if surr.requires_grad:
                    surr.backward()
                del lg, prim, tang, cvp, surr

        ret_single = (bool(self.ret_batches) and self._head_is_frozen_linear()
                      and self._single_pass_ok(("exact_jvp_logits", "_logits", "_normed_hidden")))
        for bi, gb in enumerate(self.ret_batches):
            ids_d, am_d = gb.input_ids.to(self.dev), gb.attention_mask.to(self.dev)
            pfx = self._prefix_entry("ret", bi, gb.input_ids, gb.attention_mask)
            self._count_ggn_pass(ret_single)
            if ret_single:
                self._ret_ggn_single_pass(gb, ids_d, am_d, pfx, idxs, v_list)
                continue
            prim, tang = self._call_prefix_hook("exact_jvp_logits", ids_d, am_d, idxs, v_list, slice_mode="shifted",
                                                prefix_cache=pfx)
            cvp = RO.retention_cvp_only(self.cfg.retention_mode, prim, gb, tang, kd_beta=self.cfg.kd_beta,
                                        **self._ret_kwargs())
            del prim, tang  # free two (B, T-1, V) FP32 tensors before the surrogate forward/backward
            if cvp is not None and bool(cvp.any()):
                lg = self._logits(ids_d, am_d, "shifted", pfx).float()
                if lg.requires_grad:
                    # Same gradient as backward of lam * <cvp, lg>, without materializing the product tensor.
                    lg.backward(cvp.mul_(self.cfg.lam_ret))
                del lg
            del cvp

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
            traces = _host_floats([(pr * hvi).sum() for pr, hvi in zip(probes, hv)])   # one transfer per probe
            for bi, (pr, tr) in enumerate(zip(probes, traces)):
                accum[bi] += tr / max(pr.numel(), 1)
        return [max(a / n_p, self.cfg.s_floor) for a in accum]

    def _fold_targets(self, model: nn.Module) -> List[Tuple[nn.Module, nn.Linear]]:
        """(wrapper, Linear of `model` it folds into) in THE canonical fold order -- cfg.active_layers, then self.wrapped
        order inside a layer. Overlapping blocks (e.g. a seam and a lane slice of one o_proj) fold sequentially in it."""
        out: List[Tuple[nn.Module, nn.Linear]] = []
        for l in self.cfg.active_layers:
            for _, attr, w, _ in self.wrapped:
                if w.block_name.startswith(f"L{l}."):
                    sub = model.model.layers[l].self_attn if ".attn." in w.block_name else model.model.layers[l].mlp
                    out.append((w, getattr(sub, attr)))
        return out

    @torch.no_grad()
    def materialize_folded_model(self, dtype: Optional[torch.dtype] = None,
                                 reuse_workspace: bool = False) -> Qwen3ForCausalLM:
        """Fold current FP32 deltas into a fresh copy of `m_exp_ref` at `dtype` (default: m_exp_ref's dtype).

        reuse_workspace=True instead re-folds into this problem's ONE persistent folded workspace (module docstring item
        10) and returns it: bit-identical weights to the fresh copy without a whole-model deepcopy, but ALIASED -- it is
        overwritten by the next reuse_workspace call. Use it only for a loss check that drops the model afterwards;
        never keep or return it (compile_quiet_lane_gn_v2 returns a fresh fold)."""
        if reuse_workspace:
            return self._refold_workspace(dtype)
        folded = copy.deepcopy(self.m_exp_ref)
        if dtype is not None:
            for p in folded.parameters():
                p.data = p.data.to(dtype=dtype)
        for w, lin in self._fold_targets(folded):
            w.fold_into_copy(lin)
        for p in folded.parameters():
            p.requires_grad_(False)
        return folded.to(self.dev).eval()

    def _fold_signature(self, dtype: Optional[torch.dtype]) -> Tuple[Any, ...]:
        return (dtype, id(self.m_exp_ref), tuple(int(l) for l in self.cfg.active_layers),
                tuple((id(w), attr, w.block_name) for _, attr, w, _ in self.wrapped))

    @torch.no_grad()
    def _build_folded_workspace(self, dtype: Optional[torch.dtype]) -> Dict[str, Any]:
        """One copy of `m_exp_ref` at `dtype` plus, per fold op, the region it writes and that region's IMMUTABLE
        initial value (saved before any fold, so overlapping regions agree). ActiveSliceLinear writes only its
        appended rows / columns; any other wrapper (e.g. F1's SeamLowRank) is re-folded through its own fold_into_copy
        on the whole target, whose parameters are saved whole."""
        model = copy.deepcopy(self.m_exp_ref)
        if dtype is not None:
            for p in model.parameters():
                p.data = p.data.to(dtype=dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(self.dev).eval()
        ops: List[Tuple[nn.Module, nn.Linear, Optional[Tuple[slice, ...]], Any]] = []
        for w, lin in self._fold_targets(model):
            if type(w).fold_into_copy is ActiveSliceLinear.fold_into_copy and w.axis in ("rows", "cols"):
                idx = (slice(w.start, None),) if w.axis == "rows" else (slice(None), slice(w.start, None))
                ops.append((w, lin, idx, lin.weight[idx].detach().clone()))
            else:
                ops.append((w, lin, None, {n: p.detach().clone() for n, p in lin.named_parameters(recurse=False)}))
        return {"signature": self._fold_signature(dtype), "model": model, "ops": ops}

    @torch.no_grad()
    def _refold_workspace(self, dtype: Optional[torch.dtype]) -> Qwen3ForCausalLM:
        ws = self.__dict__.get("_folded_workspace")
        if ws is None or ws["signature"] != self._fold_signature(dtype):
            self.release_folded_workspace()                 # never hold two copies
            ws = self._build_folded_workspace(dtype)
            self.__dict__["_folded_workspace"] = ws
        ops = ws["ops"]
        for w, lin, idx, init in ops:                       # 1) every written region back to its initial value
            if idx is None:
                for n, p in lin.named_parameters(recurse=False):
                    p.copy_(init[n])
            else:
                lin.weight[idx].copy_(init)
        for w, lin, idx, _ in ops:                          # 2) re-fold in the canonical order
            if idx is None:
                w.fold_into_copy(lin)
            else:                                           # == ActiveSliceLinear.fold_into_copy on that slice
                dst = lin.weight[idx]
                dst.copy_((dst.float() + w.delta.detach().float()).to(dst.dtype))
        return ws["model"]

    def release_folded_workspace(self) -> None:
        """Free the reusable folded workspace (one model copy); the next reuse_workspace call rebuilds it."""
        self.__dict__.pop("_folded_workspace", None)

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
            rl, _, _ = RO.retention_loss_and_cvp(self.cfg.retention_mode, z, gb, dz=None, kd_beta=self.cfg.kd_beta,
                                                 **self._ret_kwargs())
            tot_ret += float(rl.item())
            del z

        # True folded delta ridge norm: slice BEFORE the FP32 cast (no full-matrix FP32 copies), one host transfer, then
        # the original block-order accumulation in Python double.
        sq: List[torch.Tensor] = []
        for l in self.cfg.active_layers:
            for _, attr, w, _ in self.wrapped:
                if w.block_name.startswith(f"L{l}."):
                    sub_f = folded.model.layers[l].self_attn if ".attn." in w.block_name else folded.model.layers[l].mlp
                    sub_0 = self.m_exp_ref.model.layers[l].self_attn if ".attn." in w.block_name else self.m_exp_ref.model.layers[l].mlp
                    wf = getattr(sub_f, attr).weight
                    w0 = getattr(sub_0, attr).weight
                    if w.axis == "rows":
                        diff = wf[w.start:].float() - w0[w.start:].float()
                    else:
                        diff = wf[:, w.start:].float() - w0[:, w.start:].float()
                    sq.append(diff.pow(2).sum())
                    del diff
        reg = 0.0
        for s in _host_floats(sq):
            reg += 0.5 * self.cfg.gamma_ridge * s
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
    """Run the repaired deterministic quiet-lane Gauss-Newton compiler with full trial logging.

    The whole compile runs under `cuda_fp32_precision(cfg.cuda_fp32_precision)` (CUDA only; the previous global policy
    is restored on return or error; the record lands in res.config["cuda_fp32_precision"])."""
    t_start = time.time()
    dev = next(m_exp.parameters()).device
    with cuda_fp32_precision(getattr(cfg, "cuda_fp32_precision", None), dev) as precision:
        if precision.get("applied"):
            log(f"    [QL-GNv2] CUDA FP32 GEMM policy: {precision['mode']} on {precision['device_name']}")
        return _compile_quiet_lane_gn_v2(m_exp, mR, mD, att_batches, ret_group_batches, target_groups, cfg,
                                         logit_batches, teacher_att_cache, log, precision, t_start)


def _compile_quiet_lane_gn_v2(
    m_exp: Qwen3ForCausalLM,
    mR: Qwen3ForCausalLM,
    mD: Optional[Qwen3ForCausalLM],
    att_batches: Sequence[GN.Batch],
    ret_group_batches: Sequence[RO.RetentionGroupBatch],
    target_groups: Sequence[GN.HeadSel],
    cfg: QuietLaneGNConfig,
    logit_batches: Optional[Sequence[GN.Batch]],
    teacher_att_cache: Optional[List[Dict[int, torch.Tensor]]],
    log: Callable[[str], None],
    precision: Dict[str, Any],
    t_start: float,
) -> QuietLaneGNResult:
    prob = QuietLaneProblem(
        m_exp=m_exp, mR=mR, mD=mD,
        att_batches=att_batches, ret_group_batches=ret_group_batches,
        target_groups=target_groups, cfg=cfg,
        logit_batches=logit_batches, teacher_att_cache=teacher_att_cache,
    )

    # Track best folded-BF16 feasible snapshot. Every folded check re-folds into ONE reusable workspace (bit-identical
    # weights to a fresh deepcopy, so identical folded losses and checkpoint selection); the result is a fresh fold.
    best_snap = prob.snapshot()
    best_folded_loss = float("inf")
    if cfg.check_folded_bf16:
        f0 = prob.materialize_folded_model(dtype=cfg.bf16_dtype, reuse_workspace=True)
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
        block_gnorms = {prob.block_names[i]: round(n, 6)
                        for i, n in zip(idxs, _host_floats([g.norm() for g in g_list]))}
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
                        f_cand = prob.materialize_folded_model(dtype=cfg.bf16_dtype, reuse_workspace=True)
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

    # Restore best folded-feasible snapshot and fold cleanly into a FRESH, independently owned copy (the workspace is
    # released first, so the two copies never coexist and the result can never alias it).
    prob.restore(best_snap)
    deltas = {w.block_name: w.delta.detach().cpu().clone() for _, _, w, _ in prob.wrapped}
    prob.release_folded_workspace()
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
            "guard_granularity": getattr(cfg, "guard_granularity", "group"),
            "ret_chunk_elems": int(getattr(cfg, "ret_chunk_elems", 0) or 0),
            "use_prefix_cache": bool(getattr(cfg, "use_prefix_cache", False)),
            "prefix_cache": prob.prefix_cache_info(),
            "jvp_mode": prob.resolved_jvp_mode(),
            **({"fd_eps": float(getattr(cfg, "fd_eps", 1e-3))} if prob.resolved_jvp_mode() == "central_fd" else {}),
            "single_pass_ggn": bool(getattr(cfg, "single_pass_ggn", False)),
            "ggn_batch_passes": prob.ggn_pass_counts(),
            "folded_workspace": bool(cfg.check_folded_bf16),
            "cuda_fp32_precision": dict(precision),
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

    # 3. Direct JVP/VJP adjoint identity on first available batch. The JVP takes the cached-prefix path when it is on
    #    and the VJP below always runs the full legacy forward, so this also cross-checks the two paths.
    adj_rel_err = 0.0
    if prob.ret_batches:
        gb = prob.ret_batches[0]
        ids_d, am_d = gb.input_ids.to(prob.dev), gb.attention_mask.to(prob.dev)
        pfx = prob._prefix_entry("ret", 0, gb.input_ids, gb.attention_mask)
        prim, jv = prob._call_prefix_hook("exact_jvp_logits", ids_d, am_d, idxs, v, slice_mode="shifted", prefix_cache=pfx)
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


def _materialize_for_check(prob: QuietLaneProblem, dtype: Optional[torch.dtype]) -> Qwen3ForCausalLM:
    """Folded model for a loss CHECK that is evaluated and dropped: the problem's reusable workspace when its
    materialize_folded_model takes `reuse_workspace` (subclasses with their own fold, e.g. F4 / LoRA, get theirs)."""
    fn = prob.materialize_folded_model
    if _has_kwarg(fn, "reuse_workspace"):
        return fn(dtype=dtype, reuse_workspace=True)
    return fn(dtype=dtype)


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
            f_bf16 = _materialize_for_check(prob, prob.cfg.bf16_dtype)
            l_bf16, t_bf16, r_bf16 = prob.eval_folded_loss(f_bf16)
            del f_bf16
            grid[name].append({
                "dose": float(a),
                "fp32_loss": l_fp32, "fp32_delta": l_fp32 - loss0, "fp32_task": t_fp32, "fp32_ret": r_fp32,
                "bf16_loss": l_bf16, "bf16_delta": l_bf16 - loss0, "bf16_task": t_bf16, "bf16_ret": r_bf16,
            })
    prob.restore(snap)
    prob.release_folded_workspace()
    return {
        "loss0": loss0, "task0": task0, "ret0": ret0, "reg0": reg0,
        "g_norm": g_norm, "cg_info": cg_info,
        "block_gnorms": {prob.block_names[i]: float(g.norm().item()) for i, g in zip(idxs, g_list)},
        "grid": grid,
    }


def benchmark_jvp_modes(
    prob: QuietLaneProblem,
    modes: Sequence[str] = ("forward_ad", "double_reverse", "central_fd"),
    n_matvec: int = 3,
    seed: int = 12345,
    tol: float = 1e-4,
    include_no_prefix_baseline: bool = True,
    log: Optional[Callable[[str], None]] = print,
    include_two_pass_baseline: bool = False,
) -> Dict[str, Any]:
    """Device-synchronised wall clock of `exact_ggn_vp` (the PCG matvec) and `eval_loss_and_grad` per JVP engine on an
    existing problem, plus `verify_jvp_vjp_and_symmetry` for each. Row "forward_ad[no_prefix]" is the legacy path
    (use_prefix_cache=False) for the Speedup-A comparison; with include_two_pass_baseline, row "forward_ad[two_pass]"
    is the cached forward_ad engine with single_pass_ggn=False (the single-pass GGN comparison; the other forward_ad rows
    keep cfg's single_pass_ggn). `fastest_exact_mode` is the fastest prefix-cached engine whose adjoint AND symmetry
    errors are both < `tol`: the value to put in AUTO_JVP_MODE_MPS (or cfg.jvp_mode).
    `prob.cfg` is restored afterwards; parameters are not modified (matvec_count and .grad are)."""
    idxs = prob.active_indices("all")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    probes = [[torch.randn(tuple(prob.params[i].shape), generator=gen, dtype=torch.float32).to(prob.dev) for i in idxs]
              for _ in range(max(1, int(n_matvec)))]
    cfg0 = prob.cfg
    sp0 = bool(getattr(cfg0, "single_pass_ggn", False))
    runs: List[Tuple[str, str, bool, bool]] = [(m, m, True, sp0) for m in modes]
    if include_two_pass_baseline and "forward_ad" in modes:
        runs.insert(runs.index(("forward_ad", "forward_ad", True, sp0)) + 1,
                    ("forward_ad[two_pass]", "forward_ad", True, False))
    if include_no_prefix_baseline:
        runs.insert(0, ("forward_ad[no_prefix]", "forward_ad", False, sp0))
    rows: Dict[str, Dict[str, Any]] = {}
    try:
        for label, mode, use_pc, sp in runs:
            prob.cfg = dataclasses.replace(cfg0, jvp_mode=mode, use_prefix_cache=use_pc, single_pass_ggn=sp)
            rec: Dict[str, Any] = {"jvp_mode": mode, "use_prefix_cache": use_pc,
                                   "single_pass_ggn": bool(sp and mode == "forward_ad")}
            try:
                _device_sync(prob.dev)
                t0 = time.perf_counter()
                prob.exact_ggn_vp(idxs, probes[0])                     # warm-up (kernels, allocator, prefix build)
                _device_sync(prob.dev)
                rec["warmup_sec"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                for v in probes:
                    prob.exact_ggn_vp(idxs, v)
                _device_sync(prob.dev)
                rec["sec_per_matvec"] = (time.perf_counter() - t0) / len(probes)
                t0 = time.perf_counter()
                prob.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
                _device_sync(prob.dev)
                rec["sec_loss_and_grad"] = time.perf_counter() - t0
                rep = verify_jvp_vjp_and_symmetry(prob, seed=seed)
                rec.update({k: rep[k] for k in ("ggn_symmetry_rel_err", "jvp_vjp_adjoint_rel_err", "vHv")})
                rec["exact"] = bool(rep["ggn_symmetry_rel_err"] < tol and rep["jvp_vjp_adjoint_rel_err"] < tol)
                rec["prefix_cache"] = prob.prefix_cache_info()
            except Exception as exc:  # noqa: BLE001 -- report the failing engine and keep benchmarking the others
                rec.update({"error": f"{type(exc).__name__}: {exc}", "exact": False})
            rows[label] = rec
            if log is not None:
                if "error" in rec:
                    log(f"  [jvp bench] {label:22s} ERROR {rec['error']}")
                else:
                    log(f"  [jvp bench] {label:22s} {rec['sec_per_matvec']:.3f} s/matvec  "
                        f"{rec['sec_loss_and_grad']:.3f} s/grad  sym={rec['ggn_symmetry_rel_err']:.2e} "
                        f"adj={rec['jvp_vjp_adjoint_rel_err']:.2e}  exact={rec['exact']}")
    finally:
        prob.cfg = cfg0
    ok = [l for l, r in rows.items() if r.get("exact") and r.get("use_prefix_cache") and "sec_per_matvec" in r]
    best = min(ok, key=lambda l: rows[l]["sec_per_matvec"]) if ok else None
    return {"device": str(prob.dev), "n_matvec": len(probes), "tol": tol, "rows": rows,
            "fastest_exact_mode": rows[best]["jvp_mode"] if best is not None else None}


# ------------------------------------------------------------------------------------------------ KL-matching helper
_ROW_BLOCKS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "gate": "gate_proj", "up": "up_proj"}
_COL_BLOCKS = {"o": "o_proj", "down": "down_proj"}


@torch.no_grad()
def fold_scaled_deltas(
    m_exp: Qwen3ForCausalLM,
    fp32_deltas: Dict[str, torch.Tensor],
    alpha: float = 1.0,
    dtype: Optional[torch.dtype] = None,
) -> Qwen3ForCausalLM:
    """Fold `alpha * delta` for every compact active-slice delta (keys like "L8.attn.o", "L12.mlp.gate") into a
    fresh copy of the expanded model `m_exp` (the same `m_exp` passed to `compile_quiet_lane_gn_v2`).

    alpha=1 reproduces `QuietLaneGNResult.model` exactly (same FP32 add-then-cast as `ActiveSliceLinear.fold_into_copy`);
    alpha=0 returns `m_exp` itself, which is functionally stock because appended o/down columns start at 0.
    Used to KL-match arms along the 1-D path stock -> solution. Original `[0:orig]` slices are never touched.
    """
    folded = copy.deepcopy(m_exp)
    if dtype is not None:
        for p in folded.parameters():
            p.data = p.data.to(dtype=dtype)
    for name, delta in fp32_deltas.items():
        lpart, kind, blk = name.split(".")
        layer = int(lpart[1:])
        parent = folded.model.layers[layer].self_attn if kind == "attn" else folded.model.layers[layer].mlp
        if blk in _ROW_BLOCKS:
            lin = getattr(parent, _ROW_BLOCKS[blk])
            axis = "rows"
        elif blk in _COL_BLOCKS:
            lin = getattr(parent, _COL_BLOCKS[blk])
            axis = "cols"
        else:
            raise ValueError(f"Unrecognized delta block name {name!r}")
        orig_dtype = lin.weight.dtype
        w = lin.weight.float()
        d = delta.to(device=w.device, dtype=torch.float32)
        if axis == "rows":
            w[w.shape[0] - d.shape[0]:].add_(d, alpha=float(alpha))
        else:
            w[:, w.shape[1] - d.shape[1]:].add_(d, alpha=float(alpha))
        lin.weight.copy_(w.to(orig_dtype))
    for p in folded.parameters():
        p.requires_grad_(False)
    return folded.eval()


def kl_match_alpha(
    measure: Callable[[float], float],
    target: float,
    tol: float = 0.05,
    alpha_lo: float = 0.0,
    alpha_hi: float = 2.0,
    alpha0: float = 1.0,
    max_iter: int = 12,
) -> Dict[str, Any]:
    """Bisect a scalar alpha in [alpha_lo, alpha_hi] so that measure(alpha) is within `tol` (relative) of `target`.

    `measure(alpha)` should return the retention KL of `fold_scaled_deltas(m_exp, deltas, alpha)` on a fit-disjoint
    match split; it is assumed (and logged, not enforced) to be non-decreasing in alpha with measure(0) ~ 0.
    Returns {"alpha", "kl", "target", "matched", "rel_err", "trace", "reason"}; when no alpha matches, returns the
    evaluated alpha whose KL is closest to target with matched=False.
    """
    trace: List[Dict[str, float]] = []
    best: List[Optional[Tuple[float, float]]] = [None]

    def _ev(a: float) -> float:
        kl = float(measure(float(a)))
        trace.append({"alpha": float(a), "kl": kl})
        if best[0] is None or abs(kl - target) < abs(best[0][1] - target):
            best[0] = (float(a), kl)
        return kl

    def _ok(kl: float) -> bool:
        return abs(kl - target) <= tol * abs(target)

    def _res(matched: bool, reason: str) -> Dict[str, Any]:
        a, kl = best[0]
        return {"alpha": a, "kl": kl, "target": float(target), "matched": bool(matched),
                "rel_err": abs(kl - target) / max(abs(target), 1e-12), "trace": trace, "reason": reason}

    if not (target > 0.0):
        raise ValueError(f"kl_match_alpha needs a positive target, got {target!r}")
    kl = _ev(alpha0)
    if _ok(kl):
        return _res(True, "alpha0")
    if kl > target:
        lo, hi = alpha_lo, alpha0
    else:
        kl_hi = _ev(alpha_hi)
        if _ok(kl_hi):
            return _res(True, "alpha_hi")
        if kl_hi < target:
            return _res(False, "kl(alpha_hi) < target: arm cannot reach target KL inside [alpha_lo, alpha_hi]")
        lo, hi = alpha0, alpha_hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        kl = _ev(mid)
        if _ok(kl):
            return _res(True, "bisect")
        if kl > target:
            hi = mid
        else:
            lo = mid
    return _res(False, "max_iter")
