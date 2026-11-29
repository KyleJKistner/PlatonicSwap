#!/usr/bin/env python3
"""phaseF4_fold_to_stock.py — Phase F / Exp F4: fold a quiet-lane HOP2 organ back into stock-shape Qwen3-0.6B.

DISCOVERY ONLY. Never builds, reads or scores `sealed_suite_v1` (seeds 90001..90006 are asserted out), never edits
`platonicswap/`, the locked v1.0 files or `results/socket_manifest.json`. Specs: audits/phaseF_council_astra_ultra.md §4
and audits/phaseF_council_fable_max.md §5.

Why. The quiet-lane builder widens a vanilla config GLOBALLY: `+2KV/+256MLP` allocates 66,060,288 extra weights in all
28 layers (~11% of Qwen3-0.6B) although the HOP2 organ trains only 9,437,184 MLP-lane weights in L8..L19. F4 asks whether
the organ survives inside the STOCK shape (16Q/8KV, d_ff=3072, zero extra parameters) with exact uint16 rollback.

Arms
  STOCK / DONOR             references (DONOR = Qwen3-1.7B, HOP2 only).
  F4-TEACHER-LANE           the expanded organ = PE-HOP2-MLP-GNv2 (phaseE recipe: +2KV/+256MLP masked-SVD lanes built in
                            L8..L27, GN8 on the +256 MLP lane of L8..L19, BRIDGE7 donor attention, forward-KL lam=2,
                            64 cal prompts seed 74001 + 16 one-hop guards seed 74002). Loaded from --teacher-lane-dir (HF
                            checkpoint) or --teacher-deltas-pt (fp32 deltas + m_init slices), else compiled; the compiled
                            fp32 deltas + m_init slices are persisted IMMEDIATELY (teacher_lane_fp32_deltas.pt).
  F4-CLOSED-FORM            Step A, zero solver. Per layer l in L8..L19, on the lane model's own forward pass with padding
                            masked: h = native post-SwiGLU input of down_proj (first 3072 dims), y = D_lane a_lane (the
                            lane's MLP write). Token-mean moments over task (cal_64 + 1hg_16) and generic (code_fit +
                            prose_fit, 50/50 by domain) tokens, mixed w_task : (1 - w_task) (--task-weight):
                                dD = argmin E_mix||dD h - y||^2 + rho tr(dD S dD^T) = B_mix (A_mix + rho S + eps I)^-1,
                            A_mix = E_mix[h h^T], B_mix = E_mix[y h^T], S = E_gen[h h^T] (scaled to A_mix's mean eigenvalue,
                            "unit", or raw), solved by FP64 Cholesky per layer. rho in --rho-grid is chosen on a
                            FIT-DISJOINT split: last-token KL to the lane on fresh val HOP2 prompts (seeds 87101..87103),
                            among rho whose match-split Code AND Prose KL <= --kl-cap (fallback: min val KL + lam_ret *
                            mean match KL). bf16 fold of dD into stock down_proj: bf16 keeps ~8 significant bits, so small
                            per-entry edits round away (the "bf16 trap"); rounding is therefore error-feedback (GPTQ/OBQ)
                            rounding in the SAME metric M = A_mix + rho S + eps I that defines the fit (deterministic, closed
                            form). --fold-rounding best (default) keeps, per layer, whichever of round-to-nearest and
                            error-feedback has the smaller M-weighted error; both errors are logged.
  F4-FOLD-PLUS-GN{R}        Step B: R = --refine-steps deterministic GN steps from F4-CLOSED-FORM on the native L8..L19
                            down_proj (--refine-blocks; full native slices in FP32 eager, exact forward-AD JVP + VJP GGN,
                            block-Jacobi PCG, LM trust region, folded-BF16 acceptance: the QuietLaneProblem machinery,
                            reused through the native-slice subclass below), objective
                                BRIDGE7 attention KL to the LANE + --logit-kl-weight * last-token logit KL to the LANE on
                                the 80 cal/guard prompts + lam_ret * forward_kl(stock) on code+prose+1hop-guard + ridge.
  F4-STOCK-PLUS-GN{R}       same objective and step count, starting from stock.
  F4-DIRECT-1P7B-TO-STOCK   required control: same native parameterisation, objective form and --gn-steps (GN8) budget,
                            from stock, with Qwen3-1.7B as the teacher (attention AND last-token logits). Q_T note: this arm
                            sees donor answer-position distributions; the lane-teacher arms see only the lane's outputs.

KL matching (Astra §0). Each native arm's realised delta R is dose-scaled, W(alpha) = round(W_stock + alpha R); alpha is the
minimax point of max_d |KL_d(alpha)/KL_d(lane) - 1| on the fit-disjoint MATCH split (bisection of the mean per-domain
ratio, which is the minimax point for monotone ratios). Matched only if EACH domain (code, prose) is within --km-tol (10%)
of the lane. Raw (alpha=1) and matched rows are scored on n=--n-eval fresh paired HOP2 items (seeds 87001..87003) with
paired bootstrap 95% CIs + exact McNemar vs the lane and vs DIRECT. Alpha-curves (match-split KL + Both) are recorded for
the lane (write scaling) and every native arm, so an unresolved match still has curves.

Deployment (every native arm). Offline reload as stock Qwen3ForCausalLM with 0 hooks and reload_max_logit_diff == 0.0;
the 12-gate uint16 mod-2^16 delta verifier (sealed_eval.verify_standalone_checkpoint); an exact edited-tensor ALLOWLIST
(only L8..L19 mlp.down_proj, plus gate/up if --refine-blocks includes them; every other tensor bit-identical); the
stock-shape config check; and an independent uint16 XOR-delta rollback (0 bits, 0.0 logits vs stock, involutive
re-apply). Footprint: safetensors bytes, parameter count and ms/forward on matched batches for stock, lane and every fold.

GO (per arm, logged): >= 90% of the lane's Both gain over stock retained, paired 95% CI lower bound vs lane > -5 pp,
held-out CodeKL <= 0.01 and ProseKL <= 0.01, exact uint16 rollback. If DIRECT also passes and the fold is not
significantly better, the cheaper direct route is recommended (Astra §4).

Persistence: fp32 deltas (deltas/*.pt), uint16 + XOR delta manifests (ckpt_*/rollback*), item-level predictions
(preds/*.json) and phaseF4_results.json are rewritten after EVERY arm.

A100 (repo root; add --extra-prose-jsonl <wikitext2.jsonl> for a richer generic covariance):
  python experiments/phaseF4_fold_to_stock.py --out-dir phaseF4_out
  # re-use the saved teacher (skips the lane compile):
  python experiments/phaseF4_fold_to_stock.py --out-dir phaseF4_out2 --teacher-lane-dir phaseF4_out/ckpt_teacher_lane
CPU wiring smoke (needs the Qwen checkpoints cached): add --smoke --device cpu --local-only.
Unit tests (CPU, toy models, no network): python -m unittest tests.test_phaseF4 -v
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import resource
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments.phaseD_solver_discovery import BRIDGE7, load_source_tracked_qt0_splits  # noqa: E402

# ================================================================================================ constants
LANE_LAYERS: Tuple[int, ...] = tuple(range(8, 20))        # HOP2 organ band (the folded band)
INIT_LAYERS: Tuple[int, ...] = tuple(range(8, 28))        # phaseE m_init: lanes initialised in L8..L27
EVAL_SEEDS: Tuple[int, int, int] = (87001, 87002, 87003)  # (10KV+Flip, 9KV_5s, 1Hop): final scoring only
VAL_SEEDS: Tuple[int, int, int] = (87101, 87102, 87103)   # rho selection only (fit-disjoint)
CAL_SEED, GUARD_SEED = 74001, 74002                       # the teacher's 64 cal prompts / 16 one-hop guards
SEALED_SEEDS = frozenset(range(90001, 90007)) | frozenset(int(s) for s in H.SEALED_SEEDS.values())
FORBIDDEN_SEEDS = frozenset({3001, 3002, 3003, 3004, 70001, 70002, CAL_SEED, GUARD_SEED, 76001, 76002, 77001, 77101,
                             80001, 80002, 80003, 84001, 84002, 84003, 86001, 86002, 86003, 86101, 88001,
                             89101, 89102, 89103, 89201, 89202, 89203}) | SEALED_SEEDS     # every other discovery asset
HOP_SPLITS = ["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"]
METRIC_OF = {"HOP2_10KV_SEALED": "10KV", "HOP2_EDGE_FLIP_SEALED": "Flip", "HOP2_PAIRED_BOTH": "Both",
             "HOP2_9KV_5s_SEALED": "9KV_5s", "HOP1_RETENTION_SEALED": "1Hop"}
ENDPOINTS = ("Both", "10KV", "Flip", "9KV_5s", "1Hop")
_LONG = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
_ROWS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "gate": "gate_proj", "up": "up_proj"}
_COLS = {"o": "o_proj", "down": "down_proj"}
_DOWN_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$")
TEACHER_TAG, CF_TAG, DIRECT_TAG = "F4-TEACHER-LANE", "F4-CLOSED-FORM", "F4-DIRECT-1P7B-TO-STOCK"
GO_RETAIN_FRAC, GO_CI_LO_MIN, GO_KL_CAP = 0.90, -0.05, 0.01
LAM_RET, LANE_RIDGE, TAU_INIT = 2.0, 0.05, 0.10
ARM_ORDER = ("closed_form", "fold_gn", "stock_gn", "direct")


# ================================================================================================ small utils
def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.astype(int).tolist() if x.dtype == bool else x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, torch.Tensor):
        return _jsonable(x.item() if x.numel() == 1 else x.detach().cpu().tolist())
    if isinstance(x, (torch.dtype, torch.device)):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def _peak_mem(dev: torch.device) -> Dict[str, float]:
    out = {"rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30 if sys.platform == "darwin" else 1 << 20), 2)}
    if dev.type == "cuda":
        out["cuda_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated(dev) / (1 << 30), 2)
        out["cuda_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(dev) / (1 << 30), 2)
    return out


def _reset_peak(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def _floats(s) -> List[float]:
    if isinstance(s, (list, tuple)):
        return [float(x) for x in s]
    return [float(x) for x in str(s).split(",") if x.strip()]


def _safe_rmtree(path: str, root: str) -> None:
    """Delete `path` only if it lies strictly inside `root` (never a user-supplied teacher dir outside --out-dir)."""
    rp, rr = os.path.realpath(path), os.path.realpath(root)
    if rp == rr or not rp.startswith(rr + os.sep):
        raise RuntimeError(f"refusing to delete {path!r}: not strictly inside the output directory {root!r}")
    if os.path.isdir(rp):
        shutil.rmtree(rp)


def head_dim_of(cfg) -> int:
    return int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)


def groups_by_layer(target_groups: Sequence[Tuple[int, int]]) -> Dict[int, List[int]]:
    by_l: Dict[int, List[int]] = {}
    for l, g in target_groups:
        by_l.setdefault(int(l), []).append(int(g))
    return by_l


def native_tensor_name(block_name: str) -> str:
    """'L8.mlp.down' -> 'model.layers.8.mlp.down_proj.weight'."""
    lpart, kind, blk = block_name.split(".")
    if kind != "mlp" or blk not in _LONG:
        raise ValueError(f"not a native MLP block name: {block_name!r}")
    return f"model.layers.{int(lpart[1:])}.mlp.{_LONG[blk]}.weight"


def down_keys(layers: Sequence[int]) -> List[str]:
    return [f"model.layers.{int(l)}.mlp.down_proj.weight" for l in layers]


# ================================================================================================ seeds / data
def check_seeds(seeds: Sequence[int], role: str) -> None:
    for s in seeds:
        if int(s) in SEALED_SEEDS:
            raise AssertionError(f"{role}: seed {s} belongs to sealed_suite_v1 (90001..90006 stay CLOSED)")
        if int(s) in FORBIDDEN_SEEDS:
            raise AssertionError(f"{role}: seed {s} collides with a fit/discovery seed used elsewhere")


def make_disc_hop(n: int, seeds: Sequence[int], tag: str) -> Dict[str, List[Dict[str, Any]]]:
    check_seeds(seeds, tag)
    s10, s9, s1 = seeds
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(n, 10, 2, s10)
    p9, t9, v9, _, _ = H.make_hop2_sealed(n, 9, 5, s9)
    p1, t1, v1, _, _ = H.make_hop2_sealed(n, 10, 2, s1, one_hop=True)
    return {
        "HOP2_10KV_SEALED": H._hop_items(f"{tag}10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items(f"{tag}F", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items(f"{tag}9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items(f"{tag}1", p1, t1, v1),
    }


def suite_prompts(suite: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    return [it["prompt"] for k in HOP_SPLITS for it in suite[k]]


def prompt_overlap(eval_suite, val_suite, fit_prompts: Sequence[str]) -> Dict[str, int]:
    ev, va, fit = suite_prompts(eval_suite), suite_prompts(val_suite), set(fit_prompts)
    vas = set(va)
    return {"eval_vs_fit": sum(p in fit for p in ev), "eval_vs_val": sum(p in vas for p in ev),
            "val_vs_fit": sum(p in fit for p in va)}


def enc_batches(tok, texts: Sequence[str], bs: int, side: str, max_len: Optional[int] = None) -> List[GN.Batch]:
    texts = list(texts)
    if not texts:
        return []
    old = tok.padding_side
    tok.padding_side = side
    try:
        kw: Dict[str, Any] = {"return_tensors": "pt", "padding": True}
        if max_len:
            kw.update(truncation=True, max_length=int(max_len))
        enc = tok(texts, **kw)
    finally:
        tok.padding_side = old
    return GN.make_batches(enc, int(bs))


@torch.no_grad()
def last_token_probs(model, batches: Sequence[GN.Batch]) -> List[torch.Tensor]:
    """Teacher next-token distribution at the last (answer) position of each left-padded prompt, FP32 on CPU."""
    dev = next(model.parameters()).device
    return [F.softmax(model(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, -1, :].float(), dim=-1).cpu()
            for ids, am in batches]


@torch.no_grad()
def last_token_kl(model, batches: Sequence[GN.Batch], teacher_probs: Sequence[torch.Tensor]) -> Dict[str, float]:
    dev = next(model.parameters()).device
    kl_sum, agree, n = 0.0, 0, 0
    for (ids, am), pT in zip(batches, teacher_probs):
        lp = F.log_softmax(model(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, -1, :].float(), dim=-1)
        pT = pT.to(dev)
        kl = (pT * (pT.clamp_min(1e-12).log() - lp)).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        agree += int((lp.argmax(dim=-1) == pT.argmax(dim=-1)).sum().item())
        n += int(ids.shape[0])
    return {"kl": kl_sum / max(n, 1), "agree": agree / max(n, 1), "n": n}


def teacher_caches(model, att_batches: Sequence[GN.Batch], out_batches: Sequence[GN.Batch],
                   target_groups: Sequence[Tuple[int, int]] = BRIDGE7):
    """(BRIDGE7 attention-probability cache on the cal prompts, last-token output distributions on the out prompts)."""
    att = GN._teacher_cache(model, list(att_batches), groups_by_layer(target_groups), {}, None)
    return att, last_token_probs(model, out_batches)


# ================================================================================================ lane accounting / teacher
def lane_extra_params(cfg0, add_kv: int, add_mlp: int, n_layers: Optional[int] = None) -> int:
    """Weights a GLOBAL +add_kv/+add_mlp quiet-lane expansion allocates (q/k/v rows, o cols, gate/up rows, down cols)."""
    hd = head_dim_of(cfg0)
    n_rep = cfg0.num_attention_heads // cfg0.num_key_value_heads
    d = cfg0.hidden_size
    dq, dk = n_rep * int(add_kv) * hd, int(add_kv) * hd
    per_layer = dq * d + 2 * dk * d + d * dq + 3 * int(add_mlp) * d
    return int(per_layer * (cfg0.num_hidden_layers if n_layers is None else n_layers))


def lane_active_params(n_lane_layers: int, add_mlp: int, hidden: int) -> int:
    """Weights the MLP-only HOP2 organ actually trains: n_layers * (gate rows + up rows + down cols)."""
    return int(n_lane_layers) * 3 * int(add_mlp) * int(hidden)


@torch.no_grad()
def inspect_lane(m_lane, mR, band: Sequence[int]) -> Dict[str, Any]:
    """Teacher sanity: expanded copy of mR, native slices bit-identical, MLP-lane writes only inside `band`, no head writes."""
    cfg0, cfg1 = mR.config, m_lane.config
    hd = head_dim_of(cfg0)
    q0, q1 = cfg0.num_attention_heads * hd, cfg1.num_attention_heads * hd
    f0, f1 = cfg0.intermediate_size, cfg1.intermediate_size
    if f1 <= f0:
        raise ValueError(f"teacher has no MLP lane (intermediate_size {f1} <= stock {f0})")
    if cfg1.hidden_size != cfg0.hidden_size or cfg1.num_hidden_layers != cfg0.num_hidden_layers:
        raise ValueError("teacher is not an expanded copy of the recipient (hidden size / depth differ)")
    sd0, sd1 = mR.state_dict(), m_lane.state_dict()
    base_exact = all(torch.equal(sd1[k][tuple(slice(0, s) for s in v0.shape)].detach().cpu(), v0.detach().cpu())
                     for k, v0 in sd0.items())
    mlp_w, head_w = {}, {}
    for l in range(cfg0.num_hidden_layers):
        layer = m_lane.model.layers[l]
        mlp_w[l] = float(layer.mlp.down_proj.weight[:, f0:].float().norm().item())
        head_w[l] = float(layer.self_attn.o_proj.weight[:, q0:].float().norm().item()) if q1 > q0 else 0.0
    mlp_layers = [l for l, v in mlp_w.items() if v > 0.0]
    head_layers = [l for l, v in head_w.items() if v > 0.0]
    out_of_band = [l for l in mlp_layers if l not in set(band)]
    rep = {"add_kv": int(cfg1.num_key_value_heads - cfg0.num_key_value_heads), "add_mlp": int(f1 - f0),
           "f0": int(f0), "f1": int(f1), "q0": int(q0), "q1": int(q1),
           "native_slices_bit_identical": bool(base_exact), "mlp_write_layers": mlp_layers,
           "mlp_write_norm_by_layer": {str(l): v for l, v in mlp_w.items() if v > 0.0},
           "head_write_layers": head_layers, "mlp_writes_out_of_band": out_of_band, "lane_is_empty": not mlp_layers}
    rep["ok"] = bool(base_exact and not out_of_band and not head_layers)
    return rep


@torch.no_grad()
def scale_lane_writes(m_lane, f0: int, layers: Sequence[int], alpha: float):
    """Lane dose path: appended down_proj columns (the lane write D_lane) scaled by alpha; alpha=0 is the stock function."""
    m = copy.deepcopy(m_lane)
    for l in layers:
        lin = m.model.layers[l].mlp.down_proj
        w = lin.weight.float()
        w[:, f0:].mul_(float(alpha))
        lin.weight.copy_(w.to(lin.weight.dtype))
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def teacher_cfg(lane_layers: Sequence[int], gn_steps: int, max_cg_iters: int = 24, n_diag_probes: int = 4):
    """PE-HOP2-MLP-GNv2 (experiments/phaseE_stacking.py cfg(range(8, 20), False, True, 'attention'))."""
    return QGN.QuietLaneGNConfig(active_layers=tuple(lane_layers), edit_head_lane=False, edit_mlp_lane=True,
                                 objective="attention", retention_mode="forward_kl", schedule="alternating",
                                 gn_steps=int(gn_steps), gamma_ridge=LANE_RIDGE, tau_init=TAU_INIT, lam_ret=LAM_RET,
                                 max_cg_iters=int(max_cg_iters), n_diag_probes=int(n_diag_probes))


def build_m_init(mR, code_fit_b, prose_fit_b, add_kv: int, add_mlp: int, init_layers: Sequence[int],
                 max_tokens_per_source: int = 1024):
    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=list(init_layers),
                                               max_tokens_per_source=max_tokens_per_source)
    m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=int(add_kv), add_mlp=int(add_mlp), z_attn_by_layer=z_a,
                                           z_mlp_by_layer=z_m, active_layers=list(init_layers), init_mode="masked_svd",
                                           split_gate_up_subspace=True)
    for p in m_init.parameters():
        p.requires_grad_(False)
    return m_init


def compile_teacher_lane(mR, mD, cal_b, ret_batches, code_fit_b, prose_fit_b, *, lane_layers=LANE_LAYERS,
                         init_layers=INIT_LAYERS, add_kv: int = 2, add_mlp: int = 256, gn_steps: int = 8,
                         target_groups=BRIDGE7, max_cg_iters: int = 24, n_diag_probes: int = 4, log=print):
    """Compile PE-HOP2-MLP-GNv2 exactly as experiments/phaseE_stacking.py does. Returns (QuietLaneGNResult, m_init)."""
    m_init = build_m_init(mR, code_fit_b, prose_fit_b, add_kv, add_mlp, init_layers)
    cfg = teacher_cfg(lane_layers, gn_steps, max_cg_iters, n_diag_probes)
    res = QGN.compile_quiet_lane_gn_v2(m_init, mR, mD, list(cal_b), list(ret_batches), list(target_groups), cfg, log=log)
    for p in res.model.parameters():
        p.requires_grad_(False)
    return res, m_init


@torch.no_grad()
def extract_appended_slices(m_exp, mR) -> Dict[str, Tuple[str, torch.Tensor]]:
    """Non-zero appended rows/cols of an expanded model (enough to rebuild m_init bit-exactly from the stock model)."""
    sd0 = mR.state_dict()
    out: Dict[str, Tuple[str, torch.Tensor]] = {}
    for k, v in m_exp.state_dict().items():
        v0 = sd0[k]
        if tuple(v.shape) == tuple(v0.shape):
            continue
        if v.dim() != 2:
            raise ValueError(f"unexpected expanded tensor {k} {tuple(v.shape)}")
        if v.shape[0] != v0.shape[0] and v.shape[1] == v0.shape[1]:
            axis, sl = "rows", v[v0.shape[0]:]
        elif v.shape[1] != v0.shape[1] and v.shape[0] == v0.shape[0]:
            axis, sl = "cols", v[:, v0.shape[1]:]
        else:
            raise ValueError(f"tensor {k} expanded along both axes")
        if bool((sl != 0).any()):
            out[k] = (axis, sl.detach().cpu().clone())
    return out


@torch.no_grad()
def rebuild_from_slices(mR, add_kv: int, add_mlp: int, slices: Dict[str, Tuple[str, torch.Tensor]]):
    """Expanded skeleton with stock native slices (and stock FP32 rotary buffers) + the saved appended slices."""
    m = QGN.build_quiet_lane_model_v2(mR, add_kv=int(add_kv), add_mlp=int(add_mlp), z_attn_by_layer=None,
                                      z_mlp_by_layer=None, active_layers=[], init_mode="none")
    sd = m.state_dict()
    for k, (axis, t) in slices.items():
        tgt = sd[k]
        if axis == "rows":
            tgt[tgt.shape[0] - t.shape[0]:].copy_(t.to(device=tgt.device, dtype=tgt.dtype))
        else:
            tgt[:, tgt.shape[1] - t.shape[1]:].copy_(t.to(device=tgt.device, dtype=tgt.dtype))
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


@torch.no_grad()
def fold_lane_deltas(m_init, deltas: Dict[str, torch.Tensor], alpha: float = 1.0):
    """m_init + alpha * compact lane deltas ("L8.mlp.down", ...) with the solver's FP32 add-then-cast (alpha=1 is
    bit-identical to QuietLaneGNResult.model)."""
    out = copy.deepcopy(m_init)
    for name, d in deltas.items():
        lpart, kind, blk = name.split(".")
        layer = out.model.layers[int(lpart[1:])]
        parent = layer.self_attn if kind == "attn" else layer.mlp
        if blk in _ROWS:
            lin, axis = getattr(parent, _ROWS[blk]), "rows"
        elif blk in _COLS:
            lin, axis = getattr(parent, _COLS[blk]), "cols"
        else:
            raise ValueError(f"unrecognised lane delta {name!r}")
        w = lin.weight.float()
        dd = d.to(device=w.device, dtype=torch.float32)
        if axis == "rows":
            w[w.shape[0] - dd.shape[0]:].add_(dd, alpha=float(alpha))
        else:
            w[:, w.shape[1] - dd.shape[1]:].add_(dd, alpha=float(alpha))
        lin.weight.copy_(w.to(lin.weight.dtype))
    for p in out.parameters():
        p.requires_grad_(False)
    return out.eval()


def save_teacher_payload(path: str, res, m_init, mR, recipe: Dict[str, Any]) -> Dict[str, Any]:
    payload = {"kind": "f4_teacher_lane", "recipe": dict(recipe),
               "fp32_deltas": {k: v.detach().cpu().clone() for k, v in res.fp32_deltas.items()},
               "m_init_slices": extract_appended_slices(m_init, mR),
               "history": res.history, "config": res.config, "total_matvecs": int(res.total_matvecs),
               "total_sec": float(res.total_sec)}
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return {"path": os.path.abspath(path), "bytes": os.path.getsize(path), "sha256": H.sha256_file(path),
            "n_delta_tensors": len(payload["fp32_deltas"]),
            "n_delta_params": int(sum(v.numel() for v in payload["fp32_deltas"].values())),
            "n_m_init_slices": len(payload["m_init_slices"])}


def load_teacher_payload(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


# ================================================================================================ bf16-aware folding
def _round_to(x: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """Round to storage dtype `dt` through FP32 (the library folds' FP32-add-then-cast path)."""
    return x.to(torch.float32).to(dt)


def _bits_changed(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.element_size() == 2:
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())
    if a.element_size() == 4:
        return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())
    return int((a != b).sum().item())


@torch.no_grad()
def gptq_round(T: torch.Tensor, M: torch.Tensor, dt: torch.dtype, block: int = 128, damp_rel: float = 1e-6) -> torch.Tensor:
    """Deterministic error-feedback rounding of target weights T (out x in) onto the `dt` grid, greedily minimising
    tr((Q - T) M (Q - T)^T) column by column (GPTQ / OBQ with the upper Cholesky factor of M^-1). No randomness."""
    T = T.to(torch.float64)
    n = T.shape[1]
    Hm = M.to(device=T.device, dtype=torch.float64).clone()
    Hm = 0.5 * (Hm + Hm.transpose(0, 1))
    diag = torch.diagonal(Hm)
    dead = diag <= 0
    live = diag[~dead]
    base = float(live.mean().item()) if live.numel() else 1.0
    if bool(dead.any()):
        idx = torch.nonzero(dead).reshape(-1)
        Hm[idx, idx] = base
    Hm.diagonal().add_(damp_rel * base)
    L = torch.linalg.cholesky(Hm)
    U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    W = T.clone()
    Q = torch.empty_like(T)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        E1 = torch.empty_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(cnt):
            w = W1[:, i]
            q = _round_to(w, dt).to(torch.float64)
            Q[:, i1 + i] = q
            e = (w - q) / U1[i, i]
            if i + 1 < cnt:
                W1[:, i + 1:].sub_(e.unsqueeze(1) * U1[i, i + 1:].unsqueeze(0))
            E1[:, i] = e
        if i2 < n:
            W[:, i2:].sub_(E1 @ U[i1:i2, i2:])
    return _round_to(Q, dt)


@torch.no_grad()
def fold_delta_rounded(W0: torch.Tensor, delta: torch.Tensor, M: Optional[torch.Tensor] = None, mode: str = "best",
                       block: int = 128) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Fold `delta` into storage weights `W0`. 'nearest' rounds the exact FP64 sum through FP32 to W0's dtype; for an
    FP32 delta that equals ActiveSliceLinear.fold_into_copy (FP32 addition is the correctly rounded exact sum), and for
    an exact FP64 realised delta it reproduces the folded weights bit-exactly. 'gptq' = error-feedback rounding in metric
    M (input-dim second moment of this linear map); 'best' = whichever has the smaller M-weighted error tr(E M E^T).
    Without M every mode is 'nearest'."""
    if mode not in ("nearest", "gptq", "best"):
        raise ValueError(f"unknown fold rounding {mode!r}")
    dt, dev = W0.dtype, W0.device
    dd = delta.to(device=dev, dtype=torch.float64)
    T = W0.double() + dd
    near = _round_to(T, dt)
    chosen, used = near, "nearest"
    info: Dict[str, Any] = {"mode_requested": mode, "n_entries": int(W0.numel())}
    if M is not None and mode != "nearest":
        Md = M.to(device=dev, dtype=torch.float64)

        def _J(Qx: torch.Tensor) -> float:
            E = Qx.double() - T
            return float(((E @ Md) * E).sum().item())

        info["J_signal"] = float(((dd @ Md) * dd).sum().item())
        try:
            q_g = gptq_round(T, Md, dt, block=block)
            j_n, j_g = _J(near), _J(q_g)
            info.update(J_nearest=j_n, J_gptq=j_g)
            if mode == "gptq" or j_g < j_n:
                chosen, used = q_g, "gptq"
        except RuntimeError as exc:          # torch.linalg.LinAlgError subclasses RuntimeError
            info["gptq_error"] = str(exc)[:300]
    R = chosen.double() - W0.double()
    dn = float(dd.norm().item())
    info.update(mode_used=used, changed_entries=_bits_changed(chosen, W0), target_fro=dn,
                realized_fro=float(R.norm().item()), rel_err_fro=float((R - dd).norm().item()) / max(dn, 1e-30))
    return chosen, info


@torch.no_grad()
def fold_native(base, deltas: Dict[str, torch.Tensor], metric: Optional[Dict[int, torch.Tensor]] = None,
                mode: str = "best"):
    """Copy of `base` with every named native tensor folded (+delta, bf16-aware for down_proj when a metric is given)."""
    m = copy.deepcopy(base)
    params = dict(m.named_parameters())
    info: Dict[str, Any] = {}
    for name, d in deltas.items():
        p = params[name]
        M = None
        mm = _DOWN_RE.match(name)
        if mm is not None and metric is not None:
            M = metric.get(int(mm.group(1)))
        new, inf = fold_delta_rounded(p.data, d, M, mode)
        p.data.copy_(new)
        info[name] = inf
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval(), info


@torch.no_grad()
def realized_deltas(model, base, names: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Exact (FP64) realised displacement of named tensors: base + R == model bit-exactly after `fold_native`."""
    pm, pb = dict(model.named_parameters()), dict(base.named_parameters())
    return {n: (pm[n].detach().double() - pb[n].detach().double().to(pm[n].device)).cpu() for n in names}


def bf16_survival(intended: Dict[str, torch.Tensor], realized: Dict[str, torch.Tensor],
                  fold_info: Optional[Dict[Any, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """How much of the intended FP32 native edit survives the bf16 fold (Fable's "bf16 trap" diagnostic)."""
    num = den = cross = rn = 0.0
    changed = 0
    for n, R in realized.items():
        R = R.float()
        rn += float(R.pow(2).sum().item())
        changed += int((R != 0).sum().item())
        D = intended.get(n)
        if D is None:
            continue
        D = D.float()
        num += float((R - D).pow(2).sum().item())
        den += float(D.pow(2).sum().item())
        cross += float((R * D).sum().item())
    out: Dict[str, Any] = {"intended_fro": math.sqrt(den), "realized_fro": math.sqrt(rn),
                           "rel_err_fro": math.sqrt(num / den) if den > 0 else None,
                           "projection_fraction": cross / den if den > 0 else None,
                           "changed_entries_vs_stock": changed}
    if fold_info:
        js = sum(float(i.get("J_signal", 0.0)) for i in fold_info.values())
        jn = sum(float(i.get("J_nearest", 0.0)) for i in fold_info.values())
        jg = sum(float(i.get("J_gptq", 0.0)) for i in fold_info.values())
        modes: Dict[str, int] = {}
        for i in fold_info.values():
            modes[i.get("mode_used", "?")] = modes.get(i.get("mode_used", "?"), 0) + 1
        out.update({"M_weighted_rel_err_nearest": math.sqrt(jn / js) if js > 0 else None,
                    "M_weighted_rel_err_gptq": math.sqrt(jg / js) if js > 0 and jg > 0 else None,
                    "modes_used": modes})
    return out


# ================================================================================================ Step A: closed form
@torch.no_grad()
def collect_fold_stats(model, f0: int, layers: Sequence[int], sources: Dict[str, Sequence[GN.Batch]],
                       with_lane: bool = True, store: str = "cpu") -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Per source, per layer, over VALID tokens only (attention_mask): A = sum h h^T (FP64; h = the first f0 dims of the
    down_proj input, i.e. the native post-SwiGLU activation), and if `with_lane`: B = sum y h^T and yy = sum ||y||^2 with
    y = W_down[:, f0:] a_lane (the lane's MLP write; a_lane = the appended down_proj inputs). Sums, not means, so sources
    pool exactly."""
    dev = next(model.parameters()).device
    d_out = int(model.config.hidden_size)
    if with_lane and int(model.config.intermediate_size) <= int(f0):
        raise ValueError("with_lane=True needs an expanded model (intermediate_size > f0)")
    box: Dict[str, Any] = {}

    def _hook(l: int):
        def pre_hook(mod, args):
            h = args[0]
            hv = h.reshape(-1, h.shape[-1])[box["mask"]]
            hn = hv[:, :f0].to(torch.float64)
            acc = box["acc"][l]
            acc["A"].addmm_(hn.transpose(0, 1), hn)
            acc["n"] += int(hn.shape[0])
            if with_lane:
                y = F.linear(hv[:, f0:].float(), mod.weight[:, f0:].float()).to(torch.float64)
                acc["B"].addmm_(y.transpose(0, 1), hn)
                acc["yy"] += float((y * y).sum().item())
            return None
        return pre_hook

    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    handles = []
    try:
        for l in layers:
            handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_hook(int(l))))
        for src, batches in sources.items():
            box["acc"] = {int(l): {"A": torch.zeros(f0, f0, dtype=torch.float64, device=dev),
                                   "B": torch.zeros(d_out, f0, dtype=torch.float64, device=dev) if with_lane else None,
                                   "yy": 0.0, "n": 0} for l in layers}
            for ids, am in batches:
                ids_d, am_d = ids.to(dev), am.to(dev)
                box["mask"] = am_d.bool().reshape(-1)
                model(ids_d, attention_mask=am_d, use_cache=False)
            out[src] = {l: {"A": a["A"].to(store), "B": a["B"].to(store) if a["B"] is not None else None,
                            "yy": float(a["yy"]), "n": int(a["n"])} for l, a in box["acc"].items()}
            del box["acc"]
    finally:
        for hd in handles:
            hd.remove()
    return out


def _src_mean(stats, name: str, l: int, dev) -> Optional[Dict[str, Any]]:
    s = stats.get(name, {}).get(l)
    if s is None or int(s["n"]) == 0:
        return None
    n = float(s["n"])
    return {"A": s["A"].to(dev) / n, "B": (s["B"].to(dev) / n) if s["B"] is not None else None,
            "yy": float(s["yy"]) / n, "n": int(s["n"])}


def _avg_moments(parts: Sequence[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    k = float(len(parts))
    has_b = parts[0]["B"] is not None
    return {"A": sum(p["A"] for p in parts) / k, "B": (sum(p["B"] for p in parts) / k) if has_b else None,
            "yy": sum(p["yy"] for p in parts) / k, "n": int(sum(p["n"] for p in parts))}


def layer_moments(stats, l: int, w_task: float = 0.5, sigma_mode: str = "unit", dev=None) -> Dict[str, Any]:
    """Token-mean moments of one layer: task = cal+guard tokens pooled; generic = 50/50 code/prose domain average;
    mix = w_task * task + (1 - w_task) * generic; S = generic second moment (the covariance-weighted ridge)."""
    task = _src_mean(stats, "task", l, dev)
    gen = _avg_moments([_src_mean(stats, "code", l, dev), _src_mean(stats, "prose", l, dev)])
    if task is None or gen is None:
        raise ValueError(f"layer {l}: the closed form needs both task and generic tokens")
    w = float(w_task)
    A_mix = w * task["A"] + (1.0 - w) * gen["A"]
    B_mix = (w * task["B"] + (1.0 - w) * gen["B"]) if task["B"] is not None else None
    S = gen["A"]
    n_h = A_mix.shape[0]
    s = float(torch.trace(A_mix).item()) / n_h
    s_S = float(torch.trace(S).item()) / n_h
    if sigma_mode == "unit":
        P = S * (s / max(s_S, 1e-300))
    elif sigma_mode == "raw":
        P = S
    else:
        raise ValueError(f"unknown sigma_mode {sigma_mode!r}")
    return {"A_mix": A_mix, "B_mix": B_mix, "P": P, "s": s, "s_S": s_S, "fit_task": task, "fit_gen": gen,
            "val_task": _src_mean(stats, "val_task", l, dev),
            "val_gen": _avg_moments([_src_mean(stats, "val_code", l, dev), _src_mean(stats, "val_prose", l, dev)])}


def build_metric(mom: Dict[str, Any], rho: float, eps_rel: float) -> Tuple[torch.Tensor, float, float]:
    """M = A_mix + rho * S + eps I (symmetrised); eps = eps_rel * mean eigenvalue of A_mix."""
    M = mom["A_mix"] + float(rho) * mom["P"]
    M = 0.5 * (M + M.transpose(0, 1))
    eps = float(eps_rel) * float(mom["s"])
    M.diagonal().add_(eps)
    return M, float(mom["s"]), eps


def solve_layer(M: torch.Tensor, B: torch.Tensor, max_tries: int = 6) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """dD = B M^-1 (FP64 Cholesky; escalating extra diagonal damping only if M is numerically not PD)."""
    base = max(float(torch.diagonal(M).mean().item()), 1e-300)
    extra = 0.0
    eye = None
    for t in range(int(max_tries)):
        if extra > 0.0:
            if eye is None:
                eye = torch.eye(M.shape[0], dtype=M.dtype, device=M.device)
            Mt = M + extra * eye
        else:
            Mt = M
        L, info = torch.linalg.cholesky_ex(Mt)
        if int(info.item()) == 0:
            X = torch.cholesky_solve(B.transpose(0, 1).contiguous(), L)
            dD = X.transpose(0, 1).contiguous()
            res = float((dD @ Mt - B).norm().item() / max(float(B.norm().item()), 1e-300))
            return dD, {"chol_tries": t + 1, "extra_eps_abs": extra, "normal_eq_rel_resid": res, "M_used": Mt}
        extra = base * (1e-10 * (100.0 ** t))
    raise RuntimeError("closed-form system matrix is not positive definite after damping")


def _quad(dD: torch.Tensor, A: torch.Tensor) -> float:
    return float(((dD @ A) * dD).sum().item())


def layer_diagnostics(dD: torch.Tensor, mom: Dict[str, Any]) -> Dict[str, Any]:
    """Explained fraction of the lane write, 1 - E||dD h - y||^2 / E||y||^2, on fit and fit-disjoint val tokens, plus the
    fold's and the lane's mean squared write on each token set."""
    out: Dict[str, Any] = {"dD_fro": float(dD.norm().item())}
    for key in ("fit_task", "fit_gen", "val_task", "val_gen"):
        src = mom.get(key)
        if src is None or src["B"] is None:
            continue
        fold_ms = _quad(dD, src["A"])
        resid = fold_ms - 2.0 * float((dD * src["B"]).sum().item()) + src["yy"]
        out[f"{key}_explained"] = (1.0 - resid / src["yy"]) if src["yy"] > 0 else None
        out[f"{key}_lane_write_ms"] = src["yy"]
        out[f"{key}_fold_write_ms"] = fold_ms
        out[f"{key}_n_tokens"] = src["n"]
    return out


@torch.no_grad()
def closed_form_sweep(mR, stats, layers: Sequence[int], rhos: Sequence[float], *, w_task: float = 0.5,
                      sigma_mode: str = "unit", eps_rel: float = 1e-6, fold_mode: str = "best", dev=None,
                      log: Optional[Callable[[str], None]] = None) -> Dict[float, Dict[str, Any]]:
    """For every rho: per-layer dD (FP32 copy kept), its metric M (FP64, CPU), diagnostics, and a stock copy with every
    layer's down_proj folded (bf16-aware in M)."""
    dev = dev if dev is not None else next(mR.parameters()).device
    out: Dict[float, Dict[str, Any]] = {}
    for r in rhos:
        m = copy.deepcopy(mR)
        for p in m.parameters():
            p.requires_grad_(False)
        out[float(r)] = {"model": m.eval(), "deltas": {}, "metric": {}, "layers": {}}
    for l in layers:
        mom = layer_moments(stats, int(l), w_task=w_task, sigma_mode=sigma_mode, dev=dev)
        if mom["B_mix"] is None:
            raise ValueError("closed form needs lane-write statistics (collect_fold_stats(..., with_lane=True))")
        for r, slot in out.items():
            M, s, eps = build_metric(mom, r, eps_rel)
            dD, sol = solve_layer(M, mom["B_mix"])
            M = sol.pop("M_used")
            name = f"model.layers.{int(l)}.mlp.down_proj.weight"
            lin = slot["model"].model.layers[int(l)].mlp.down_proj
            new_w, finfo = fold_delta_rounded(lin.weight.data, dD.float(), M, fold_mode)
            lin.weight.data.copy_(new_w)
            slot["deltas"][name] = dD.float().cpu()
            slot["metric"][int(l)] = M.cpu()
            slot["layers"][int(l)] = {"scale_mean_eig": s, "eps_abs": eps, **sol, **layer_diagnostics(dD, mom), "fold": finfo}
            del M, dD
        del mom
        if log is not None:
            ex = {r: out[r]["layers"][int(l)].get("val_task_explained") for r in out}
            log(f"    [closed form L{l}] val-task explained by rho: " +
                ", ".join(f"{r:g}:{(v if v is not None else float('nan')):.3f}" for r, v in ex.items()))
    return out


def select_rho(table: Sequence[Dict[str, Any]], kl_cap: float) -> Dict[str, Any]:
    feas = [r for r in table if r["feasible"]]
    if feas:
        best = min(feas, key=lambda r: (r["val_task_kl_to_lane"], -r["rho"]))
        rule = f"min val last-token KL to the lane among rho with match Code AND Prose KL <= {kl_cap}"
    else:
        best = min(table, key=lambda r: (r["J"], -r["rho"]))
        rule = f"no rho has match Code AND Prose KL <= {kl_cap}: min (val KL + {LAM_RET} * mean match KL)"
    return {"rho": float(best["rho"]), "rule": rule, "n_feasible": len(feas)}


def metric_from_model(model, f0: int, layers: Sequence[int], sources: Dict[str, Sequence[GN.Batch]], rho: float,
                      w_task: float, sigma_mode: str, eps_rel: float, dev) -> Dict[int, torch.Tensor]:
    """Fold metric M_l = A_mix + rho S + eps I measured on `model`'s own trajectory (no lane needed)."""
    st = collect_fold_stats(model, f0, layers, sources, with_lane=False)
    met: Dict[int, torch.Tensor] = {}
    for l in layers:
        mom = layer_moments(st, int(l), w_task=w_task, sigma_mode=sigma_mode, dev=dev)
        M, _, _ = build_metric(mom, rho, eps_rel)
        met[int(l)] = M.cpu()
        del mom, M
    del st
    return met


# ================================================================================================ Step B: native GN problem
class NativeMLPProblem(QGN.QuietLaneProblem):
    """Exact FP32 GN problem on NATIVE (stock-shape) MLP slices: the native-slice wrapper F4 needs.

    `QuietLaneProblem.__init__` wraps only APPENDED lane slices and raises on a stock-shape model, so it is deliberately
    not called. This constructor sets the identical attribute set and wraps FULL native slices with
    `ActiveSliceLinear(start=0)` (down_proj: all input columns; gate/up: all rows). Every inherited method (exact
    forward-AD JVP, exact VJP, J^T C J products, block-Jacobi probes, forward-KL retention, BRIDGE7 attention KL, folded
    ridge) then runs verbatim on the native weights. `delta` is the displacement from `m_start` (the ridge anchors there),
    so a refine from the closed-form fold polishes around it instead of being pulled back towards stock.

    Added on top (exact, PSD): a last-position output KL to a teacher, w_out * mean_b KL(p_T || p_theta) over
    `out_batches`, with GGN block J^T F(p_theta) J (the parent's donor_logit_kl construction). `materialize_folded_model`
    folds with `fold_delta_rounded` (error-feedback bf16 rounding in `fold_metric` for down_proj, if given), so the folded-
    BF16 acceptance check scores exactly the checkpoint that is deployed.
    """

    def __init__(self, m_start, mR, att_batches, ret_group_batches, target_groups, cfg, *,
                 teacher_att_cache=None, out_batches: Sequence[GN.Batch] = (),
                 teacher_out_probs: Sequence[torch.Tensor] = (), out_weight: float = 1.0,
                 native_blocks: Sequence[str] = ("down",), fold_metric: Optional[Dict[int, torch.Tensor]] = None,
                 fold_mode: str = "best"):
        if cfg.objective not in ("attention", "none"):
            raise ValueError(f"NativeMLPProblem supports objective 'attention' or 'none', got {cfg.objective!r}")
        c0, c1 = mR.config, m_start.config
        for f in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers"):
            if getattr(c0, f) != getattr(c1, f):
                raise ValueError(f"m_start is not stock-shaped ({f}: {getattr(c1, f)} vs {getattr(c0, f)})")
        self.cfg = cfg
        self.dev = next(m_start.parameters()).device
        self.m_exp_ref = m_start
        self.mR_cfg = mR.config
        self.mc = QGN._copy_model_to_fp32_eager(m_start)
        self.att_batches = list(att_batches)
        self.ret_batches = list(ret_group_batches)
        self.logit_batches: List[GN.Batch] = []
        self.matvec_count = 0
        self.wrapped: List[Tuple[Any, str, QGN.ActiveSliceLinear, str]] = []
        for l in cfg.active_layers:
            mlp = self.mc.model.layers[l].mlp
            for blk in native_blocks:
                if blk not in _LONG:
                    raise ValueError(f"unknown native MLP block {blk!r}")
                attr = _LONG[blk]
                w = QGN.ActiveSliceLinear(getattr(mlp, attr), axis="cols" if blk == "down" else "rows", start=0,
                                          block_name=f"L{l}.mlp.{blk}")
                setattr(mlp, attr, w)
                self.wrapped.append((mlp, attr, w, "out" if blk == "down" else "in"))
        if not self.wrapped:
            raise ValueError("no native blocks to edit")
        self.params = [w.delta for _, _, w, _ in self.wrapped]
        self.roles = [r for _, _, _, r in self.wrapped]
        self.block_names = [w.block_name for _, _, w, _ in self.wrapped]
        self.by_l = groups_by_layer(target_groups)
        self.tgt_ls = sorted(self.by_l)
        self.student_by_l = {l: list(gs) for l, gs in self.by_l.items()}        # target_mode "stock"
        self.lw_of = {l: (3.0 if l in cfg.heavy_layers else 1.0) for l in self.tgt_ls}
        self.w_sum = max(sum(self.lw_of.values()), 1.0)
        self.n_att = max(len(self.att_batches), 1)
        self.n_logit = 1
        self.pD_log_cache = None
        self.pT_cache = None
        if cfg.objective == "attention":
            if teacher_att_cache is None or len(teacher_att_cache) != len(self.att_batches) or not self.tgt_ls:
                raise ValueError("objective='attention' needs target groups and one teacher cache entry per att batch")
            self.pT_cache = []
            for bi in range(len(teacher_att_cache)):
                d: Dict[int, torch.Tensor] = {}
                for l in self.tgt_ls:
                    pt = teacher_att_cache[bi][l].float()
                    d[l] = pt / pt.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                self.pT_cache.append(d)
        self.out_batches = list(out_batches)
        self.out_probs = [p.float() for p in teacher_out_probs]
        if len(self.out_probs) != len(self.out_batches):
            raise ValueError("teacher_out_probs must have one entry per out batch")
        self.out_w = float(out_weight)
        self.n_out = max(len(self.out_batches), 1)
        self.fold_metric = fold_metric
        self.fold_mode = fold_mode
        self.last_fold_info: Dict[str, Dict[str, Any]] = {}

    def _out_loss(self, need_grad: bool) -> float:
        tot = 0.0
        for bi, (ids, am) in enumerate(self.out_batches):
            ids_d, am_d = ids.to(self.dev), am.to(self.dev)
            pT = self.out_probs[bi].to(self.dev)
            with torch.set_grad_enabled(need_grad):
                lg = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
                lp = F.log_softmax(lg, dim=-1)
                kl = (pT * (pT.clamp_min(1e-12).log() - lp)).sum(dim=-1).mean() * (self.out_w / self.n_out)
            tot += float(kl.detach().item())
            if need_grad and kl.requires_grad:
                kl.backward()
            del lg, lp, kl
        return tot

    def eval_loss_and_grad(self, need_grad: bool = True, active_idxs=None):
        total, task, ret, reg, g_list, diag = super().eval_loss_and_grad(need_grad=need_grad, active_idxs=active_idxs)
        diag["att_kl"], diag["out_kl"] = task, 0.0
        if not self.out_batches:
            return total, task, ret, reg, g_list, diag
        if need_grad:
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()
        out = self._out_loss(need_grad)
        if need_grad and g_list is not None:
            idxs = list(range(len(self.params))) if active_idxs is None else list(active_idxs)
            for j, i in enumerate(idxs):
                gp = self.params[i].grad
                if gp is not None:
                    g_list[j].add_(gp.detach())
        diag["out_kl"] = out
        return total + out, task + out, ret, reg, g_list, diag

    def exact_ggn_vp(self, idxs, v_list, include_ridge: bool = True):
        out = super().exact_ggn_vp(idxs, v_list, include_ridge=include_ridge)
        if not self.out_batches:
            return out
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
        for bi, (ids, am) in enumerate(self.out_batches):
            ids_d, am_d = ids.to(self.dev), am.to(self.dev)
            prim, tang = self.exact_jvp_logits(ids_d, am_d, idxs, v_list, slice_mode="last")
            with torch.no_grad():
                pc = F.softmax(prim, dim=-1)
                cvp = RO.softmax_fisher_vp(pc, tang) * (self.out_w / (max(int(prim.shape[0]), 1) * self.n_out))
            del prim, tang, pc
            lg = self.mc(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
            if lg.requires_grad:
                lg.backward(cvp)
            del lg, cvp
        for j, i in enumerate(idxs):
            gp = self.params[i].grad
            if gp is not None:
                out[j].add_(gp.detach())
        return out

    @torch.no_grad()
    def eval_folded_loss(self, folded):
        total, task, ret = super().eval_folded_loss(folded)
        out = 0.0
        for bi, (ids, am) in enumerate(self.out_batches):
            ids_d, am_d = ids.to(self.dev), am.to(self.dev)
            pT = self.out_probs[bi].to(self.dev)
            lp = F.log_softmax(folded(ids_d, attention_mask=am_d, use_cache=False).logits[:, -1, :].float(), dim=-1)
            out += float(((pT * (pT.clamp_min(1e-12).log() - lp)).sum(dim=-1).mean() * (self.out_w / self.n_out)).item())
        return total + out, task + out, ret

    @torch.no_grad()
    def materialize_folded_model(self, dtype=None):
        folded = copy.deepcopy(self.m_exp_ref)
        if dtype is not None:
            for p in folded.parameters():
                p.data = p.data.to(dtype=dtype)
        info: Dict[str, Dict[str, Any]] = {}
        for _, attr, w, _ in self.wrapped:
            l = int(w.block_name.split(".")[0][1:])
            lin = getattr(folded.model.layers[l].mlp, attr)
            M = self.fold_metric.get(l) if (self.fold_metric is not None and attr == "down_proj") else None
            new_w, finfo = fold_delta_rounded(lin.weight.data, w.delta.detach(), M, self.fold_mode)
            lin.weight.data.copy_(new_w)
            info[native_tensor_name(w.block_name)] = finfo
        self.last_fold_info = info
        for p in folded.parameters():
            p.requires_grad_(False)
        return folded.to(self.dev).eval()


def native_gn_cfg(n_steps: int, native_ridge: float = LANE_RIDGE, max_cg_iters: int = 24, n_diag_probes: int = 4,
                  layers: Sequence[int] = LANE_LAYERS):
    return QGN.QuietLaneGNConfig(active_layers=tuple(layers), edit_head_lane=False, edit_mlp_lane=True,
                                 objective="attention", target_mode="stock", retention_mode="forward_kl",
                                 schedule="joint", gn_steps=int(n_steps), gamma_ridge=float(native_ridge),
                                 tau_init=TAU_INIT, lam_ret=LAM_RET, max_cg_iters=int(max_cg_iters),
                                 n_diag_probes=int(n_diag_probes))


def gn_refine(prob, cfg, n_steps: int, log: Callable[[str], None] = print, tag: str = "") -> Dict[str, Any]:
    """Deterministic GN v2 steps on every native block (joint schedule) with the SAME step / PCG / trust-region /
    folded-BF16 acceptance logic as QGN.compile_quiet_lane_gn_v2 (mirrors experiments/phaseF1_caesar_2x2.gn_run).
    Restores the best folded-feasible snapshot at the end."""
    t0 = time.time()
    best_snap = prob.snapshot()
    start_folded = best_folded = float("inf")
    if cfg.check_folded_bf16:
        f0 = prob.materialize_folded_model(dtype=cfg.bf16_dtype)
        start_folded, _, _ = prob.eval_folded_loss(f0)
        best_folded = start_folded
        del f0
    tau = float(cfg.tau_init)
    history: List[Dict[str, Any]] = []
    for k in range(int(n_steps)):
        idxs = prob.active_indices("all")
        loss0, task0, ret0, reg0, g_list, diag0 = prob.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
        g_norm = QGN._norm_list(g_list)
        scales = prob.estimate_block_jacobi_scales(idxs)
        snap0 = prob.snapshot()
        trials: List[Dict[str, Any]] = []
        accepted = False
        for trial_idx in range(cfg.max_lm_trials):
            def _mv(v_in, _tau=tau):
                hv = prob.exact_ggn_vp(idxs, v_in, include_ridge=True)
                for j, sc in enumerate(scales):
                    hv[j].add_(v_in[j], alpha=_tau * sc)
                return hv

            inv_M = [1.0 / (sc + tau * sc) for sc in scales]
            s_vec, cg_info = QGN.solve_pcg(_mv, [-g for g in g_list], inv_M, rtol=cfg.cg_rtol, max_iters=cfg.max_cg_iters)
            g_dot_s = QGN._dot_list(g_list, s_vec)
            sHs = QGN._dot_list(s_vec, prob.exact_ggn_vp(idxs, s_vec, include_ridge=True))
            pred_red = -g_dot_s - 0.5 * sHs
            s_norm = QGN._norm_list(s_vec)
            if g_dot_s >= 0.0 or pred_red <= 1e-12:
                trials.append({"trial": trial_idx, "tau": tau, "status": "non_descent", "g_dot_s": g_dot_s,
                               "pred_red": pred_red, "s_norm": s_norm, "cg": cg_info})
                tau = min(cfg.tau_max, tau * 4.0)
                continue
            step_alpha, trial_ok = 1.0, False
            for ls_i in range(4):
                prob.restore(snap0)
                prob.apply_step(idxs, s_vec, alpha=step_alpha)
                loss1, task1, ret1, reg1, _, diag1 = prob.eval_loss_and_grad(need_grad=False, active_idxs=idxs)
                actual = loss0 - loss1
                pred_s = -step_alpha * g_dot_s - 0.5 * step_alpha ** 2 * sHs
                rho = actual / max(pred_s, 1e-12)
                trec = {"trial": trial_idx, "ls": ls_i, "tau": tau, "alpha": step_alpha, "loss0": loss0, "loss1": loss1,
                        "task1": task1, "att1": diag1.get("att_kl"), "out1": diag1.get("out_kl"), "ret1": ret1,
                        "reg1": reg1, "actual_red": actual, "pred_red": pred_s, "rho": rho,
                        "s_norm": s_norm * step_alpha, "cg": cg_info}
                if actual > 0.0 and rho >= cfg.rho_accept:
                    trec["status"] = "accepted"
                    if cfg.check_folded_bf16:
                        fc = prob.materialize_folded_model(dtype=cfg.bf16_dtype)
                        floss, ftask, fret = prob.eval_folded_loss(fc)
                        trec.update({"folded_loss": floss, "folded_task": ftask, "folded_ret": fret, "fold_gap": floss - loss1})
                        if floss < best_folded:
                            best_folded, best_snap = floss, prob.snapshot()
                        del fc
                    else:
                        best_snap = prob.snapshot()
                    trials.append(trec)
                    trial_ok = accepted = True
                    if step_alpha == 1.0 and rho >= cfg.rho_good:
                        tau = max(cfg.tau_min, tau * 0.5)
                    elif rho < 0.25:
                        tau = min(cfg.tau_max, tau * 2.0)
                    log(f"    [F4-GN {tag} {k + 1}/{n_steps}] tau={trec['tau']:.4f} a={step_alpha:.2f} rho={rho:.2f} "
                        f"cg={cg_info['iters']}({cg_info['exit']}) | loss {loss0:.4f}->{loss1:.4f} "
                        f"(att {diag0.get('att_kl', 0.0):.4f}->{diag1.get('att_kl', 0.0):.4f}, "
                        f"out {diag0.get('out_kl', 0.0):.4f}->{diag1.get('out_kl', 0.0):.4f}, ret {ret0:.4f}->{ret1:.4f})"
                        + (f" folded={trec['folded_loss']:.4f}" if "folded_loss" in trec else ""))
                    break
                trec["status"] = "rejected_ls"
                trials.append(trec)
                step_alpha *= 0.5
            if trial_ok:
                break
            prob.restore(snap0)
            tau = min(cfg.tau_max, tau * 4.0)
        history.append({"step": k + 1, "subset": "all", "accepted": accepted, "loss0": loss0, "task0": task0,
                        "att0": diag0.get("att_kl"), "out0": diag0.get("out_kl"), "ret0": ret0, "reg0": reg0,
                        "g_norm": g_norm, "scales": [round(float(s), 8) for s in scales], "trials": trials})
        if not accepted:
            prob.restore(snap0)
            log(f"    [F4-GN {tag} {k + 1}/{n_steps}] no acceptable step; stopping")
            break
    prob.restore(best_snap)
    return {"history": history, "accepted_steps": int(sum(1 for h in history if h["accepted"])),
            "start_folded_loss": start_folded, "best_folded_loss": best_folded, "final_tau": tau,
            "matvecs": int(prob.matvec_count), "sec": round(time.time() - t0, 2)}


# ================================================================================================ deployment verification
@torch.no_grad()
def xor_delta_roundtrip(ck_dir: str, mR, out_dir: str, ids, am, dense_threshold: float = 0.33) -> Dict[str, Any]:
    """Independent uint16 XOR delta: x = bits(edited) ^ bits(stock) per changed bf16 tensor (sparse or dense), saved as
    safetensors + SHA-256 manifest; then a FRESH offline reload is XOR-ed with the delta READ BACK FROM DISK and must be
    bit-identical to stock (0 bits, 0.0 logits, state-dict SHA); XOR-ing again must restore the edited tensors."""
    from safetensors.torch import load_file, save_file
    os.makedirs(out_dir, exist_ok=True)
    dev, dtype = next(mR.parameters()).device, next(mR.parameters()).dtype
    edited = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=dtype, local_files_only=True).to(dev).eval()
    sd_e, alias = H._canonical_names(edited)
    sd_s = mR.state_dict()
    tensors: Dict[str, torch.Tensor] = {}
    entries: Dict[str, Dict[str, Any]] = {}
    non16_changed: List[str] = []
    for k, te in sd_e.items():
        if k in alias:
            continue
        ts = sd_s[k]
        if te.element_size() != 2 or te.dtype != ts.dtype or tuple(te.shape) != tuple(ts.shape):
            if tuple(te.shape) != tuple(ts.shape) or not torch.equal(te.detach().cpu(), ts.detach().cpu()):
                non16_changed.append(k)
            continue
        x = torch.bitwise_xor(te.detach().cpu().contiguous().view(torch.int16),
                              ts.detach().cpu().contiguous().view(torch.int16)).reshape(-1)
        nz = torch.nonzero(x).reshape(-1)
        if nz.numel() == 0:
            continue
        e = {"shape": list(te.shape), "dtype": str(te.dtype), "nnz": int(nz.numel()),
             "stock_sha256": H.tensor_sha256(ts), "edited_sha256": H.tensor_sha256(te)}
        if nz.numel() > dense_threshold * x.numel():
            e["mode"] = "dense"
            tensors[f"{k}::xor"] = x.contiguous()
        else:
            e["mode"] = "sparse"
            tensors[f"{k}::idx"] = nz.to(torch.int64).contiguous()
            tensors[f"{k}::xor"] = x[nz].contiguous()
        entries[k] = e
    fp = os.path.join(out_dir, "delta_xor_u16.safetensors")
    save_file(tensors if tensors else {"__empty__": torch.zeros(1, dtype=torch.int16)}, fp,
              metadata={"format": "platonicswap-f4-xor-u16-v1"})
    man = {"format": "platonicswap-f4-xor-u16-v1", "op": "bits(stock) = bits(edited) XOR delta (int16 view of bf16)",
           "tensors": entries, "aliases": alias, "non16_changed": non16_changed, "file": os.path.basename(fp),
           "file_sha256": H.sha256_file(fp), "file_bytes": os.path.getsize(fp), "n_changed": len(entries),
           "nnz_total": int(sum(e["nnz"] for e in entries.values()))}
    with open(os.path.join(out_dir, "delta_xor_manifest.json"), "w") as f:
        json.dump(man, f, indent=2, sort_keys=True)
    del edited
    if H.sha256_file(fp) != man["file_sha256"]:
        raise H.SealViolation("delta_xor_u16.safetensors SHA-256 mismatch vs manifest")
    dt = load_file(fp)
    rolled = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=dtype, local_files_only=True).to(dev).eval()
    sd_r, _ = H._canonical_names(rolled)

    def _apply() -> None:
        for k, e in entries.items():
            t = sd_r[k]
            if not t.is_contiguous():
                raise RuntimeError(f"{k} is not contiguous; cannot XOR in place")
            flat = t.view(torch.int16).view(-1)
            xv = dt[f"{k}::xor"].to(flat.device)
            if e["mode"] == "dense":
                flat.copy_(torch.bitwise_xor(flat, xv))
            else:
                idx = dt[f"{k}::idx"].to(flat.device)
                flat[idx] = torch.bitwise_xor(flat[idx], xv)

    _apply()
    rb_bits = H.max_bit_diff(rolled, mR)
    rb_logits = H._max_logit_diff(rolled, mR, ids, am)
    rb_sha_ok = all(H.tensor_sha256(sd_r[k]) == e["stock_sha256"] for k, e in entries.items())
    rb_state_sha = H.state_dict_sha256(rolled) == H.state_dict_sha256(mR)
    _apply()           # XOR is an involution: the same delta restores the edited tensors bit-exactly
    re_ok = all(H.tensor_sha256(sd_r[k]) == e["edited_sha256"] for k, e in entries.items())
    del rolled
    ok = bool(not non16_changed and rb_bits["max_bit_diff"] == 0 and rb_logits == 0.0 and rb_sha_ok and rb_state_sha and re_ok)
    return {"ok": ok, "n_changed_tensors": len(entries), "nnz_total": man["nnz_total"], "file_bytes": man["file_bytes"],
            "file_sha256": man["file_sha256"], "rollback_max_bit_diff": rb_bits["max_bit_diff"],
            "rollback_max_logit_diff": rb_logits, "rollback_tensor_sha_ok": rb_sha_ok,
            "rollback_state_dict_sha256_matches_stock": rb_state_sha, "reapply_sha_ok": re_ok,
            "non16_changed": non16_changed, "dir": out_dir}


def verify_stock_shape_deployment(mod, mR, tok, ck_dir: str, allow_keys: Sequence[str], out_root: str) -> Dict[str, Any]:
    """12-gate standalone verifier (offline stock reload, 0 hooks, 0.0 reload logits, uint16 mod-2^16 delta rollback +
    re-apply) + exact edited-tensor allowlist + stock-shape config + independent uint16 XOR rollback."""
    _safe_rmtree(ck_dir, out_root)
    rep = H.verify_standalone_checkpoint(mod, mR, tok, ck_dir, expected_n_tensors=len(mR.state_dict()), overwrite=True)
    with open(os.path.join(ck_dir, "rollback", "delta_manifest.json")) as f:
        man = json.load(f)
    changed = sorted(k for k, e in man["tensors"].items() if e["nnz"] > 0)
    allow = set(allow_keys)
    outside = [k for k in changed if k not in allow]
    sd_m, sd_s = mod.state_dict(), mR.state_dict()
    non_allow_identical = all(torch.equal(sd_m[k].detach().cpu(), sd_s[k].detach().cpu()) for k in sd_s if k not in allow)
    with open(os.path.join(ck_dir, "config.json")) as f:
        rcfg = json.load(f)
    fields = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
              "num_hidden_layers", "vocab_size", "tie_word_embeddings")
    shape = {k: [rcfg.get(k), getattr(mR.config, k, None)] for k in fields}
    n_mod = int(sum(p.numel() for p in mod.parameters()))
    n_stock = int(sum(p.numel() for p in mR.parameters()))
    stock_shape = bool(all(a == b for a, b in shape.values()) and n_mod == n_stock)
    ids, am = H._probe_ids(tok, H.DEFAULT_PROBES, mR.config.vocab_size, next(mR.parameters()).device)
    xor = xor_delta_roundtrip(ck_dir, mR, os.path.join(ck_dir, "rollback_xor"), ids, am)
    C = rep["checks"]
    nnz = {k: int(man["tensors"][k]["nnz"]) for k in changed}
    return {
        "ckpt_dir": ck_dir, "reload_class": C["reload_class"], "n_hooks_in_memory": C["in_memory_hooks"]["total"],
        "n_hooks_reloaded": C["reload_hooks"]["total"], "reload_max_logit_diff": C["reload_vs_inmemory_max_abs_logit_diff"],
        "u16_rollback_max_bit_diff": C["rollback_vs_stock_bits"]["max_bit_diff"],
        "u16_rollback_max_logit_diff": C["rollback_vs_stock_max_abs_logit_diff"],
        "u16_rollback_state_dict_sha_matches_stock": C["rollback_state_dict_sha256_matches_stock"],
        "u16_reapply_max_bit_diff": C["reapply_vs_edited_bits"]["max_bit_diff"],
        "standalone_gates": rep["gates"], "standalone_all_pass": bool(rep["all_pass"]), "u16_delta": rep["delta"],
        "changed_tensors": changed, "n_changed_tensors": len(changed), "nnz_by_tensor": nnz,
        "outside_allowlist": outside, "allowlist_size": len(allow), "allowlisted_unchanged": sorted(allow - set(changed)),
        "non_allowlisted_bit_identical": bool(non_allow_identical), "stock_shape": stock_shape, "config_fields": shape,
        "params": n_mod, "params_stock": n_stock, "xor": xor,
        "all_pass": bool(rep["all_pass"] and not outside and non_allow_identical and stock_shape and xor["ok"]),
    }


@torch.no_grad()
def verify_lane_deployment(mod, mR, tok, ck_dir: str, out_root: str) -> Dict[str, Any]:
    """Expanded organ: native slices bit-identical, 0 hooks, offline stock-class reload with 0 bits / 0.0 logits, and slice
    rollback to the stock shape with 0 bits / 0.0 logits vs stock."""
    dev, dtype = next(mR.parameters()).device, next(mod.parameters()).dtype
    sd0, sd1 = mR.state_dict(), mod.state_dict()
    base_exact = all(torch.equal(sd1[k][tuple(slice(0, s) for s in v0.shape)].detach().cpu(), v0.detach().cpu())
                     for k, v0 in sd0.items())
    _safe_rmtree(ck_dir, out_root)
    mod.save_pretrained(ck_dir, safe_serialization=True)
    if tok is not None:
        tok.save_pretrained(ck_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=dtype, local_files_only=True).to(dev).eval()
    ids, am = H._probe_ids(tok, H.DEFAULT_PROBES, mR.config.vocab_size, dev)
    reload_bits = H.max_bit_diff(reloaded, mod)["max_bit_diff"]
    reload_logits = H._max_logit_diff(reloaded, mod, ids, am)
    sliced = Qwen3ForCausalLM(copy.deepcopy(mR.config)).eval()
    for p in sliced.parameters():
        p.data = p.data.to(next(mR.parameters()).dtype)
    sdr, sds = reloaded.state_dict(), sliced.state_dict()
    for k, v in sds.items():
        v.copy_(sdr[k][tuple(slice(0, s) for s in v.shape)].cpu())
    sliced = sliced.to(dev).eval()
    rb_bits = H.max_bit_diff(sliced, mR)["max_bit_diff"]
    rb_logits = H._max_logit_diff(sliced, mR, ids, am)
    hooks = int(H.count_hooks(mod)["total"] + H.count_hooks(reloaded)["total"])
    cls_ok = type(reloaded).__name__ == "Qwen3ForCausalLM"
    del reloaded, sliced
    return {"ckpt_dir": ck_dir, "reload_class_ok": cls_ok, "native_slices_bit_identical": bool(base_exact),
            "n_hooks": hooks, "reload_max_bit_diff": reload_bits, "reload_max_logit_diff": reload_logits,
            "slice_rollback_max_bit_diff": rb_bits, "slice_rollback_max_logit_diff": rb_logits,
            "all_pass": bool(cls_ok and base_exact and hooks == 0 and reload_bits == 0 and reload_logits == 0.0
                             and rb_bits == 0 and rb_logits == 0.0)}


# ================================================================================================ footprint / latency
def footprint(model, ck_dir: str) -> Dict[str, Any]:
    files = sorted(f for f in os.listdir(ck_dir) if f.endswith(".safetensors"))
    cfg = model.config
    return {"ckpt_dir": ck_dir, "safetensors_files": files,
            "safetensors_bytes": int(sum(os.path.getsize(os.path.join(ck_dir, f)) for f in files)),
            "params": int(sum(p.numel() for p in model.parameters())),
            "param_bytes": int(sum(p.numel() * p.element_size() for p in model.parameters())),
            "shape": {"num_attention_heads": cfg.num_attention_heads, "num_key_value_heads": cfg.num_key_value_heads,
                      "intermediate_size": cfg.intermediate_size, "hidden_size": cfg.hidden_size,
                      "num_hidden_layers": cfg.num_hidden_layers}}


@torch.no_grad()
def measure_latency(model, batches: Sequence[GN.Batch], warmup: int = 2, iters: int = 10) -> Dict[str, Any]:
    """Wall-clock ms per full forward (use_cache=False, device-synchronised) on fixed, matched batches."""
    dev = next(model.parameters()).device
    times: List[float] = []
    ntok = int(sum(int(am.sum().item()) for _, am in batches))
    with torch.inference_mode():
        for it in range(int(warmup) + int(iters)):
            for ids, am in batches:
                ids_d, am_d = ids.to(dev), am.to(dev)
                _sync(dev)
                t0 = time.perf_counter()
                model(ids_d, attention_mask=am_d, use_cache=False)
                _sync(dev)
                if it >= int(warmup):
                    times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, float) if times else np.asarray([float("nan")])
    return {"ms_per_forward_median": float(np.median(arr)), "ms_per_forward_mean": float(arr.mean()),
            "ms_per_forward_p90": float(np.quantile(arr, 0.9)), "n_forwards": len(times),
            "batch_shapes": [list(ids.shape) for ids, _ in batches], "valid_tokens_per_pass": ntok,
            "tokens_per_s": float(ntok * int(iters) / max(arr.sum() / 1000.0, 1e-12))}


# ================================================================================================ KL matching / stats / GO
def kl_match_minimax(measure: Callable[[float], Dict[str, float]], ref: Dict[str, float], tol: float = 0.10,
                     alpha_max: float = 4.0, iters: int = 12, ratio_tol: float = 0.005) -> Dict[str, Any]:
    """alpha minimising max_d |KL_d(alpha)/ref_d - 1|. For per-domain KLs non-decreasing in alpha (logged, not enforced)
    that is where the MEAN ratio crosses 1, found by bracketing + bisection. matched iff every domain is within tol."""
    doms = [d for d in ref if float(ref[d]) > 1e-12]
    if not doms:
        return {"alpha": 1.0, "matched": False, "reason": "reference KL is zero in every domain", "tol": tol,
                "reference": dict(ref), "trace": []}
    trace: List[Dict[str, Any]] = []

    def ev(al: float) -> float:
        k = measure(float(al))
        r = {d: float(k[d]) / float(ref[d]) for d in doms}
        mr = float(np.mean(list(r.values())))
        trace.append({"alpha": float(al), "kl": {d: float(v) for d, v in k.items()}, "ratio": r, "mean_ratio": mr,
                      "max_dev": max(abs(v - 1.0) for v in r.values())})
        return mr

    m1 = ev(1.0)
    reason = "alpha1"
    if abs(m1 - 1.0) > ratio_tol:
        bracketed = True
        if m1 > 1.0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi, mh = 1.0, 1.0, m1
            while mh < 1.0 and hi < alpha_max:
                lo, hi = hi, min(2.0 * hi, float(alpha_max))
                mh = ev(hi)
            bracketed = mh >= 1.0
        if bracketed:
            reason = "bisect"
            if abs(trace[-1]["mean_ratio"] - 1.0) > ratio_tol:
                for _ in range(int(iters)):
                    mid = 0.5 * (lo + hi)
                    mm = ev(mid)
                    if abs(mm - 1.0) <= ratio_tol:
                        break
                    if mm < 1.0:
                        lo = mid
                    else:
                        hi = mid
        else:
            reason = f"unreachable: mean KL ratio < 1 at alpha_max={alpha_max}"
    best = min(trace, key=lambda t: (t["max_dev"], abs(t["alpha"] - 1.0)))
    matched = bool(best["max_dev"] <= tol)
    if not matched:
        reason += f"; no evaluated alpha puts every domain within {tol:.0%} (accuracy-KL curves reported instead)"
    return {"alpha": best["alpha"], "kl": best["kl"], "ratio": best["ratio"], "max_dev": best["max_dev"],
            "matched": matched, "tol": tol, "domains": doms, "reference": {d: float(ref[d]) for d in ref},
            "reason": reason, "trace": trace}


def go_checks(both_arm: float, both_lane: float, both_stock: float, ci_lo_vs_lane: float, code_kl: float,
              prose_kl: float, rollback_ok: bool, retain_frac: float = GO_RETAIN_FRAC, ci_lo_min: float = GO_CI_LO_MIN,
              kl_cap: float = GO_KL_CAP) -> Dict[str, Any]:
    gain_lane = float(both_lane) - float(both_stock)
    gain = float(both_arm) - float(both_stock)
    frac = gain / gain_lane if gain_lane > 0 else None
    checks = {
        f"retains_ge_{int(round(100 * retain_frac))}pct_of_lane_Both_gain": bool(frac is not None and frac >= retain_frac),
        f"paired_ci95_lo_vs_lane_gt_{int(round(100 * ci_lo_min))}pp": bool(ci_lo_vs_lane > ci_lo_min),
        f"code_kl_le_{kl_cap}": bool(code_kl <= kl_cap),
        f"prose_kl_le_{kl_cap}": bool(prose_kl <= kl_cap),
        "exact_uint16_rollback": bool(rollback_ok),
    }
    return {"gain_lane_pp": 100.0 * gain_lane, "gain_arm_pp": 100.0 * gain, "retained_fraction": frac,
            "lane_gain_positive": gain_lane > 0, "checks": checks, "GO": bool(all(checks.values()))}


# ================================================================================================ context
class Ctx:
    def __init__(self, args, dev: torch.device, tok, mR, mD, splits):
        self.args, self.dev, self.tok, self.mR, self.mD, self.splits = args, dev, tok, mR, mD, splits
        self.dtype = next(mR.parameters()).dtype
        self.cfg0 = mR.config
        self.f0 = int(mR.config.intermediate_size)
        self.out_dir = args.out_dir
        self.out_json = os.path.join(args.out_dir, "phaseF4_results.json")
        self.delta_dir = os.path.join(args.out_dir, "deltas")
        self.pred_dir = os.path.join(args.out_dir, "preds")
        self.rec: Dict[str, Any] = {}
        self.preds: Dict[str, Dict[str, np.ndarray]] = {}
        self.t_all = time.time()
        self.rho_grid = [float(r) for r in args.rho_grid]
        self.alpha_grid = [float(x) for x in args.alpha_grid]
        self.refine_blocks = tuple(args.refine_blocks)
        self.recipe: Dict[str, Any] = {}
        self.m_lane = None
        self.lane_att_cache = self.lane_out_probs = self.lane_val_probs = None
        self.donor_att_cache = self.donor_out_probs = None
        self.km_ref: Optional[Dict[str, float]] = None
        self.cf_model = None
        self.cf_allow: List[str] = []
        self.cf_realized: Dict[str, torch.Tensor] = {}
        self.rho_star: Optional[float] = None
        self.lane_metric: Optional[Dict[int, torch.Tensor]] = None
        self.stock_metric: Optional[Dict[int, torch.Tensor]] = None

    def log(self, msg: str) -> None:
        print(msg, flush=True)

    def save(self) -> None:
        self.rec["total_sec"] = round(time.time() - self.t_all, 1)
        tmp = self.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_jsonable(self.rec), f, indent=2)
        os.replace(tmp, self.out_json)

    @torch.no_grad()
    def match_kl(self, mod) -> Dict[str, float]:
        """Forward KL(stock || mod) per domain on the fit-disjoint MATCH split (stock evaluated on the fly)."""
        dev = next(mod.parameters()).device
        res: Dict[str, float] = {}
        for g, batches in self.match_b.items():
            num, den = 0.0, 0
            for ids, am in batches:
                ids_d, am_d = ids.to(dev), am.to(dev)
                lp = F.log_softmax(mod(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
                lr = F.log_softmax(self.mR(ids.to(self.dev), attention_mask=am.to(self.dev),
                                           use_cache=False).logits[:, :-1, :].float(), dim=-1).to(dev)
                vm = am_d[:, :-1].bool() & am_d[:, 1:].bool()
                kl = (lr.exp() * (lr - lp)).sum(dim=-1)[vm]
                num += float(kl.sum().item())
                den += int(kl.numel())
                del lp, lr
            res[g] = num / max(den, 1)
        return res

    def match_kl_at(self, fold_fn: Callable[[float], Any], alpha: float) -> Dict[str, float]:
        m = fold_fn(alpha).to(self.dev).eval()
        k = self.match_kl(m)
        del m
        _free()
        return k


def build_data(ctx: Ctx) -> None:
    a, tok, mR, splits = ctx.args, ctx.tok, ctx.mR, ctx.splits

    def _texts(key: str, n: int) -> List[str]:
        return [x["text"] for x in splits[key][:n]]

    ctx.code_fit_b = enc_batches(tok, _texts("code_fit", a.n_ret_fit), a.train_bs, "right", a.max_len)
    ctx.prose_fit_b = enc_batches(tok, _texts("prose_fit", a.n_ret_fit), a.train_bs, "right", a.max_len)
    ctx.code_cf_b = enc_batches(tok, _texts("code_fit", a.n_cf_generic), a.eval_bs, "right", a.max_len)
    ctx.prose_cf_b = enc_batches(tok, _texts("prose_fit", a.n_cf_generic), a.eval_bs, "right", a.max_len)
    ctx.match_b = {"code": enc_batches(tok, _texts("code_match", a.n_match), a.train_bs, "right", a.max_len),
                   "prose": enc_batches(tok, _texts("prose_match", a.n_match), a.train_bs, "right", a.max_len)}
    p_cal, _, _, _, _ = H.make_hop2_sealed(a.n_cal, 10, 2, CAL_SEED)
    p_g, _, _, _, _ = H.make_hop2_sealed(a.n_guard, 10, 2, GUARD_SEED, one_hop=True)
    ctx.fit_prompts = list(p_cal) + list(p_g)
    ctx.cal_b = enc_batches(tok, p_cal, a.train_bs, "left")
    ctx.hg_b = enc_batches(tok, p_g, a.train_bs, "left")
    ctx.out_batches = ctx.cal_b + ctx.hg_b
    ctx.eval_suite = make_disc_hop(a.n_eval, EVAL_SEEDS, "F4T")
    ctx.val_suite = make_disc_hop(a.n_val, VAL_SEEDS, "F4V")
    ov = prompt_overlap(ctx.eval_suite, ctx.val_suite, ctx.fit_prompts)
    assert ov["eval_vs_fit"] == 0 and ov["eval_vs_val"] == 0 and ov["val_vs_fit"] == 0, f"prompt overlap {ov}"
    ctx.val_b = enc_batches(tok, suite_prompts(ctx.val_suite), a.eval_bs, "left")
    ctx.lat_b = enc_batches(tok, [it["prompt"] for it in ctx.eval_suite["HOP2_10KV_SEALED"]], a.eval_bs, "left")[:max(1, a.lat_batches)]
    # forward_kl retention needs only the stock log-probs; same two calls (=> same weights) as phaseE_stacking.
    ret_cp = RO.prepare_retention_group_batches(mR, ctx.code_fit_b + ctx.prose_fit_b,
                                                group_names=["code"] * len(ctx.code_fit_b) + ["prose"] * len(ctx.prose_fit_b),
                                                mD=None, need_donor=False, need_raw_logits=False)
    ret_hg = RO.prepare_retention_group_batches(mR, ctx.hg_b, group_names=["1hop_guard"] * len(ctx.hg_b),
                                                mD=None, need_donor=False, need_raw_logits=False)
    ctx.ret_batches = ret_cp + ret_hg
    ctx.recipe = {"name": "PE-HOP2-MLP-GNv2", "add_kv": int(a.add_kv), "add_mlp": int(a.add_mlp),
                  "init_layers": list(INIT_LAYERS), "lane_layers": list(LANE_LAYERS), "gn_steps": int(a.gn_steps),
                  "schedule": "alternating", "gamma_ridge": LANE_RIDGE, "tau_init": TAU_INIT, "lam_ret": LAM_RET,
                  "objective": "BRIDGE7 attention KL to Qwen3-1.7B", "retention": "forward_kl vs stock",
                  "cal_seed": CAL_SEED, "guard_seed": GUARD_SEED, "n_cal": len(p_cal), "n_guard": len(p_g),
                  "max_cg_iters": int(a.max_cg_iters), "n_diag_probes": int(a.n_diag_probes)}
    ctx.rec["data"] = {
        "n_code_fit": len(_texts("code_fit", a.n_ret_fit)), "n_prose_fit": len(_texts("prose_fit", a.n_ret_fit)),
        "n_code_cf": len(_texts("code_fit", a.n_cf_generic)), "n_prose_cf": len(_texts("prose_fit", a.n_cf_generic)),
        "n_code_match": len(_texts("code_match", a.n_match)), "n_prose_match": len(_texts("prose_match", a.n_match)),
        "n_code_test": len(_texts("code_test", a.n_ret_test)), "n_prose_test": len(_texts("prose_test", a.n_ret_test)),
        "n_cal": len(p_cal), "n_guard": len(p_g), "cal_seed": CAL_SEED, "guard_seed": GUARD_SEED,
        "eval_seeds": list(EVAL_SEEDS), "val_seeds": list(VAL_SEEDS), "n_eval": a.n_eval, "n_val": a.n_val,
        "prompt_overlap": ov, "ret_groups": [gb.group_name for gb in ctx.ret_batches],
        "ret_weights": [gb.weight for gb in ctx.ret_batches],
        "extra_prose_jsonl": a.extra_prose_jsonl or None,
    }


# ================================================================================================ scoring
def retention_summary(r: Dict[str, Any], dom: str, n_boot: int) -> Dict[str, Any]:
    boot = H.retention_bootstrap(r, n_boot=n_boot)
    ntok = float(np.sum(r["doc_ntok"]))
    return {f"{dom}_kl": r["kl_mean"], f"{dom}_kl_p95": r["kl_p95"], f"{dom}_kl_p99": r["kl_p99"],
            f"{dom}_ppl_ratio": r["ppl_ratio"],
            f"{dom}_ppl": math.exp(float(np.sum(r["doc_nll_mod"])) / max(ntok, 1.0)),
            f"{dom}_ppl_stock": math.exp(float(np.sum(r["doc_nll_ref"])) / max(ntok, 1.0)),
            f"{dom}_kl_ci95": list(boot["kl_mean_ci"]), f"{dom}_ppl_ratio_ci95": list(boot["ppl_ratio_ci"]),
            f"{dom}_n_clusters": boot["n_clusters"], f"{dom}_cluster_mode": boot["cluster_mode"],
            f"{dom}_n_tokens": r["n_tokens"]}


def score_row(ctx: Ctx, row: str, mod, extra: Optional[Dict[str, Any]] = None, retention: bool = True) -> Dict[str, Any]:
    a = ctx.args
    t0 = time.time()
    mod = mod.to(ctx.dev).eval()
    P = H.evaluate_arm(mod, ctx.tok, ctx.eval_suite, ref_mod=None, bs=a.eval_bs, splits=HOP_SPLITS)
    met = {METRIC_OF[k]: float(np.mean(P[k]["correct"])) for k in METRIC_OF}
    preds = {METRIC_OF[k]: np.asarray(P[k]["correct"], bool) for k in METRIC_OF}
    margins = {METRIC_OF[k]: np.round(np.asarray(P[k]["margin"], float), 4).tolist()
               for k in ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED")}
    ctx.preds[row] = preds
    out: Dict[str, Any] = {"eval": met, "n_items": {m: int(v.size) for m, v in preds.items()}}
    if retention:
        bs = max(1, a.eval_bs // 2)
        rc = H.eval_retention_pair(mod, ctx.mR, ctx.tok, ctx.splits["code_test"][:a.n_ret_test], bs=bs, max_length=a.max_len)
        rp = H.eval_retention_pair(mod, ctx.mR, ctx.tok, ctx.splits["prose_test"][:a.n_ret_test], bs=bs, max_length=a.max_len)
        out.update(retention_summary(rc, "code", a.n_boot))
        out.update(retention_summary(rp, "prose", a.n_boot))
        out["match_kl"] = ctx.match_kl(mod)
        hop1 = None
        if row != "STOCK" and "STOCK" in ctx.preds:
            hop1 = H.noninferiority(preds["1Hop"], ctx.preds["STOCK"]["1Hop"], margin=0.05, n_boot=a.n_boot, seed=0)
            out["hop1_vs_stock_one_sided"] = hop1
        out["promotion_limits_ok"] = {
            "kl_mean_le_0.02_each": bool(out["code_kl"] <= 0.02 and out["prose_kl"] <= 0.02),
            "kl_p99_le_0.15_each": bool(out["code_kl_p99"] <= 0.15 and out["prose_kl_p99"] <= 0.15),
            "ppl_ratio_le_1.05_each": bool(out["code_ppl_ratio"] <= 1.05 and out["prose_ppl_ratio"] <= 1.05),
            "hop1_lower_bound_gt_-5pp": None if hop1 is None else bool(hop1["noninferior"]),
        }
    out["eval_sec"] = round(time.time() - t0, 1)
    if extra:
        out.update(extra)
    with open(os.path.join(ctx.pred_dir, f"{row}.json"), "w") as f:
        json.dump(_jsonable({"row": row, "eval_seeds": list(EVAL_SEEDS), "correct": preds, "margin": margins}), f)
    ctx.rec["rows"][row] = out
    ctx.save()
    kl_s = (f" | CodeKL={out['code_kl']:.4f} ProseKL={out['prose_kl']:.4f} CodePPL={out['code_ppl_ratio']:.4f}x "
            f"ProsePPL={out['prose_ppl_ratio']:.4f}x") if retention else ""
    ctx.log(f"  [{row:30s}] Both={met['Both']:.3f} 10KV={met['10KV']:.3f} Flip={met['Flip']:.3f} "
            f"9KV5s={met['9KV_5s']:.3f} 1Hop={met['1Hop']:.3f}{kl_s} ({out['eval_sec']}s)")
    return out


def compare_rows(ctx: Ctx, a_row: str, b_row: str, endpoints: Sequence[str] = ENDPOINTS) -> Dict[str, Any]:
    A, B = ctx.preds[a_row], ctx.preds[b_row]
    out: Dict[str, Any] = {}
    for m in endpoints:
        a, b = np.asarray(A[m], bool), np.asarray(B[m], bool)
        d = H.paired_bootstrap_diff(a, b, n_boot=ctx.args.n_boot, seed=0)
        out[m] = {**d, "mean_a": float(a.mean()), "mean_b": float(b.mean()), "mcnemar": H.mcnemar_exact(a, b),
                  "n": int(a.size)}
    return out


def alpha_curve(ctx: Ctx, fold_fn: Callable[[float], Any], grid: Sequence[float], row_raw: str) -> List[Dict[str, Any]]:
    """Accuracy-KL dose curve: match-split KL per domain + 10KV/Flip/Both on the eval suite (alpha 0 / 1 from the rows)."""
    pts: List[Dict[str, Any]] = []
    for al, row in ((0.0, "STOCK"), (1.0, row_raw)):
        r = ctx.rec["rows"].get(row)
        if r is not None:
            pts.append({"alpha": al, "match_kl": r.get("match_kl"), "10KV": r["eval"]["10KV"], "Flip": r["eval"]["Flip"],
                        "Both": r["eval"]["Both"], "source": f"row {row}"})
    for al in grid:
        if float(al) in (0.0, 1.0):
            continue
        m = fold_fn(float(al)).to(ctx.dev).eval()
        mk = ctx.match_kl(m)
        r10 = H.eval_hop2_items(m, ctx.tok, ctx.eval_suite["HOP2_10KV_SEALED"], bs=ctx.args.eval_bs)
        rfl = H.eval_hop2_items(m, ctx.tok, ctx.eval_suite["HOP2_EDGE_FLIP_SEALED"], bs=ctx.args.eval_bs)
        pts.append({"alpha": float(al), "match_kl": mk, "10KV": float(np.mean(r10["correct"])),
                    "Flip": float(np.mean(rfl["correct"])), "Both": float(np.mean(r10["correct"] & rfl["correct"]))})
        del m
        _free()
    pts.sort(key=lambda p: p["alpha"])
    return pts


def go_for(ctx: Ctx, tag: str) -> Optional[Dict[str, Any]]:
    rows = ctx.rec["rows"]
    if tag not in rows or TEACHER_TAG not in rows or "STOCK" not in rows or tag not in ctx.preds:
        return None
    cmp = compare_rows(ctx, tag, TEACHER_TAG, ("Both",))["Both"]
    ver = ctx.rec["arms"].get(tag, {}).get("verify", {})
    g = go_checks(rows[tag]["eval"]["Both"], rows[TEACHER_TAG]["eval"]["Both"], rows["STOCK"]["eval"]["Both"],
                  cmp["ci_lo"], rows[tag]["code_kl"], rows[tag]["prose_kl"], bool(ver.get("all_pass", False)))
    g.update({"Both": rows[tag]["eval"]["Both"], "Both_lane": rows[TEACHER_TAG]["eval"]["Both"],
              "Both_stock": rows["STOCK"]["eval"]["Both"], "paired_vs_lane": cmp,
              "code_kl": rows[tag]["code_kl"], "prose_kl": rows[tag]["prose_kl"]})
    return g


def verdict(ctx: Ctx) -> Dict[str, Any]:
    gos = {t: g for t, g in (ctx.rec.get("go") or {}).items() if g}
    rows = ctx.rec["rows"]
    fold_tags = [t for t in gos if t != DIRECT_TAG]
    passing = [t for t in fold_tags if gos[t]["GO"]]
    direct_go = bool(gos.get(DIRECT_TAG, {}).get("GO", False))
    pool = passing or fold_tags
    best = max(pool, key=lambda t: rows[t]["eval"]["Both"]) if pool else None
    v: Dict[str, Any] = {"fold_arms_passing_GO": passing, "direct_passes_GO": direct_go, "best_fold_arm": best}
    if passing:
        if direct_go and DIRECT_TAG in ctx.preds:
            c = compare_rows(ctx, best, DIRECT_TAG, ("Both",))["Both"]
            v["best_fold_vs_direct_Both"] = c
            v["recommendation"] = ("GO: fold route; DIRECT also passes and the fold is not significantly better "
                                   "(paired CI lower bound <= 0), so the cheaper direct route is preferred"
                                   if c["ci_lo"] <= 0 else
                                   "GO: fold the lane into stock shape; it beats DIRECT (paired CI lower bound > 0)")
        else:
            v["recommendation"] = "GO: fold the lane into stock shape (width tax eliminated); DIRECT does not pass the bar"
    elif direct_go:
        v["recommendation"] = "Fold NO-GO, but DIRECT passes the same bar: use the direct route"
    elif gos:
        v["recommendation"] = ("NO-GO: keep the expanded lane and report the storage-accuracy trade-off; "
                               "the width tax stays; defer multi-skill compression")
    else:
        v["recommendation"] = "pending (no scored native arm yet)"
    fp = ctx.rec.get("footprint", {})
    v["storage_accuracy"] = [{"row": t, "Both": rows[t]["eval"]["Both"],
                              "safetensors_bytes": fp.get(t, {}).get("safetensors_bytes"),
                              "params": fp.get(t, {}).get("params"),
                              "ms_per_forward_median": fp.get(t, {}).get("ms_per_forward_median")}
                             for t in ["STOCK", TEACHER_TAG] + list(ctx.rec.get("arms", {})) if t in rows]
    return v


def update_comparisons_and_go(ctx: Ctx) -> None:
    rows = ctx.rec["rows"]
    comps: Dict[str, Any] = {}
    arms = ctx.rec.get("arms", {})
    native = [t for t in arms if t in rows and t in ctx.preds]
    direct_km = arms.get(DIRECT_TAG, {}).get("row_km")
    for t in native:
        km = arms[t].get("row_km")
        if TEACHER_TAG in ctx.preds:
            comps[f"{t} vs LANE (raw)"] = compare_rows(ctx, t, TEACHER_TAG)
            if km and km in ctx.preds:
                comps[f"{t} vs LANE (KL-matched)"] = compare_rows(ctx, km, TEACHER_TAG)
        if t != DIRECT_TAG and DIRECT_TAG in ctx.preds:
            comps[f"{t} vs DIRECT (raw)"] = compare_rows(ctx, t, DIRECT_TAG)
            if km and direct_km and km in ctx.preds and direct_km in ctx.preds:
                comps[f"{t} vs DIRECT (KL-matched)"] = compare_rows(ctx, km, direct_km)
    ctx.rec["comparisons"] = comps
    ctx.rec["go"] = {t: go_for(ctx, t) for t in native}
    ctx.rec["verdict"] = verdict(ctx)
    ctx.save()


# ================================================================================================ arms
def record_footprint(ctx: Ctx, row: str, model, ck_dir: str) -> Dict[str, Any]:
    fp = footprint(model, ck_dir)
    lat_s = measure_latency(ctx.mR, ctx.lat_b, warmup=ctx.args.lat_warmup, iters=ctx.args.lat_iters)
    lat_m = lat_s if model is ctx.mR else measure_latency(model, ctx.lat_b, warmup=ctx.args.lat_warmup, iters=ctx.args.lat_iters)
    st = ctx.rec["footprint"].get("STOCK", {})
    fp.update({"latency": lat_m, "latency_stock_same_block": lat_s,
               "ms_per_forward_median": lat_m["ms_per_forward_median"],
               "latency_ratio_vs_stock": lat_m["ms_per_forward_median"] / max(lat_s["ms_per_forward_median"], 1e-12)})
    if st:
        fp["extra_params_vs_stock"] = fp["params"] - st["params"]
        fp["extra_bytes_vs_stock"] = fp["safetensors_bytes"] - st["safetensors_bytes"]
    ctx.rec["footprint"][row] = fp
    ctx.save()
    return fp


def setup_teacher(ctx: Ctx) -> None:
    a = ctx.args
    ctx.log(f"\n--- {TEACHER_TAG}: expanded quiet-lane organ (teacher) ---")
    t0 = time.time()
    info: Dict[str, Any] = {"recipe": ctx.recipe}
    if a.teacher_lane_dir:
        m_lane = AutoModelForCausalLM.from_pretrained(a.teacher_lane_dir, dtype=ctx.dtype, local_files_only=True).to(ctx.dev).eval()
        info.update(source="teacher_lane_dir", path=os.path.abspath(a.teacher_lane_dir))
    elif a.teacher_deltas_pt:
        pl = load_teacher_payload(a.teacher_deltas_pt)
        deltas = pl.get("fp32_deltas") or pl.get("deltas")
        if not deltas:
            raise ValueError(f"{a.teacher_deltas_pt}: no fp32_deltas in payload")
        recipe = dict(ctx.recipe)
        recipe.update(pl.get("recipe") or {})
        if pl.get("m_init_slices"):
            m_init = rebuild_from_slices(ctx.mR, recipe["add_kv"], recipe["add_mlp"], pl["m_init_slices"])
            src = "m_init_slices (bit-exact)"
        else:
            m_init = build_m_init(ctx.mR, ctx.code_fit_b, ctx.prose_fit_b, recipe["add_kv"], recipe["add_mlp"],
                                  recipe.get("init_layers", INIT_LAYERS))
            src = "rebuilt masked-SVD init (NOT guaranteed bit-identical to the original m_init)"
        m_lane = fold_lane_deltas(m_init, deltas, 1.0).to(ctx.dev).eval()
        del m_init
        info.update(source="teacher_deltas_pt", path=os.path.abspath(a.teacher_deltas_pt), m_init_source=src,
                    payload_recipe=pl.get("recipe"), n_delta_params=int(sum(v.numel() for v in deltas.values())))
    else:
        ctx.log(f"    compiling PE-HOP2-MLP-GNv2 (+{a.add_kv}KV/+{a.add_mlp}MLP, GN{a.gn_steps}, seeds {CAL_SEED}/{GUARD_SEED})")
        _reset_peak(ctx.dev)
        _sync(ctx.dev)
        tc = time.time()
        res, m_init = compile_teacher_lane(ctx.mR, ctx.mD, ctx.cal_b, ctx.ret_batches, ctx.code_fit_b, ctx.prose_fit_b,
                                           lane_layers=LANE_LAYERS, init_layers=INIT_LAYERS, add_kv=a.add_kv,
                                           add_mlp=a.add_mlp, gn_steps=a.gn_steps, target_groups=BRIDGE7,
                                           max_cg_iters=a.max_cg_iters, n_diag_probes=a.n_diag_probes, log=ctx.log)
        _sync(ctx.dev)
        compile_sec = time.time() - tc
        # Persist IMMEDIATELY (Phase E lost its checkpoints with the Colab session).
        info["persisted"] = save_teacher_payload(os.path.join(a.out_dir, "teacher_lane_fp32_deltas.pt"), res, m_init,
                                                 ctx.mR, ctx.recipe)
        info.update(source="compiled", compile_sec=round(compile_sec, 1), total_matvecs=int(res.total_matvecs),
                    peak_mem=_peak_mem(ctx.dev), gn_config=res.config,
                    n_delta_params=int(sum(v.numel() for v in res.fp32_deltas.values())),
                    steps=[{"step": h["step"], "subset": h["subset"], "accepted": h["accepted"], "loss0": h["loss0"],
                            "task0": h["task0"], "ret0": h["ret0"],
                            "cg": [t.get("cg", {}).get("iters") for t in h["trials"]]} for h in res.history],
                    init_attention_loss=res.history[0]["task0"] if res.history else None)
        m_lane = res.model
        del res, m_init
        _free()
    for p in m_lane.parameters():
        p.requires_grad_(False)
    ctx.m_lane = m_lane
    insp = inspect_lane(m_lane, ctx.mR, LANE_LAYERS)
    info["inspect"] = insp
    if not insp["ok"]:
        raise RuntimeError(f"teacher lane failed inspection: {insp}")
    if insp["lane_is_empty"]:
        ctx.log("    WARNING: the teacher lane writes nothing (all appended down_proj columns are 0); F4 will fold a no-op")
    ck = os.path.join(a.out_dir, "ckpt_teacher_lane")
    if a.teacher_lane_dir and os.path.realpath(ck) == os.path.realpath(a.teacher_lane_dir):
        ck = os.path.join(a.out_dir, "ckpt_teacher_lane_reverify")
    info["verify"] = verify_lane_deployment(m_lane, ctx.mR, ctx.tok, ck, a.out_dir)
    ctx.log(f"    [teacher verify] {info['verify']}")
    ctx.rec["teacher"] = info
    ctx.save()
    record_footprint(ctx, TEACHER_TAG, m_lane, ck)
    score_row(ctx, TEACHER_TAG, m_lane)
    ctx.km_ref = dict(ctx.rec["rows"][TEACHER_TAG]["match_kl"])
    ctx.lane_att_cache, ctx.lane_out_probs = teacher_caches(m_lane, ctx.cal_b, ctx.out_batches)
    ctx.lane_val_probs = last_token_probs(m_lane, ctx.val_b)
    st, ln = ctx.rec["footprint"]["STOCK"], ctx.rec["footprint"][TEACHER_TAG]
    ctx.rec["width_tax"] = {
        "add_kv": insp["add_kv"], "add_mlp": insp["add_mlp"], "stock_params": st["params"], "lane_params": ln["params"],
        "lane_extra_params_measured": ln["params"] - st["params"],
        "lane_extra_params_formula": lane_extra_params(ctx.cfg0, insp["add_kv"], insp["add_mlp"]),
        "lane_extra_pct_of_stock": 100.0 * (ln["params"] - st["params"]) / max(st["params"], 1),
        "lane_active_params_formula": lane_active_params(len(LANE_LAYERS), insp["add_mlp"], ctx.cfg0.hidden_size),
        "stock_safetensors_bytes": st["safetensors_bytes"], "lane_safetensors_bytes": ln["safetensors_bytes"],
        "lane_extra_bytes": ln["safetensors_bytes"] - st["safetensors_bytes"],
        "lane_latency_ratio_vs_stock": ln["latency_ratio_vs_stock"],
    }
    ctx.rec["teacher"]["alpha_curve"] = alpha_curve(ctx, lambda al: scale_lane_writes(m_lane, ctx.f0, LANE_LAYERS, al),
                                                    ctx.alpha_grid, TEACHER_TAG)
    ctx.rec["teacher"]["setup_sec"] = round(time.time() - t0, 1)
    ctx.save()
    ctx.log(f"    [width tax] {ctx.rec['width_tax']}")


def finish_native_arm(ctx: Ctx, tag: str, model, allow_keys: Sequence[str], metric: Optional[Dict[int, torch.Tensor]],
                      train: Dict[str, Any], intended: Optional[Dict[str, torch.Tensor]] = None,
                      fold_info: Optional[Dict[Any, Dict[str, Any]]] = None) -> Dict[str, torch.Tensor]:
    """Verify -> footprint/latency -> score raw -> KL-match (+ matched row) -> alpha curve -> comparisons/GO; returns the
    realised FP32 native delta vs stock of the allowlisted tensors."""
    a = ctx.args
    arm: Dict[str, Any] = {"train": train, "allowlist": sorted(allow_keys)}
    ctx.rec["arms"][tag] = arm
    model = model.to(ctx.dev).eval()
    ck = os.path.join(a.out_dir, f"ckpt_{tag}")
    arm["verify"] = verify_stock_shape_deployment(model, ctx.mR, ctx.tok, ck, allow_keys, a.out_dir)
    v = arm["verify"]
    ctx.log(f"    [{tag} verify] all_pass={v['all_pass']} changed={v['n_changed_tensors']} outside_allowlist="
            f"{len(v['outside_allowlist'])} reload_logit_diff={v['reload_max_logit_diff']} u16 rollback bits/logits="
            f"{v['u16_rollback_max_bit_diff']}/{v['u16_rollback_max_logit_diff']} xor_ok={v['xor']['ok']}")
    ctx.save()
    record_footprint(ctx, tag, model, ck)
    R = realized_deltas(model, ctx.mR, sorted(allow_keys))
    arm["bf16_fold"] = bf16_survival(intended or {}, R, fold_info)
    ctx.save()
    score_row(ctx, tag, model, extra={"alpha": 1.0})
    arm["row_raw"] = tag

    def fold_fn(alpha: float):
        if alpha == 1.0:
            return copy.deepcopy(model)
        if alpha == 0.0:
            return copy.deepcopy(ctx.mR)
        return fold_native(ctx.mR, {n: float(alpha) * r for n, r in R.items()}, metric, a.fold_rounding)[0]

    if ctx.km_ref is not None:
        km = kl_match_minimax(lambda al: ctx.match_kl_at(fold_fn, al), ctx.km_ref, tol=a.km_tol,
                              alpha_max=a.km_alpha_max, iters=a.km_iters)
        arm["kl_match"] = km
        ctx.log(f"    [KL-match {tag} -> lane] alpha={km['alpha']:.4f} matched={km['matched']} "
                f"ratio={ {d: round(r, 3) for d, r in (km.get('ratio') or {}).items()} } ({km['reason']})")
        arm["row_km"] = None
        if km["matched"]:
            if km["alpha"] == 1.0:
                arm["row_km"] = tag
            else:
                mk = fold_fn(km["alpha"])
                score_row(ctx, f"{tag}@km", mk, extra={"alpha": km["alpha"], "kl_matched_to": TEACHER_TAG,
                                                       "deployable_checkpoint": False})
                del mk
                _free()
                arm["row_km"] = f"{tag}@km"
    arm["alpha_curve"] = alpha_curve(ctx, fold_fn, ctx.alpha_grid, tag)
    ctx.save()
    update_comparisons_and_go(ctx)
    g = ctx.rec["go"].get(tag)
    if g:
        ctx.log(f"    [GO {tag}] {g['GO']} | retained={g['retained_fraction']} ci_lo_vs_lane={g['paired_vs_lane']['ci_lo']:+.3f} "
                f"CodeKL={g['code_kl']:.4f} ProseKL={g['prose_kl']:.4f} checks={g['checks']}")
    del model
    _free()
    return R


def arm_closed_form(ctx: Ctx) -> None:
    a = ctx.args
    tag = CF_TAG
    ctx.log(f"\n--- {tag}: closed-form covariance-weighted ridge fold into stock L{LANE_LAYERS[0]}..L{LANE_LAYERS[-1]} "
            f"down_proj (rho grid {ctx.rho_grid}) ---")
    _reset_peak(ctx.dev)
    t0 = time.time()
    sources = {"task": ctx.cal_b + ctx.hg_b, "code": ctx.code_cf_b, "prose": ctx.prose_cf_b,
               "val_task": ctx.val_b, "val_code": ctx.match_b["code"], "val_prose": ctx.match_b["prose"]}
    stats = collect_fold_stats(ctx.m_lane, ctx.f0, LANE_LAYERS, sources, with_lane=True)
    n_tokens = {s: int(stats[s][LANE_LAYERS[0]]["n"]) for s in stats}
    t_stats = time.time() - t0
    sweep = closed_form_sweep(ctx.mR, stats, LANE_LAYERS, ctx.rho_grid, w_task=a.task_weight, sigma_mode=a.sigma_mode,
                              eps_rel=a.eps_rel, fold_mode=a.fold_rounding, dev=ctx.dev, log=ctx.log)
    del stats
    _free()
    t_solve = time.time() - t0 - t_stats
    table: List[Dict[str, Any]] = []
    for rho, slot in sweep.items():
        m = slot["model"]
        vk = last_token_kl(m, ctx.val_b, ctx.lane_val_probs)
        mk = ctx.match_kl(m)
        r10 = H.eval_hop2_items(m, ctx.tok, ctx.val_suite["HOP2_10KV_SEALED"], bs=a.eval_bs)
        rfl = H.eval_hop2_items(m, ctx.tok, ctx.val_suite["HOP2_EDGE_FLIP_SEALED"], bs=a.eval_bs)
        lay = slot["layers"]

        def _mean(key: str) -> Optional[float]:
            vals = [v.get(key) for v in lay.values() if v.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        row = {"rho": rho, "val_task_kl_to_lane": vk["kl"], "val_task_argmax_agree_lane": vk["agree"],
               "val_Both": float(np.mean(r10["correct"] & rfl["correct"])), "match_kl": mk,
               "feasible": bool(mk["code"] <= a.kl_cap and mk["prose"] <= a.kl_cap),
               "J": vk["kl"] + LAM_RET * 0.5 * (mk["code"] + mk["prose"]),
               "mean_fit_task_explained": _mean("fit_task_explained"), "mean_val_task_explained": _mean("val_task_explained"),
               "mean_val_gen_explained": _mean("val_gen_explained"),
               "max_normal_eq_rel_resid": max(float(v["normal_eq_rel_resid"]) for v in lay.values()),
               "bf16_fold": bf16_survival(slot["deltas"], realized_deltas(m, ctx.mR, list(slot["deltas"])),
                                          {k: v["fold"] for k, v in lay.items()})}
        table.append(row)
        ctx.log(f"    [rho={rho:g}] val KL->lane={vk['kl']:.4f} agree={vk['agree']:.3f} valBoth={row['val_Both']:.3f} "
                f"matchKL c/p={mk['code']:.4f}/{mk['prose']:.4f} feasible={row['feasible']} "
                f"val-task explained={row['mean_val_task_explained']}")
    sel = select_rho(table, a.kl_cap)
    rho_star = sel["rho"]
    for rho in list(sweep):
        if rho != rho_star:
            del sweep[rho]
    _free()
    best = sweep[rho_star]
    ctx.rho_star = rho_star
    ctx.lane_metric = best["metric"]
    model = best["model"]
    ctx.cf_model = model
    ctx.cf_allow = down_keys(LANE_LAYERS)
    payload = {"kind": "f4_closed_form_native_down", "rho": rho_star, "fp32_deltas": best["deltas"],
               "w_task": a.task_weight, "sigma_mode": a.sigma_mode, "eps_rel": a.eps_rel, "fold_rounding": a.fold_rounding,
               "layers": list(LANE_LAYERS), "rho_table": _jsonable(table)}
    dpath = os.path.join(ctx.delta_dir, f"{tag}.pt")
    torch.save(payload, dpath)
    ctx.rec["closed_form"] = {"rho_grid": ctx.rho_grid, "selection": sel, "rho_table": table,
                              "per_layer": {str(l): v for l, v in best["layers"].items()}, "tokens_per_source": n_tokens,
                              "w_task": a.task_weight, "sigma_mode": a.sigma_mode, "eps_rel": a.eps_rel,
                              "fold_rounding": a.fold_rounding, "deltas_path": dpath}
    ctx.log(f"    [closed form] selected rho={rho_star:g} ({sel['rule']})")
    ctx.save()
    train = {"wall_clock_s": round(time.time() - t0, 1), "stats_s": round(t_stats, 1), "solve_and_fold_s": round(t_solve, 1),
             "solver": "none (closed form, FP64 Cholesky per layer)", "rho": rho_star, "start": "stock", "teacher": "lane",
             "n_params_edited": int(sum(d.numel() for d in best["deltas"].values())), "peak_mem": _peak_mem(ctx.dev),
             "deltas_path": dpath}
    ctx.cf_realized = finish_native_arm(ctx, tag, model, ctx.cf_allow, ctx.lane_metric, train, intended=best["deltas"],
                                        fold_info={k: v["fold"] for k, v in best["layers"].items()})
    del sweep, best


def ensure_lane_metric(ctx: Ctx) -> Dict[int, torch.Tensor]:
    if ctx.lane_metric is None:
        rho = ctx.rho_star if ctx.rho_star is not None else 1.0
        ctx.lane_metric = metric_from_model(ctx.m_lane, ctx.f0, LANE_LAYERS,
                                            {"task": ctx.cal_b + ctx.hg_b, "code": ctx.code_cf_b, "prose": ctx.prose_cf_b},
                                            rho, ctx.args.task_weight, ctx.args.sigma_mode, ctx.args.eps_rel, ctx.dev)
        ctx.rec.setdefault("checks", {})["lane_fold_metric_rho"] = rho
    return ctx.lane_metric


def ensure_stock_metric(ctx: Ctx) -> Dict[int, torch.Tensor]:
    if ctx.stock_metric is None:
        rho = ctx.rho_star if ctx.rho_star is not None else 1.0
        ctx.stock_metric = metric_from_model(ctx.mR, ctx.f0, LANE_LAYERS,
                                             {"task": ctx.cal_b + ctx.hg_b, "code": ctx.code_cf_b, "prose": ctx.prose_cf_b},
                                             rho, ctx.args.task_weight, ctx.args.sigma_mode, ctx.args.eps_rel, ctx.dev)
        ctx.rec.setdefault("checks", {})["stock_fold_metric_rho"] = rho
    return ctx.stock_metric


def run_native_gn(ctx: Ctx, tag: str, start_model, start_label: str, teacher: str, n_steps: int) -> None:
    a = ctx.args
    ctx.log(f"\n--- {tag}: {n_steps} native GN step(s) on L{LANE_LAYERS[0]}..L{LANE_LAYERS[-1]} "
            f"{'/'.join(ctx.refine_blocks)} from {start_label}, teacher={teacher} ---")
    if teacher == "lane":
        att, outp, metric = ctx.lane_att_cache, ctx.lane_out_probs, ensure_lane_metric(ctx)
    else:
        if ctx.donor_att_cache is None:
            ctx.donor_att_cache, ctx.donor_out_probs = teacher_caches(ctx.mD, ctx.cal_b, ctx.out_batches)
        att, outp, metric = ctx.donor_att_cache, ctx.donor_out_probs, ensure_stock_metric(ctx)
    cfg = native_gn_cfg(n_steps, a.native_ridge, a.max_cg_iters, a.n_diag_probes)
    _reset_peak(ctx.dev)
    _sync(ctx.dev)
    t0 = time.time()
    prob = NativeMLPProblem(start_model, ctx.mR, ctx.cal_b, ctx.ret_batches, BRIDGE7, cfg, teacher_att_cache=att,
                            out_batches=ctx.out_batches, teacher_out_probs=outp, out_weight=a.logit_kl_weight,
                            native_blocks=ctx.refine_blocks, fold_metric=metric, fold_mode=a.fold_rounding)
    n_par = int(sum(p.numel() for p in prob.params))
    run = gn_refine(prob, cfg, n_steps, log=ctx.log, tag=tag)
    deltas = {native_tensor_name(w.block_name): w.delta.detach().cpu().clone() for _, _, w, _ in prob.wrapped}
    model = prob.materialize_folded_model(dtype=ctx.dtype)
    fold_info = dict(prob.last_fold_info)
    _sync(ctx.dev)
    sec = time.time() - t0
    mem = _peak_mem(ctx.dev)
    del prob
    _free()
    dpath = os.path.join(ctx.delta_dir, f"{tag}.pt")
    torch.save({"kind": "f4_native_gn", "teacher": teacher, "start": start_label, "fp32_deltas": deltas,
                "note": "fp32_deltas are displacements from the START model (closed-form fold or stock)",
                "native_blocks": list(ctx.refine_blocks), "layers": list(LANE_LAYERS), "gn_steps": int(n_steps),
                "history": run["history"]}, dpath)
    allow = {native_tensor_name(f"L{l}.mlp.{b}") for l in LANE_LAYERS for b in ctx.refine_blocks}
    start_R = ctx.cf_realized if start_label == "closed_form" else {}
    if start_label == "closed_form":
        allow |= set(ctx.cf_allow)
    intended = {n: d + start_R[n] if n in start_R else d for n, d in deltas.items()}
    for n, r in start_R.items():
        intended.setdefault(n, r)
    hist0 = run["history"][0] if run["history"] else {}
    train = {"wall_clock_s": round(sec, 1), "gn_steps_budget": int(n_steps), "accepted_steps": run["accepted_steps"],
             "matvecs": run["matvecs"], "start": start_label, "teacher": teacher, "n_params": n_par,
             "native_blocks": list(ctx.refine_blocks), "gamma_ridge": float(a.native_ridge),
             "logit_kl_weight": float(a.logit_kl_weight), "lam_ret": LAM_RET,
             "start_folded_loss": run["start_folded_loss"], "best_folded_loss": run["best_folded_loss"],
             "init_att_kl": hist0.get("att0"), "init_out_kl": hist0.get("out0"), "init_ret": hist0.get("ret0"),
             "steps": [{"step": h["step"], "accepted": h["accepted"], "loss0": h["loss0"], "att0": h["att0"],
                        "out0": h["out0"], "ret0": h["ret0"], "g_norm": h["g_norm"],
                        "cg": [t.get("cg", {}).get("iters") for t in h["trials"]],
                        "acc": [(t.get("tau"), t.get("alpha"), t.get("rho"), t.get("loss1"), t.get("folded_loss"))
                                for t in h["trials"] if t.get("status") == "accepted"]} for h in run["history"]],
             "history_full": run["history"], "peak_mem": mem, "deltas_path": dpath,
             "q_t_note": ("teacher=lane: BRIDGE7 attention + last-token outputs of the expanded lane on the 80 cal/guard "
                          "prompts (no answer labels)" if teacher == "lane" else
                          "teacher=Qwen3-1.7B: BRIDGE7 attention + last-token outputs, i.e. donor answer-position "
                          "distributions on the 80 cal/guard prompts")}
    finish_native_arm(ctx, tag, model, sorted(allow), metric, train, intended=intended, fold_info=fold_info)


def arm_fold_gn(ctx: Ctx) -> None:
    if ctx.cf_model is None:
        raise RuntimeError("fold_gn needs the closed_form arm earlier in --arms")
    n = int(ctx.args.refine_steps)
    run_native_gn(ctx, f"F4-FOLD-PLUS-GN{n}", ctx.cf_model, "closed_form", "lane", n)


def arm_stock_gn(ctx: Ctx) -> None:
    n = int(ctx.args.refine_steps)
    run_native_gn(ctx, f"F4-STOCK-PLUS-GN{n}", ctx.mR, "stock", "lane", n)


def arm_direct(ctx: Ctx) -> None:
    run_native_gn(ctx, DIRECT_TAG, ctx.mR, "stock", "donor", int(ctx.args.gn_steps))


ARM_RUNNERS: Dict[str, Callable[[Ctx], None]] = {"closed_form": arm_closed_form, "fold_gn": arm_fold_gn,
                                                 "stock_gn": arm_stock_gn, "direct": arm_direct}


# ================================================================================================ summary / main
def print_summary(ctx: Ctx) -> None:
    rows, fp = ctx.rec.get("rows", {}), ctx.rec.get("footprint", {})
    ctx.log(f"\n=== F4 SUMMARY (fresh HOP2 seeds {EVAL_SEEDS}, n={ctx.args.n_eval} per endpoint) ===")
    ctx.log(f"{'row':34s} {'Both':>6s} {'10KV':>6s} {'Flip':>6s} {'9KV5s':>6s} {'1Hop':>6s} {'CodeKL':>8s} "
            f"{'ProseKL':>8s} {'bytes':>13s} {'params':>12s} {'ms/fwd':>8s}")
    for row, r in rows.items():
        e, f = r["eval"], fp.get(row, {})
        ckl, pkl = r.get("code_kl"), r.get("prose_kl")
        ms = f.get("ms_per_forward_median")
        ctx.log(f"{row:34s} {e['Both']:6.3f} {e['10KV']:6.3f} {e['Flip']:6.3f} {e['9KV_5s']:6.3f} {e['1Hop']:6.3f} "
                f"{(ckl if ckl is not None else float('nan')):8.4f} {(pkl if pkl is not None else float('nan')):8.4f} "
                f"{str(f.get('safetensors_bytes', '-')):>13s} {str(f.get('params', '-')):>12s} "
                f"{(ms if ms is not None else float('nan')):8.2f}")
    for name, c in (ctx.rec.get("comparisons") or {}).items():
        d = c["Both"]
        ctx.log(f"  {name}: dBoth={d['diff']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] "
                f"McNemar p={d['mcnemar']['p_two_sided']:.3g}")
    for tag, g in (ctx.rec.get("go") or {}).items():
        if g:
            ctx.log(f"  GO[{tag}] = {g['GO']} {g['checks']}")
    v = ctx.rec.get("verdict") or {}
    if v:
        ctx.log(f"  VERDICT: {v.get('recommendation')}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="phaseF4_out")
    ap.add_argument("--extra-prose-jsonl", default="")
    ap.add_argument("--teacher-lane-dir", default="", help="HF checkpoint dir of a folded expanded quiet-lane organ")
    ap.add_argument("--teacher-deltas-pt", default="", help="payload with fp32_deltas (+ m_init_slices, recipe), e.g. "
                                                            "<out-dir>/teacher_lane_fp32_deltas.pt")
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--gn-steps", type=int, default=8, help="GN budget of the teacher compile and of F4-DIRECT")
    ap.add_argument("--refine-steps", type=int, default=2)
    ap.add_argument("--rho-grid", default="0.01,0.1,1.0,10.0")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny wiring run (n-eval 8, 1 GN step, small batches)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--arms", default=",".join(ARM_ORDER), help=f"comma list from {ARM_ORDER}")
    # data
    ap.add_argument("--n-val", type=int, default=128, help="val items per endpoint (rho selection; seeds 87101..87103)")
    ap.add_argument("--n-cal", type=int, default=64)
    ap.add_argument("--n-guard", type=int, default=16)
    ap.add_argument("--n-ret-fit", type=int, default=16, help="docs per domain in the GN retention objective (phaseE: 16)")
    ap.add_argument("--n-cf-generic", type=int, default=64, help="fit docs per domain for the closed-form moments")
    ap.add_argument("--n-match", type=int, default=16)
    ap.add_argument("--n-ret-test", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=32)
    # teacher recipe
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--max-cg-iters", type=int, default=24)
    ap.add_argument("--n-diag-probes", type=int, default=4)
    # closed form
    ap.add_argument("--task-weight", type=float, default=0.5)
    ap.add_argument("--sigma-mode", default="unit", choices=["unit", "raw"])
    ap.add_argument("--eps-rel", type=float, default=1e-6)
    ap.add_argument("--kl-cap", type=float, default=GO_KL_CAP)
    ap.add_argument("--fold-rounding", default="best", choices=["best", "gptq", "nearest"])
    # native GN
    ap.add_argument("--refine-blocks", default="down", help="native MLP blocks the GN arms edit: down[,gate,up]")
    ap.add_argument("--native-ridge", type=float, default=LANE_RIDGE)
    ap.add_argument("--logit-kl-weight", type=float, default=1.0)
    # KL matching / stats / latency
    ap.add_argument("--km-tol", type=float, default=0.10)
    ap.add_argument("--km-alpha-max", type=float, default=4.0)
    ap.add_argument("--km-iters", type=int, default=12)
    ap.add_argument("--alpha-grid", default="0.25,0.5,0.75,1.5,2.0")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--lat-batches", type=int, default=4)
    ap.add_argument("--lat-iters", type=int, default=10)
    ap.add_argument("--lat-warmup", type=int, default=2)
    ap.add_argument("--no-donor-row", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.n_eval, args.n_val, args.n_cal, args.n_guard = 8, 8, 8, 4
        args.n_ret_fit, args.n_cf_generic, args.n_match, args.n_ret_test, args.max_len = 2, 4, 2, 4, 64
        args.train_bs, args.eval_bs = 4, 8
        args.gn_steps, args.refine_steps, args.max_cg_iters, args.n_diag_probes = 1, 1, 2, 1
        args.rho_grid, args.alpha_grid, args.km_iters, args.n_boot = "0.1,1.0", "0.5", 3, 200
        args.lat_batches, args.lat_iters, args.lat_warmup = 1, 2, 1
    args.rho_grid = _floats(args.rho_grid)
    args.alpha_grid = _floats(args.alpha_grid)
    args.arms = [x.strip() for x in str(args.arms).split(",") if x.strip()]
    args.refine_blocks = tuple(x.strip() for x in str(args.refine_blocks).split(",") if x.strip())
    for x in args.arms:
        if x not in ARM_RUNNERS:
            raise SystemExit(f"unknown arm {x!r}; choose from {ARM_ORDER}")
    if len(set(args.arms)) != len(args.arms):
        raise SystemExit("duplicate arm in --arms")
    if "fold_gn" in args.arms and ("closed_form" not in args.arms or args.arms.index("closed_form") > args.arms.index("fold_gn")):
        raise SystemExit("fold_gn starts from the closed-form fold: list closed_form before it in --arms")
    if not args.refine_blocks or any(b not in _LONG for b in args.refine_blocks):
        raise SystemExit(f"--refine-blocks must be a non-empty subset of {sorted(_LONG)}")
    if not args.rho_grid or any(r < 0 for r in args.rho_grid):
        raise SystemExit("--rho-grid needs non-negative values")
    if args.teacher_lane_dir and args.teacher_deltas_pt:
        raise SystemExit("choose at most one of --teacher-lane-dir / --teacher-deltas-pt")
    if not 0.0 <= args.task_weight <= 1.0:
        raise SystemExit("--task-weight must be in [0, 1]")
    if args.n_eval < 512 and not args.smoke:
        raise SystemExit("--n-eval must be >= 512 outside --smoke")
    return args


def main(argv=None, *, tok=None, mR=None, mD=None, splits=None) -> Dict[str, Any]:
    """CLI entry. Tests inject (tok, mR, mD[, splits]) to run the full pipeline on toy models without any network."""
    args = parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # never MPS
    else:
        dev = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "deltas"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "preds"), exist_ok=True)
    print(f"=== PHASE F4 FOLD-TO-STOCK (dev={dev}, smoke={args.smoke}, arms={args.arms}, sealed_suite_v1=CLOSED) ===",
          flush=True)
    if tok is None:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if mR is None:
        mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only)
    if mD is None:
        mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only)
    mR, mD = mR.to(dev).eval(), mD.to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)
    if splits is None:
        splits = load_source_tracked_qt0_splits(args.extra_prose_jsonl or None)
    ctx = Ctx(args, dev, tok, mR, mD, splits)
    ctx.rec = {"mode": "PHASE_F4_FOLD_TO_STOCK", "smoke": bool(args.smoke), "args": vars(args), "device": str(dev),
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "python": sys.version.split()[0]},
               "sealed_suite_v1": "CLOSED (never built, read or scored; seeds 90001..90006 asserted out)",
               "lane_layers": list(LANE_LAYERS), "target_groups": [list(x) for x in BRIDGE7],
               "go_bar": {"retain_frac": GO_RETAIN_FRAC, "paired_ci95_lo_vs_lane_gt": GO_CI_LO_MIN,
                          "code_kl_le": GO_KL_CAP, "prose_kl_le": GO_KL_CAP, "exact_uint16_rollback": True},
               "rows": {}, "arms": {}, "footprint": {}, "checks": {}}
    if dev.type == "cuda":
        ctx.rec["gpu"] = torch.cuda.get_device_name(dev)
    build_data(ctx)
    ctx.save()
    score_row(ctx, "STOCK", mR)
    stock_ck = os.path.join(args.out_dir, "ckpt_stock_ref")
    _safe_rmtree(stock_ck, args.out_dir)
    mR.save_pretrained(stock_ck, safe_serialization=True)
    record_footprint(ctx, "STOCK", mR, stock_ck)
    if not args.no_donor_row:
        score_row(ctx, "DONOR", mD, retention=False)
    setup_teacher(ctx)
    for arm in args.arms:
        ARM_RUNNERS[arm](ctx)
        update_comparisons_and_go(ctx)
        _free()
    update_comparisons_and_go(ctx)
    print_summary(ctx)
    ctx.save()
    print(f"\nPHASE F4 DONE in {ctx.rec['total_sec']}s -> {ctx.out_json}", flush=True)
    return ctx.rec


if __name__ == "__main__":
    main()
