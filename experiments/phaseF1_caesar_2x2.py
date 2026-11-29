#!/usr/bin/env python3
"""phaseF1_caesar_2x2.py — Phase F / Exp F1: Caesar seam healing x shift diversity (2x2), discovery only.

STRICTLY DISCOVERY-ONLY: never calls or reads `sealed_suite_v1` (seeds 90001..90006) or its handwritten prose,
never edits the shared solver modules (`platonicswap/quiet_lane_gn.py`, `retention_objectives.py`), never touches the
locked v1.0 artifacts. Specs: audits/phaseF_council_astra_ultra.md §2 and audits/phaseF_council_fable_max.md §1.

1. Bigger Caesar eval. For each eval shift s, 26 query letters x D demo draws (D = ceil(n/26), >= 512 items for
   +3/+7/+9; +2/+4 seen-shift checks at half size). Every item has THREE random demo lines ("X -> Y"), so it can never
   equal a sealed item (all sealed Caesar items have exactly two demo lines). The demo draws come from one seeded RNG
   stream (seed 86101) that is shared across shifts, so items are paired by (draw, query) across shifts. Metrics:
   first-token top-1 (primary), exact first line WITH newline/EOS termination, termination rate, donor agreement,
   correct-letter vs strongest-rival-letter log-odds. The historical 24-item +3 set (make_caesar_discovery(3)) is
   replayed descriptively.
2. Baseline + forward-only diagnostic. Arm A IS the historical recipe (GN v2, L20..L27 head+MLP quiet lane, donor
   last-token KL on the 48 make_caesar_discovery(2)+(4) prompts, forward-KL retention lam=2, 8 GN steps). On A:
   wrong-answer classes on +3 (stock answer / X+2 / X+4 / other), lane-write scaling alpha in {0.5,1,1.5,2,3}
   (appended o/down columns only) with Code/Prose KL, and direct logit attribution (DLA) of the summed lane writes on
   failing +3 items (does the lane point at the correct letter and get outvoted, or at a wrong letter?).
3. The 2x2 (Astra design). Two 6-step lane-only prefixes, NARROW {2,4} (= historical 48 prompts) and DIVERSE
   {1,2,4,5,6,8} (the same 48 (query, slot) pairs with only the assigned shift and its demo answers changed;
   8 per shift; +3/+7/+9 never fitted). Each prefix is cloned and gets exactly 2 more JOINT GN steps:
       lane only           -> A (narrow), C (diverse)
       lane + native seam  -> B (narrow), D (diverse)
   SEAM CHOICE (one of the two specs): the Astra rank-8 native seam on the ORIGINAL o_proj / down_proj input columns of
   L26-L27, Delta W_b = U V^T with V a fixed orthonormal basis (top-8 right singular vectors of the native o/down inputs
   at the answer position of that row's fit prompts, on the prefix model) and only U learned (32,768 coefficients),
   native ridge 100x the lane ridge (gamma 5.0 vs 0.05). Why this one and not the Fable covariance-weighted ridge on
   the full base o_proj/down_proj of L20..L27: (i) it is a minimal, pre-declared intervention with a clean
   interpretation ("can a small native write seam let the base stop out-voting the lane?"), (ii) the plain ridge on U
   is exact and PSD in the gradient, GGN operator and folded-BF16 acceptance loss with no covariance estimate,
   (iii) the Fable variant edits ~42M base entries whose small heavily-ridged per-entry deltas mostly round away in
   bf16 (the "bf16 trap" that memo itself flags) and needs a 3-point gamma sweep the A100 budget does not cover, and
   (iv) a low-rank seam concentrates the change, so bf16 survival is measurable (changed-entry count, realized
   fraction of the fp32 seam norm, fold gap). Lane displacements stay anchored to their ORIGINAL initialization
   across the fork (the branch problem restores the prefix deltas measured from m_init).
4. Controls + gate. B, C, D are KL-matched to A on a fit-disjoint MATCH split by scaling all their deltas (lane
   displacement + seam) by alpha and bisecting until the binding domain is within 5% (max over Code/Prose of
   KL_arm/KL_A in [0.95, 1.05]; both domains reported). Paired exact McNemar + paired bootstrap on +3 vs A, pooled
   +7/+9. GO bar per arm: >= +8 pp first-token top-1 on +3 post-fold, McNemar p < 0.01, Code/Prose KL <= 0.02, and
   pooled +7/+9 gain > 0. Healed arms report base-bit-identical = False (EXPECTED) and are verified instead by an
   allowlist (only L26/L27 o_proj/down_proj native tensors may change), uint16 delta rollback (0 bits / 0.0 logits),
   re-apply, offline stock reload and bf16 survival of the seam. Mechanism: stock / lane alone / seam alone / both.
5. Persistence: fp32 deltas (torch.save) and the results JSON are written after EVERY arm.

Usage:
  python experiments/phaseF1_caesar_2x2.py --out-dir /content/work/phaseF1 --n-per-shift 520 --gn-steps 8
  python experiments/phaseF1_caesar_2x2.py --out-dir phaseF1_smoke --smoke --local-only
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import ExitStack
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO_ROOT, EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
import phaseD_solver_discovery as PD  # noqa: E402
import phaseE_outcome_gap as PE  # noqa: E402

BRIDGE7 = PD.BRIDGE7
SPLIT_SEED = 20261129
EVAL_DRAW_SEED = 86101          # discovery eval demo draws (disjoint from sealed 90001..90006)
NARROW = (2, 4)
DIVERSE = (1, 2, 4, 5, 6, 8)    # excludes 3, 7, 9 (held-out shifts)
PRIMARY_SHIFT = 3
UNSEEN_SHIFTS = (3, 7, 9)
SEEN_SHIFTS = (2, 4)


def L(i: int) -> str:
    return chr(ord("A") + i % 26)


def _header(s: int) -> str:
    return f"Shift letter forward by {s} in the alphabet."


# ================================================================================================ data
def caesar_fit_prompts(shift_set: Sequence[int], n_fit: int = 48) -> Tuple[List[str], List[int]]:
    """48 underlying (query, slot) pairs with fixed A/B demos (historical discovery format). NARROW reproduces
    make_caesar_discovery(2) + make_caesar_discovery(4) exactly; any other set changes ONLY the assigned shift
    (header + demo answers), cycling through the set so each shift gets n_fit/len(set) prompts."""
    base = [(q, k) for k in range(2) for q in range(2, 26)][:n_fit]
    prompts, shifts = [], []
    for n, (q, k) in enumerate(base):
        s = (2 if k == 0 else 4) if tuple(shift_set) == NARROW else shift_set[n % len(shift_set)]
        prompts.append(f"{_header(s)}\nA -> {L(s)}\nB -> {L(1 + s)}\n{L(q)} ->")
        shifts.append(s)
    return prompts, shifts


def caesar_eval_items(shift: int, n_items: int, seed: int = EVAL_DRAW_SEED, n_demos: int = 3) -> List[Dict[str, Any]]:
    """26 queries x ceil(n/26) draws; THREE random demos (never a sealed 2-demo item). The draw stream depends only on
    `seed`, so items are paired by (draw, query) across shifts."""
    rng = random.Random(seed)
    n_draws = max(1, math.ceil(n_items / 26))
    items = []
    for d in range(n_draws):
        for q in range(26):
            demos = rng.sample([x for x in range(26) if x != q], n_demos)
            lines = "\n".join(f"{L(x)} -> {L(x + shift)}" for x in demos)
            items.append({"id": f"F1-s{shift}-d{d:02d}-q{q:02d}", "prompt": f"{_header(shift)}\n{lines}\n{L(q)} ->",
                          "target": L(q + shift), "query": q, "shift": shift, "draw": d})
    return items


# ================================================================================================ seam (native low-rank) problem
class SeamLowRank(nn.Module):
    """y = inner(x) + U (V^T x[..., :in0]) on the ORIGINAL input columns of a native o_proj / down_proj.
    V (in0 x r) is a fixed orthonormal basis; U (out x r) is the learned FP32 `delta` with forward-AD tangent support."""

    def __init__(self, inner: nn.Module, in0: int, V: torch.Tensor, block_name: str, out_features: int):
        super().__init__()
        self.inner = inner
        self.in0 = int(in0)
        self.register_buffer("V", V.float().contiguous())
        self.delta = nn.Parameter(torch.zeros((out_features, V.shape[1]), dtype=torch.float32, device=V.device))
        self._tangent: Optional[torch.Tensor] = None
        self.block_name = block_name
        self.axis = "seam"
        self.start = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x).float()
        d = torch.autograd.forward_ad.make_dual(self.delta, self._tangent) if self._tangent is not None else self.delta
        z = F.linear(x.float()[..., :self.in0], self.V.t())
        return y + F.linear(z, d)

    @torch.no_grad()
    def dense_delta(self) -> torch.Tensor:
        return self.delta.detach().float() @ self.V.t()

    @torch.no_grad()
    def fold_into_copy(self, target_linear: nn.Linear) -> None:
        w = target_linear.weight.float()
        w[:, :self.in0].add_(self.dense_delta().to(w.device))
        target_linear.weight.copy_(w.to(target_linear.weight.dtype))


class SeamProblem(QGN.QuietLaneProblem):
    """QuietLaneProblem + native rank-r seam params with their own (larger) ridge in loss, gradient, GGN and folded loss."""

    def __init__(self, *args, seam_layers: Sequence[int] = (26, 27), seam_V: Optional[Dict[str, torch.Tensor]] = None,
                 gamma_seam: float = 5.0, **kw):
        super().__init__(*args, **kw)
        cfg0 = self.mR_cfg
        hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
        q0, f0 = cfg0.num_attention_heads * hd, cfg0.intermediate_size
        self.gamma_seam = float(gamma_seam)
        self.seam_idx: List[int] = []
        for l in seam_layers:
            for sub, attr, in0, tag in ((self.mc.model.layers[l].self_attn, "o_proj", q0, "attn.o_seam"),
                                        (self.mc.model.layers[l].mlp, "down_proj", f0, "mlp.down_seam")):
                name = f"L{l}.{tag}"
                inner = getattr(sub, attr)
                w = SeamLowRank(inner, in0, seam_V[name].to(self.dev), name, cfg0.hidden_size)
                setattr(sub, attr, w)
                self.wrapped.append((sub, attr, w, "out"))
                self.seam_idx.append(len(self.wrapped) - 1)
        self.params = [w.delta for _, _, w, _ in self.wrapped]
        self.roles = [r for _, _, _, r in self.wrapped]
        self.block_names = [w.block_name for _, _, w, _ in self.wrapped]

    def eval_loss_and_grad(self, need_grad: bool = True, active_idxs=None):
        total, task, ret, reg, g_list, diag = super().eval_loss_and_grad(need_grad=need_grad, active_idxs=active_idxs)
        extra = self.gamma_seam - self.cfg.gamma_ridge
        add = sum(0.5 * extra * float(self.params[i].detach().pow(2).sum().item()) for i in self.seam_idx)
        if g_list is not None:
            idxs = list(range(len(self.params))) if active_idxs is None else list(active_idxs)
            for j, i in enumerate(idxs):
                if i in self.seam_idx:
                    g_list[j].add_(self.params[i].detach(), alpha=extra)
        return total + add, task, ret, reg + add, g_list, diag

    def exact_ggn_vp(self, idxs, v_list, include_ridge: bool = True):
        out = super().exact_ggn_vp(idxs, v_list, include_ridge=include_ridge)
        if include_ridge:
            extra = self.gamma_seam - self.cfg.gamma_ridge
            for j, i in enumerate(idxs):
                if i in self.seam_idx:
                    out[j].add_(v_list[j], alpha=extra)
        return out

    @torch.no_grad()
    def eval_folded_loss(self, folded):
        total, task, ret = super().eval_folded_loss(folded)
        # The parent counted each seam wrapper as a full-matrix "cols from 0" diff at gamma_ridge (double-counting the
        # lane columns of o/down). Replace that with the true native-column diff at gamma_seam.
        for i in self.seam_idx:
            _, attr, w, _ = self.wrapped[i]
            l = int(w.block_name.split(".")[0][1:])
            sub_f = folded.model.layers[l].self_attn if ".attn." in w.block_name else folded.model.layers[l].mlp
            sub_0 = self.m_exp_ref.model.layers[l].self_attn if ".attn." in w.block_name else self.m_exp_ref.model.layers[l].mlp
            diff = getattr(sub_f, attr).weight.float() - getattr(sub_0, attr).weight.float()
            total -= 0.5 * self.cfg.gamma_ridge * float(diff.pow(2).sum().item())
            total += 0.5 * self.gamma_seam * float(diff[:, :w.in0].pow(2).sum().item())
        return total, task, ret


# ================================================================================================ GN loop (mirrors QGN.compile_quiet_lane_gn_v2)
def gn_run(prob, cfg, subsets: Sequence[str], tau: float, log=print, tag: str = "") -> Dict[str, Any]:
    """Run GN v2 trust-region steps on an existing problem from its CURRENT deltas (so a fork keeps the prefix anchored
    at the original init). Identical step / PCG / rho / folded-BF16 acceptance logic to compile_quiet_lane_gn_v2."""
    t0 = time.time()
    best_snap = prob.snapshot()
    best_folded = float("inf")
    if cfg.check_folded_bf16:
        f0 = prob.materialize_folded_model(dtype=cfg.bf16_dtype)
        best_folded, _, _ = prob.eval_folded_loss(f0)
        del f0
    history: List[Dict[str, Any]] = []
    for k, subset in enumerate(subsets):
        idxs = prob.active_indices(subset) or prob.active_indices("all")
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
                loss1, task1, ret1, reg1, _, _ = prob.eval_loss_and_grad(need_grad=False, active_idxs=idxs)
                actual = loss0 - loss1
                pred_s = -step_alpha * g_dot_s - 0.5 * step_alpha ** 2 * sHs
                rho = actual / max(pred_s, 1e-12)
                rec = {"trial": trial_idx, "ls": ls_i, "tau": tau, "alpha": step_alpha, "loss0": loss0, "loss1": loss1,
                       "task1": task1, "ret1": ret1, "reg1": reg1, "actual_red": actual, "pred_red": pred_s, "rho": rho,
                       "s_norm": s_norm * step_alpha, "cg": cg_info}
                if actual > 0.0 and rho >= cfg.rho_accept:
                    rec["status"] = "accepted"
                    if cfg.check_folded_bf16:
                        fc = prob.materialize_folded_model(dtype=cfg.bf16_dtype)
                        floss, ftask, fret = prob.eval_folded_loss(fc)
                        rec.update({"folded_loss": floss, "folded_task": ftask, "folded_ret": fret, "fold_gap": floss - loss1})
                        if floss < best_folded:
                            best_folded, best_snap = floss, prob.snapshot()
                        del fc
                    else:
                        best_snap = prob.snapshot()
                    trials.append(rec)
                    trial_ok = accepted = True
                    if step_alpha == 1.0 and rho >= cfg.rho_good:
                        tau = max(cfg.tau_min, tau * 0.5)
                    elif rho < 0.25:
                        tau = min(cfg.tau_max, tau * 2.0)
                    log(f"    [F1-GN {tag} {k + 1}/{len(subsets)} {subset:3s}] tau={rec['tau']:.4f} a={step_alpha:.2f} rho={rho:.2f} "
                        f"cg={cg_info['iters']}({cg_info['exit']}) | loss {loss0:.4f}->{loss1:.4f} (task {task0:.4f}->{task1:.4f}, "
                        f"ret {ret0:.4f}->{ret1:.4f}, reg {reg0:.4f}->{reg1:.4f})")
                    break
                rec["status"] = "rejected_ls"
                trials.append(rec)
                step_alpha *= 0.5
            if trial_ok:
                break
            prob.restore(snap0)
            tau = min(cfg.tau_max, tau * 4.0)
        history.append({"step": k + 1, "subset": subset, "accepted": accepted, "loss0": loss0, "task0": task0,
                        "ret0": ret0, "reg0": reg0, "g_norm": g_norm, "trials": trials})
        if not accepted:
            prob.restore(snap0)
            if subset in ("out", "in"):
                continue
            break
    prob.restore(best_snap)
    return {"history": history, "tau": tau, "best_folded_loss": best_folded, "sec": round(time.time() - t0, 1),
            "matvecs": prob.matvec_count}


def prob_deltas(prob) -> Dict[str, Dict[str, torch.Tensor]]:
    lane, seam, seamV = {}, {}, {}
    for _, _, w, _ in prob.wrapped:
        if isinstance(w, SeamLowRank):
            seam[w.block_name] = w.delta.detach().cpu().clone()
            seamV[w.block_name] = w.V.detach().cpu().clone()
        else:
            lane[w.block_name] = w.delta.detach().cpu().clone()
    return {"lane": lane, "seam": seam, "seam_V": seamV}


# ================================================================================================ materialize (alpha, components)
@torch.no_grad()
def materialize(m_init, mR_cfg, deltas: Dict[str, Dict[str, torch.Tensor]], alpha: float = 1.0,
                lane: bool = True, seam: bool = True) -> Qwen3ForCausalLM:
    """m_init + alpha * lane displacement (+ alpha * native seam U V^T). alpha=1, both -> identical to the solver fold."""
    m = PE.materialize_alpha(m_init, mR_cfg, deltas["lane"], alpha if lane else 0.0)
    if seam and deltas.get("seam"):
        hd = getattr(mR_cfg, "head_dim", None) or (mR_cfg.hidden_size // mR_cfg.num_attention_heads)
        q0, f0 = mR_cfg.num_attention_heads * hd, mR_cfg.intermediate_size
        for name, U in deltas["seam"].items():
            l = int(name.split(".")[0][1:])
            V = deltas["seam_V"][name]
            lin = m.model.layers[l].self_attn.o_proj if ".attn." in name else m.model.layers[l].mlp.down_proj
            in0 = q0 if ".attn." in name else f0
            w = lin.weight.float()
            w[:, :in0].add_((float(alpha) * (U.float() @ V.float().t())).to(w.device))
            lin.weight.copy_(w.to(lin.weight.dtype))
    return m


@torch.no_grad()
def scale_lane_writes(mod, mR_cfg, layers: Sequence[int], a: float) -> Qwen3ForCausalLM:
    hd = getattr(mR_cfg, "head_dim", None) or (mR_cfg.hidden_size // mR_cfg.num_attention_heads)
    q0, f0 = mR_cfg.num_attention_heads * hd, mR_cfg.intermediate_size
    m = copy.deepcopy(mod)
    for l in layers:
        for lin, c0 in ((m.model.layers[l].self_attn.o_proj, q0), (m.model.layers[l].mlp.down_proj, f0)):
            w = lin.weight.float()
            w[:, c0:].mul_(a)
            lin.weight.copy_(w.to(lin.weight.dtype))
    return m


# ================================================================================================ eval
def letter_ids(tok) -> List[int]:
    return [tok.encode(" " + L(i), add_special_tokens=False)[0] for i in range(26)]


@torch.no_grad()
def eval_caesar_set(mod, tok, items: Sequence[Dict[str, Any]], lids: List[int], donor_argmax: Optional[np.ndarray] = None,
                    bs: int = 64, gen: bool = True) -> Dict[str, Any]:
    dev = next(mod.parameters()).device
    side = tok.padding_side
    tok.padding_side = "left"
    top1, argm, logodds = [], [], []
    try:
        for st in range(0, len(items), bs):
            sub = items[st:st + bs]
            enc = tok([x["prompt"] for x in sub], return_tensors="pt", padding=True).to(dev)
            lp = F.log_softmax(mod(enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float(), -1).cpu()
            am = lp.argmax(-1)
            for j, it in enumerate(sub):
                t = lids[(it["query"] + it["shift"]) % 26]
                top1.append(int(am[j]) == t)
                argm.append(int(am[j]))
                others = torch.tensor([lids[i] for i in range(26) if lids[i] != t])
                logodds.append(float(lp[j, t] - lp[j, others].max()))
    finally:
        tok.padding_side = side
    out = {"first_top1": np.array(top1, bool), "argmax": np.array(argm), "logodds": np.array(logodds)}
    if gen:
        gens = H._generate_first_lines(mod, tok, [x["prompt"] for x in items], 4, bs)
        ex, term = [], []
        for (g, has_eos), it in zip(gens, items):
            line = g.split("\n")[0].strip()
            terminated = ("\n" in g) or has_eos
            ex.append(line == it["target"] and terminated)
            term.append(terminated)
        out["exact"] = np.array(ex, bool)
        out["term"] = np.array(term, bool)
    if donor_argmax is not None:
        out["donor_agree"] = out["argmax"] == donor_argmax
    return out


def summarize_set(r: Dict[str, Any]) -> Dict[str, Any]:
    s = {"n": int(len(r["first_top1"])), "first_top1": float(r["first_top1"].mean()), "logodds_mean": float(r["logodds"].mean())}
    for k in ("exact", "term", "donor_agree"):
        if k in r:
            s[k] = float(np.mean(r[k]))
    return s


def _bits(a: np.ndarray) -> str:
    return "".join("1" if x else "0" for x in a)


def wrong_answer_classes(r_arm, r_stock, items, lids) -> Dict[str, Any]:
    """Classes of wrong first-token answers; r_stock=None skips the 'stock_answer' class (for classifying stock itself)."""
    id2l = {t: i for i, t in enumerate(lids)}
    cnt = {"stock_answer": 0, "x_plus_2": 0, "x_plus_4": 0, "other_letter": 0, "non_letter": 0}
    n = 0
    for j, it in enumerate(items):
        if r_arm["first_top1"][j]:
            continue
        n += 1
        p = int(r_arm["argmax"][j])
        if r_stock is not None and p == int(r_stock["argmax"][j]):
            cnt["stock_answer"] += 1
        elif p not in id2l:
            cnt["non_letter"] += 1
        elif id2l[p] == (it["query"] + 2) % 26:
            cnt["x_plus_2"] += 1
        elif id2l[p] == (it["query"] + 4) % 26:
            cnt["x_plus_4"] += 1
        else:
            cnt["other_letter"] += 1
    return {"n_wrong": n, **{k: round(v / max(n, 1), 4) for k, v in cnt.items()}, "counts": cnt}


@torch.no_grad()
def lane_dla(mod, mR_cfg, tok, items, layers: Sequence[int], lids: List[int], r_arm, r_stock, bs: int = 32) -> Dict[str, Any]:
    """Direct logit attribution of the summed appended-lane writes (o_proj[:, q0:], down_proj[:, f0:]) at the answer
    position, linearized through the final RMSNorm, restricted to the 26 letter tokens. Analysis-only temporary hooks."""
    dev = next(mod.parameters()).device
    hd = getattr(mR_cfg, "head_dim", None) or (mR_cfg.hidden_size // mR_cfg.num_attention_heads)
    q0, f0 = mR_cfg.num_attention_heads * hd, mR_cfg.intermediate_size
    lid_t = torch.tensor(lids, device=dev)
    WU = mod.lm_head.weight[lid_t].float()                     # (26, d)
    gN = mod.model.norm.weight.float()
    eps = getattr(mod.config, "rms_norm_eps", 1e-6)
    cls = {"fail": {"correct": 0, "x_plus_2": 0, "x_plus_4": 0, "stock_answer": 0, "other": 0, "n": 0},
           "pass": {"correct": 0, "n": 0}}
    outvoted = 0
    side = tok.padding_side
    tok.padding_side = "left"
    id2l = {t: i for i, t in enumerate(lids)}
    try:
        for st in range(0, len(items), bs):
            sub = items[st:st + bs]
            enc = tok([x["prompt"] for x in sub], return_tensors="pt", padding=True).to(dev)
            box: Dict[str, torch.Tensor] = {}
            with ExitStack() as stk:
                for l in layers:
                    stk.callback(mod.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
                        lambda _m, a, li=l: box.__setitem__(f"o{li}", a[0][:, -1, q0:].float())).remove)
                    stk.callback(mod.model.layers[l].mlp.down_proj.register_forward_pre_hook(
                        lambda _m, a, li=l: box.__setitem__(f"d{li}", a[0][:, -1, f0:].float())).remove)
                stk.callback(mod.model.norm.register_forward_pre_hook(
                    lambda _m, a: box.__setitem__("hN", a[0][:, -1, :].float())).remove)
                mod(enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            write = torch.zeros_like(box["hN"])
            for l in layers:
                write += box[f"o{l}"] @ mod.model.layers[l].self_attn.o_proj.weight[:, q0:].float().t()
                write += box[f"d{l}"] @ mod.model.layers[l].mlp.down_proj.weight[:, f0:].float().t()
            rms = box["hN"].pow(2).mean(-1, keepdim=True).add(eps).sqrt()
            dla = ((write * gN) / rms) @ WU.t()                    # (B, 26)
            top = dla.argmax(-1).cpu().tolist()
            for j, it in enumerate(sub):
                gi = st + j
                corr = (it["query"] + it["shift"]) % 26
                if r_arm["first_top1"][gi]:
                    cls["pass"]["n"] += 1
                    cls["pass"]["correct"] += int(top[j] == corr)
                    continue
                c = cls["fail"]
                c["n"] += 1
                sp = id2l.get(int(r_stock["argmax"][gi]), -1)
                if top[j] == corr:
                    c["correct"] += 1
                    outvoted += 1
                elif top[j] == (it["query"] + 2) % 26:
                    c["x_plus_2"] += 1
                elif top[j] == (it["query"] + 4) % 26:
                    c["x_plus_4"] += 1
                elif top[j] == sp:
                    c["stock_answer"] += 1
                else:
                    c["other"] += 1
    finally:
        tok.padding_side = side
    f = cls["fail"]
    return {"fail_n": f["n"], "fail_dla_top": {k: round(v / max(f["n"], 1), 4) for k, v in f.items() if k != "n"},
            "pass_n": cls["pass"]["n"], "pass_dla_points_correct": round(cls["pass"]["correct"] / max(cls["pass"]["n"], 1), 4),
            "lane_correct_but_outvoted_frac_of_fail": round(outvoted / max(f["n"], 1), 4)}


# ================================================================================================ deployment verification
@torch.no_grad()
def verify_healed_deployment(mod, mR, tok, ck_dir: str, allow_keys: Sequence[str]) -> Dict[str, Any]:
    """For arms that EDIT native slices: base-bit-identical is expected False. Check offline stock reload (0.0 diff),
    allowlist of changed native tensors, uint16 delta rollback (0 bits, 0.0 logits), exact re-apply, and lane slicing."""
    dev = next(mR.parameters()).device
    if os.path.isdir(ck_dir):
        shutil.rmtree(ck_dir)
    mod.save_pretrained(ck_dir, safe_serialization=True)
    tok.save_pretrained(ck_dir)
    re_m = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=next(mod.parameters()).dtype, local_files_only=True).to(dev).eval()
    ids = tok("The quick brown fox jumped over the lazy dog.", return_tensors="pt")["input_ids"].to(dev)
    am = torch.ones_like(ids)
    reload_diff = float((re_m(ids, attention_mask=am).logits.float() - mod(ids, attention_mask=am).logits.float()).abs().max().item())
    sliced = Qwen3ForCausalLM(copy.deepcopy(mR.config)).eval()
    for p in sliced.parameters():
        p.data = p.data.to(next(mR.parameters()).dtype)
    sdr, sds = re_m.state_dict(), sliced.state_dict()
    for k, v in sds.items():
        v.copy_(sdr[k][tuple(slice(0, s) for s in v.shape)].cpu())
    sliced = sliced.to(dev).eval()
    sd0 = mR.state_dict()
    changed = [k for k, v in sliced.state_dict().items() if not torch.equal(v.cpu(), sd0[k].cpu())]
    allow_ok = all(k in set(allow_keys) for k in changed)
    tensors, manifest = H.extract_sparse_delta(mR, sliced)
    rb = copy.deepcopy(sliced)
    a1 = H.apply_delta_(rb, tensors, manifest, sign=-1)
    rb_bits = H.max_bit_diff(rb, mR)["max_bit_diff"]
    rb_logits = float((rb(ids, attention_mask=am).logits.float() - mR(ids, attention_mask=am).logits.float()).abs().max().item())
    a2 = H.apply_delta_(rb, tensors, manifest, sign=+1)
    reapply_bits = H.max_bit_diff(rb, sliced)["max_bit_diff"]
    del re_m, rb, sliced
    return {"reload_class": "Qwen3ForCausalLM", "reload_max_logit_diff": reload_diff,
            "base_weights_100pct_bit_identical": len(changed) == 0, "base_bit_identical_expected": False,
            "changed_native_tensors": changed, "allowlist_ok": allow_ok, "native_changed_entries": int(manifest["nnz_total"]),
            "u16_rollback_max_bit_diff": rb_bits, "u16_rollback_max_logit_diff": rb_logits, "u16_rollback_sha_ok": a1["ok"],
            "u16_reapply_max_bit_diff": reapply_bits, "u16_reapply_sha_ok": a2["ok"],
            "all_pass": bool(reload_diff == 0.0 and allow_ok and rb_bits == 0 and rb_logits == 0.0 and reapply_bits == 0
                             and a1["ok"] and a2["ok"])}


@torch.no_grad()
def seam_bf16_survival(mod, m_init, mR_cfg, deltas) -> Dict[str, Any]:
    hd = getattr(mR_cfg, "head_dim", None) or (mR_cfg.hidden_size // mR_cfg.num_attention_heads)
    q0, f0 = mR_cfg.num_attention_heads * hd, mR_cfg.intermediate_size
    out = {}
    for name, U in deltas.get("seam", {}).items():
        l = int(name.split(".")[0][1:])
        V = deltas["seam_V"][name]
        att = ".attn." in name
        in0 = q0 if att else f0
        w1 = (mod.model.layers[l].self_attn.o_proj if att else mod.model.layers[l].mlp.down_proj).weight[:, :in0].float().cpu()
        w0 = (m_init.model.layers[l].self_attn.o_proj if att else m_init.model.layers[l].mlp.down_proj).weight[:, :in0].float().cpu()
        dense = U.float() @ V.float().t()
        real = w1 - w0
        out[name] = {"fp32_norm": float(dense.norm()), "bf16_realized_norm": float(real.norm()),
                     "realized_frac": float(real.norm() / dense.norm().clamp_min(1e-30)),
                     "cos_realized_vs_fp32": float(F.cosine_similarity(real.reshape(1, -1), dense.reshape(1, -1)).item()),
                     "changed_entries": int((w1 != w0).sum()), "n_entries": int(w1.numel())}
    return out


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="phaseF1_out")
    ap.add_argument("--n-per-shift", type=int, default=520, help="items per unseen eval shift (+3/+7/+9); seen +2/+4 get half")
    ap.add_argument("--gn-steps", type=int, default=8, help="total GN steps per arm (prefix = gn_steps - branch_steps)")
    ap.add_argument("--branch-steps", type=int, default=2)
    ap.add_argument("--cg-iters", type=int, default=24)
    ap.add_argument("--diag-probes", type=int, default=4)
    ap.add_argument("--max-lm-trials", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--solver-device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="auto = --device, except MPS -> cpu (MPS lacks forward-AD for F.linear in torch 2.15)")
    ap.add_argument("--band", default="20-27")
    ap.add_argument("--seam-layers", default="26,27")
    ap.add_argument("--seam-rank", type=int, default=8)
    ap.add_argument("--seam-ridge-mult", type=float, default=100.0)
    ap.add_argument("--n-fit", type=int, default=48)
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--lam-ret", type=float, default=2.0)
    ap.add_argument("--n-ret", type=int, default=16)
    ap.add_argument("--n-match", type=int, default=8)
    ap.add_argument("--n-kltest", type=int, default=32)
    ap.add_argument("--write-scales", default="0.5,1,1.5,2,3")
    ap.add_argument("--eval-bs", type=int, default=64)
    ap.add_argument("--screen-n", type=int, default=130, help="items per shift for the donor/stock +1..+12 screen (0 = off)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--keep-ckpt", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_per_shift = min(args.n_per_shift, 26)
        args.gn_steps, args.branch_steps = min(args.gn_steps, 3), 1
        args.cg_iters, args.diag_probes, args.max_lm_trials = min(args.cg_iters, 2), 1, min(args.max_lm_trials, 2)
        args.n_fit = min(args.n_fit, 12)
        args.n_ret, args.n_match, args.n_kltest = 4, 4, 8
        args.write_scales = "1,2"
        args.bs = min(args.bs, 4)
        args.eval_bs = min(args.eval_bs, 26)
        args.screen_n = min(args.screen_n, 26)
    assert args.gn_steps > args.branch_steps >= 1
    a, b = args.band.split("-")
    band = tuple(range(int(a), int(b) + 1))
    seam_layers = tuple(int(x) for x in args.seam_layers.split(","))
    assert all(l in band for l in seam_layers), "seam layers must lie inside the lane band"

    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "phaseF1_results.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")) \
        if args.device == "auto" else torch.device(args.device)
    sdev = (torch.device("cpu") if dev.type == "mps" else dev) if args.solver_device == "auto" else torch.device(args.solver_device)
    t_all = time.time()
    print(f"=== PHASE F1 CAESAR 2x2 (dev={dev}, solver_dev={sdev}, smoke={args.smoke}, sealed_suite_v1=CLOSED) ===", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)
    lids = letter_ids(tok)

    out: Dict[str, Any] = {"config": vars(args), "dev": str(dev), "solver_dev": str(sdev),
                           "design": {"narrow": list(NARROW), "diverse": list(DIVERSE), "unseen": list(UNSEEN_SHIFTS),
                                      "seen": list(SEEN_SHIFTS), "eval_draw_seed": EVAL_DRAW_SEED, "n_demos_eval": 3,
                                      "seam": {"type": "astra_rank_r_native_UVt", "layers": list(seam_layers), "rank": args.seam_rank,
                                               "gamma_lane": 0.05, "gamma_seam": 0.05 * args.seam_ridge_mult}},
                           "results": {}, "stats": {}, "timing": {}}

    def _dump():
        out["timing"]["total_sec"] = round(time.time() - t_all, 1)
        if torch.cuda.is_available():
            out["timing"]["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        with open(res_path, "w") as f:
            json.dump(out, f, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))

    # ------------------------------------------------------------------ eval items
    eval_sets: Dict[int, List[Dict[str, Any]]] = {}
    for s in UNSEEN_SHIFTS:
        eval_sets[s] = caesar_eval_items(s, args.n_per_shift)
    for s in SEEN_SHIFTS:
        eval_sets[s] = caesar_eval_items(s, max(26, args.n_per_shift // 2))
    cp3, ct3 = H.make_caesar_discovery(3)
    hist24 = [{"id": f"H24-{i:02d}", "prompt": p, "target": t, "query": i + 2, "shift": 3} for i, (p, t) in enumerate(zip(cp3, ct3))]
    out["design"]["eval_n"] = {str(s): len(v) for s, v in eval_sets.items()}

    # ------------------------------------------------------------------ retention / match / KL-test (pydoc prose, no sealed prose)
    topics = PE.load_pydoc_topics()
    prose_jsonl = os.path.join(args.out_dir, "_pydoc_prose.jsonl")
    with open(prose_jsonl, "w", encoding="utf-8") as f:
        for k, txt in topics:
            f.write(json.dumps({"text": txt, "source": f"pydoc/{k}"}) + "\n")
    splits = PD.load_source_tracked_qt0_splits(prose_jsonl, seed=SPLIT_SEED)
    tok.padding_side = "right"

    def _enc(docs):
        return GN.make_batches(tok([x["text"] for x in docs], return_tensors="pt", padding=True, truncation=True, max_length=160), args.bs)
    code_fit_b, prose_fit_b = _enc(splits["code_fit"][:args.n_ret]), _enc(splits["prose_fit"][:args.n_ret])
    ret = RO.prepare_retention_group_batches(mR, code_fit_b + prose_fit_b,
                                             group_names=["code"] * len(code_fit_b) + ["prose"] * len(prose_fit_b))
    ref_match: Dict[str, List] = {}
    with torch.no_grad():
        for g, docs in (("code", splits["code_match"][:args.n_match]), ("prose", splits["prose_match"][:args.n_match])):
            ref_match[g] = []
            for ids, am in _enc(docs):
                lp = F.log_softmax(mR(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float(), -1).cpu()
                ref_match[g].append((ids, am, lp))
    code_kt, prose_kt = splits["code_test"][:args.n_kltest], splits["prose_test"][:args.n_kltest]

    # ------------------------------------------------------------------ fit prompts (paired across rows)
    tok.padding_side = "left"
    fit_narrow, sh_n = caesar_fit_prompts(NARROW, args.n_fit)
    fit_diverse, sh_d = caesar_fit_prompts(DIVERSE, args.n_fit)
    if args.n_fit == 48:
        cp2, _ = H.make_caesar_discovery(2)
        cp4, _ = H.make_caesar_discovery(4)
        assert fit_narrow == cp2 + cp4, "NARROW fit set must equal the historical make_caesar_discovery(2)+(4) prompts"
    assert not (set(sh_n + sh_d) & set(UNSEEN_SHIFTS))
    out["design"]["fit_shift_counts"] = {"narrow": {str(s): sh_n.count(s) for s in sorted(set(sh_n))},
                                         "diverse": {str(s): sh_d.count(s) for s in sorted(set(sh_d))}}
    fit_b = {"narrow": GN.make_batches(tok(fit_narrow, return_tensors="pt", padding=True), args.bs),
             "diverse": GN.make_batches(tok(fit_diverse, return_tensors="pt", padding=True), args.bs)}

    # ------------------------------------------------------------------ stock + donor
    caches: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _eval_all(tag: str, mod, donor_am: Optional[Dict[int, np.ndarray]] = None, sets=None, gen: bool = True,
                  kl: bool = True, store: bool = True, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        te = time.time()
        sets = sets if sets is not None else list(eval_sets)
        rs = {s: eval_caesar_set(mod, tok, eval_sets[s], lids, None if donor_am is None else donor_am[s], args.eval_bs, gen) for s in sets}
        met: Dict[str, Any] = {"shifts": {str(s): summarize_set(r) for s, r in rs.items()}}
        met["items"] = {str(s): {"first_top1": _bits(rs[s]["first_top1"]), **({"exact": _bits(rs[s]["exact"])} if "exact" in rs[s] else {})}
                        for s in rs if s in UNSEEN_SHIFTS}
        if gen:
            h = eval_caesar_set(mod, tok, hist24, lids, None, args.eval_bs, True)
            met["hist24_p3"] = summarize_set(h)
        if kl:
            rc = H.eval_retention_pair(mod, mR, tok, code_kt, bs=8)
            rp = H.eval_retention_pair(mod, mR, tok, prose_kt, bs=8)
            bc, bp = H.retention_bootstrap(rc, n_boot=2000), H.retention_bootstrap(rp, n_boot=2000)
            met.update({"code_kl": rc["kl_mean"], "code_p99": rc["kl_p99"], "code_ppl": rc["ppl_ratio"], "code_kl_ci": bc["kl_mean_ci"],
                        "prose_kl": rp["kl_mean"], "prose_p99": rp["kl_p99"], "prose_ppl": rp["ppl_ratio"], "prose_kl_ci": bp["kl_mean_ci"],
                        "match_kl": PE.km_kl(mod, ref_match)})
        met["eval_sec"] = round(time.time() - te, 1)
        if extra:
            met.update(extra)
        p3 = met["shifts"].get(str(PRIMARY_SHIFT), {})
        print(f"  [{tag:26s}] +3 top1={p3.get('first_top1', float('nan')):.3f} exact={p3.get('exact', float('nan')):.3f} "
              f"| " + " ".join(f"+{s}={met['shifts'][str(s)]['first_top1']:.3f}" for s in sets if s != PRIMARY_SHIFT)
              + (f" | CodeKL={met['code_kl']:.4f} ProseKL={met['prose_kl']:.4f}" if kl else ""), flush=True)
        if store:
            out["results"][tag] = met
            caches[tag] = rs
            _dump()
        return met

    met_stock = _eval_all("STOCK", mR)
    met_donor = _eval_all("DONOR", mD, kl=False)
    donor_am = {s: caches["DONOR"][s]["argmax"] for s in eval_sets}
    for s in eval_sets:   # donor agreement for stock
        out["results"]["STOCK"]["shifts"][str(s)]["donor_agree"] = float(np.mean(caches["STOCK"][s]["argmax"] == donor_am[s]))
    out["donor_filter"] = {str(s): {"donor": met_donor["shifts"][str(s)]["first_top1"], "stock": met_stock["shifts"][str(s)]["first_top1"],
                                    "keep": bool(met_donor["shifts"][str(s)]["first_top1"] >= 0.80 and
                                                 met_donor["shifts"][str(s)]["first_top1"] - met_stock["shifts"][str(s)]["first_top1"] >= 0.20)}
                           for s in eval_sets}
    print(f"[donor filter] {out['donor_filter']}", flush=True)
    # Donor/stock screen over shifts 1..12 (first-token only; Fable 1a filter: donor >= 0.80 and donor - stock >= 0.20)
    if args.screen_n > 0:
        scr = {}
        for s in range(1, 13):
            its = caesar_eval_items(s, args.screen_n, seed=EVAL_DRAW_SEED + 1)
            d_ = eval_caesar_set(mD, tok, its, lids, None, args.eval_bs, gen=False)["first_top1"].mean()
            s_ = eval_caesar_set(mR, tok, its, lids, None, args.eval_bs, gen=False)["first_top1"].mean()
            scr[str(s)] = {"donor": float(d_), "stock": float(s_), "keep": bool(d_ >= 0.80 and d_ - s_ >= 0.20)}
        out["shift_screen_1_12"] = scr
        print(f"[shift screen] " + " ".join(f"+{k}:D{v['donor']:.2f}/S{v['stock']:.2f}" for k, v in scr.items()), flush=True)
    _dump()

    # ------------------------------------------------------------------ quiet lane init
    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=list(band), max_tokens_per_source=1024)
    m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=args.add_kv, add_mlp=args.add_mlp, z_attn_by_layer=z_a, z_mlp_by_layer=z_m,
                                           active_layers=band, init_mode="masked_svd", split_gate_up_subspace=True)
    del z_a, z_m
    if sdev != dev:
        m_init = m_init.to(sdev)
    cfg = QGN.QuietLaneGNConfig(active_layers=band, edit_head_lane=True, edit_mlp_lane=True, objective="donor_logit_kl",
                                retention_mode="forward_kl", schedule="alternating", gn_steps=args.gn_steps,
                                max_cg_iters=args.cg_iters, gamma_ridge=0.05, tau_init=0.10, lam_ret=args.lam_ret,
                                max_lm_trials=args.max_lm_trials, n_diag_probes=args.diag_probes)
    n_prefix = args.gn_steps - args.branch_steps
    prefix_subsets = (["out", "in"] + ["all"] * max(0, n_prefix - 2))[:n_prefix]
    branch_subsets = ["all"] * args.branch_steps
    cfg0 = mR.config
    hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
    q0, f0 = cfg0.num_attention_heads * hd, cfg0.intermediate_size
    allow_keys = [f"model.layers.{l}.self_attn.o_proj.weight" for l in seam_layers] + \
                 [f"model.layers.{l}.mlp.down_proj.weight" for l in seam_layers]

    def _teacher(row):
        if sdev == dev:
            return mD
        seqs = []
        for ids, am in fit_b[row]:
            for i in range(ids.shape[0]):
                seqs.append(tuple(int(x) for x in ids[i][am[i].bool()].tolist()))
        return PE.TableLastTokenTeacher(mD, fit_b[row], seqs, seed=None)

    def _new_problem(row: str, seam_V: Optional[Dict[str, torch.Tensor]] = None):
        kw = dict(m_exp=m_init, mR=mR, mD=_teacher(row), att_batches=[], ret_group_batches=ret, target_groups=BRIDGE7,
                  cfg=cfg, logit_batches=fit_b[row])
        if seam_V is None:
            return QGN.QuietLaneProblem(**kw)
        return SeamProblem(**kw, seam_layers=seam_layers, seam_V=seam_V, gamma_seam=0.05 * args.seam_ridge_mult)

    @torch.no_grad()
    def _seam_basis(prefix_model, row: str) -> Dict[str, torch.Tensor]:
        """Top-r right singular vectors of the native o_proj / down_proj inputs at the answer position of the row's fit prompts."""
        box: Dict[str, List[torch.Tensor]] = {}
        pm = prefix_model.to(dev)
        with ExitStack() as stk:
            for l in seam_layers:
                stk.callback(pm.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
                    lambda _m, a_, li=l: box.setdefault(f"L{li}.attn.o_seam", []).append(a_[0][:, -1, :q0].float().cpu())).remove)
                stk.callback(pm.model.layers[l].mlp.down_proj.register_forward_pre_hook(
                    lambda _m, a_, li=l: box.setdefault(f"L{li}.mlp.down_seam", []).append(a_[0][:, -1, :f0].float().cpu())).remove)
            for ids, am in fit_b[row]:
                pm(ids.to(dev), attention_mask=am.to(dev), use_cache=False)
        Vs = {}
        for name, xs in box.items():
            X = torch.cat(xs, 0)
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
            Vs[name] = Vh[:args.seam_rank].t().contiguous()
        return Vs

    def _save_deltas(tag: str, d: Dict[str, Any], meta: Dict[str, Any]):
        torch.save({"deltas": d, "meta": meta}, os.path.join(args.out_dir, f"deltas_{tag}.pt"))

    def _km(d, ref_tag: str) -> Dict[str, Any]:
        """Bisect alpha so max over domains of KL_arm/KL_ref is within [1-rtol, 1+rtol] (binding domain within 5%)."""
        tgt = out["results"][ref_tag]["match_kl"]
        trace = []

        def f(a_):
            m = materialize(m_init, cfg0, d, a_).to(dev)
            k = PE.km_kl(m, ref_match)
            r = max(k["code"] / max(tgt["code"], 1e-12), k["prose"] / max(tgt["prose"], 1e-12))
            trace.append((round(a_, 6), k["code"], k["prose"], r))
            return m, r, k
        hi = 1.0
        m_hi, r_hi, k_hi = f(hi)
        while r_hi < 1.0 and hi < 8.0:
            del m_hi
            hi = min(hi * 2.0, 8.0)
            m_hi, r_hi, k_hi = f(hi)
        best = (hi, r_hi, k_hi, m_hi)
        lo = 0.0
        for _ in range(12):
            if abs(best[1] - 1.0) <= 0.05 or r_hi < 1.0:
                break
            mid = 0.5 * (lo + hi)
            m_mid, r_mid, k_mid = f(mid)
            if abs(r_mid - 1.0) < abs(best[1] - 1.0):
                old = best[3]
                best = (mid, r_mid, k_mid, m_mid)
                del old
            else:
                del m_mid
            if r_mid < 1.0:
                lo = mid
            else:
                hi = mid
        return {"alpha": best[0], "ratio_max": best[1], "kl": best[2], "model": best[3], "within_tol": bool(abs(best[1] - 1.0) <= 0.05),
                "rel_err_code": best[2]["code"] / max(tgt["code"], 1e-12) - 1.0,
                "rel_err_prose": best[2]["prose"] / max(tgt["prose"], 1e-12) - 1.0, "trace": trace}

    def _stats_vs(tag: str, ref: str = "A") -> Dict[str, Any]:
        rs, r0 = caches[tag], caches[ref]
        st: Dict[str, Any] = {}
        for metric in ("first_top1", "exact"):
            a3, b3 = rs[PRIMARY_SHIFT][metric], r0[PRIMARY_SHIFT][metric]
            mc = H.mcnemar_exact(a3, b3)
            pb = H.paired_bootstrap_diff(a3, b3, n_boot=5000)
            pool_a = np.concatenate([rs[s][metric] for s in (7, 9)])
            pool_b = np.concatenate([r0[s][metric] for s in (7, 9)])
            pp = H.paired_bootstrap_diff(pool_a, pool_b, n_boot=5000)
            st[metric] = {"p3_diff": pb["diff"], "p3_ci": [pb["ci_lo"], pb["ci_hi"]], "p3_mcnemar": mc,
                          "pooled79_diff": pp["diff"], "pooled79_ci": [pp["ci_lo"], pp["ci_hi"]],
                          "p3_by_shift": {str(s): float(rs[s][metric].mean() - r0[s][metric].mean()) for s in (3, 7, 9)}}
        met = out["results"][tag]
        fm = st["first_top1"]
        st["GO"] = bool(fm["p3_diff"] >= 0.08 and fm["p3_mcnemar"]["p_two_sided"] < 0.01 and met["code_kl"] <= 0.02
                        and met["prose_kl"] <= 0.02 and fm["pooled79_diff"] > 0)
        return st

    def _arm(tag: str, prob, run_info: Dict[str, Any], healed: bool, row: str, ref_tag: Optional[str]) -> Dict[str, Any]:
        d = prob_deltas(prob)
        folded = prob.materialize_folded_model(dtype=next(m_init.parameters()).dtype).to(dev)
        meta = {"row": row, "healed": healed, "gn": {k: v for k, v in run_info.items() if k != "history"}}
        _save_deltas(tag, d, meta)
        extra = {"compile": meta["gn"], "history": run_info["history"]}
        if healed:
            extra["seam_bf16"] = seam_bf16_survival(folded, m_init, cfg0, d)
        met = _eval_all(tag, folded, donor_am, extra=extra)
        ck = os.path.join(args.out_dir, f"ckpt_{tag.lower()}")
        if healed:
            out["results"][tag]["verify"] = verify_healed_deployment(folded, mR, tok, ck, allow_keys)
        else:
            out["results"][tag]["verify"] = PD.verify_quiet_lane_deployment(folded, mR, tok, ck)
        print(f"  [verify {tag}] all_pass={out['results'][tag]['verify']['all_pass']}", flush=True)
        if not args.keep_ckpt and os.path.isdir(ck):
            shutil.rmtree(ck)
        _dump()
        if ref_tag is not None:
            km = _km(d, ref_tag)
            print(f"  [km {tag}] alpha={km['alpha']:.4f} ratio={km['ratio_max']:.4f} code={km['kl']['code']:.6f} "
                  f"prose={km['kl']['prose']:.6f} within_tol={km['within_tol']}", flush=True)
            mtag = f"{tag}-KLM"
            _eval_all(mtag, km["model"], donor_am, extra={"km_alpha": km["alpha"], "km_ratio_max": km["ratio_max"],
                                                           "km_within_tol": km["within_tol"], "km_rel_err_code": km["rel_err_code"],
                                                           "km_rel_err_prose": km["rel_err_prose"], "km_trace": km["trace"]})
            out["stats"][f"{tag}_vs_{ref_tag}_unmatched"] = _stats_vs(tag, ref_tag)
            out["stats"][f"{mtag}_vs_{ref_tag}"] = _stats_vs(mtag, ref_tag)
            del km
            _dump()
        return {"deltas": d, "folded": folded}

    def _mechanism(tag: str, d):
        """Stock / lane alone / seam alone / both, from the same healed deltas (unmatched alpha=1)."""
        rec = {}
        for name, lane_on, seam_on in (("lane_only", True, False), ("seam_only", False, True), ("both", True, True)):
            m = materialize(m_init, cfg0, d, 1.0, lane=lane_on, seam=seam_on).to(dev)
            r = _eval_all(f"{tag}:{name}", m, donor_am, sets=[3, 7, 9], gen=False, kl=False, store=False)
            rec[name] = {s: r["shifts"][s]["first_top1"] for s in r["shifts"]}
            del m
        rec["stock"] = {str(s): out["results"]["STOCK"]["shifts"][str(s)]["first_top1"] for s in (3, 7, 9)}
        rec["joint_beats_both_components_on_p3"] = bool(rec["both"]["3"] > max(rec["lane_only"]["3"], rec["seam_only"]["3"]))
        out["results"][tag]["mechanism"] = rec
        _dump()

    # ------------------------------------------------------------------ rows
    for row in ("narrow", "diverse"):
        print(f"\n=== ROW {row.upper()}: {n_prefix}-step lane-only prefix ===", flush=True)
        prob = _new_problem(row)
        pre = gn_run(prob, cfg, prefix_subsets, cfg.tau_init, tag=f"{row}-prefix")
        prefix_snap = prob.snapshot()
        tau_fork = pre["tau"]
        prefix_model = prob.materialize_folded_model(dtype=next(m_init.parameters()).dtype)
        out["results"][f"PREFIX-{row}"] = {"sec": pre["sec"], "matvecs": pre["matvecs"], "tau_fork": tau_fork,
                                           "accepted": sum(h["accepted"] for h in pre["history"]), "history": pre["history"]}
        _save_deltas(f"PREFIX-{row}", prob_deltas(prob), {"row": row})
        _dump()

        # lane-only branch (A / C)
        lane_tag = "A" if row == "narrow" else "C"
        br = gn_run(prob, cfg, branch_subsets, tau_fork, tag=f"{lane_tag}-lane")
        br["sec_total"] = round(pre["sec"] + br["sec"], 1)
        res_lane = _arm(lane_tag, prob, br, healed=False, row=row, ref_tag=None if lane_tag == "A" else "A")
        del prob
        PE._free(dev)

        if lane_tag == "A":
            # ---------------- forward-only baseline diagnostics on A
            print("\n--- Baseline diagnostics on A (forward only) ---", flush=True)
            rA, rS = caches["A"], caches["STOCK"]
            diag = {"seen_unseen_demo_acc": {str(s): out["results"]["A"]["shifts"][str(s)] for s in SEEN_SHIFTS},
                    "wrong_answer_classes_p3": wrong_answer_classes(rA[3], rS[3], eval_sets[3], lids),
                    "wrong_answer_classes_p3_stock": wrong_answer_classes(rS[3], None, eval_sets[3], lids),
                    "dla_p3": lane_dla(res_lane["folded"], cfg0, tok, eval_sets[3], band, lids, rA[3], rS[3])}
            ws = {}
            for a_ in [float(x) for x in args.write_scales.split(",")]:
                m = scale_lane_writes(res_lane["folded"], cfg0, band, a_)
                r = _eval_all(f"A-write-x{a_:g}", m, donor_am, sets=[3, 2, 4], gen=False, kl=True, store=False)
                ws[f"{a_:g}"] = {"p3_first_top1": r["shifts"]["3"]["first_top1"], "p2": r["shifts"]["2"]["first_top1"],
                                 "p4": r["shifts"]["4"]["first_top1"], "code_kl": r["code_kl"], "prose_kl": r["prose_kl"]}
                del m
            diag["write_scaling"] = ws
            base = ws.get("1", {}).get("p3_first_top1", out["results"]["A"]["shifts"]["3"]["first_top1"])
            ok = [v["p3_first_top1"] - base for k, v in ws.items() if v["code_kl"] <= 0.02 and v["prose_kl"] <= 0.02]
            diag["ceiling_signature_write_scaling_gain_ge_10pp"] = bool(ok and max(ok) >= 0.10)
            out["diagnostics_A"] = diag
            print(f"  [diag A] wrong={diag['wrong_answer_classes_p3']} | dla={diag['dla_p3']} | write={ws}", flush=True)
            _dump()
        del res_lane
        PE._free(dev)

        # healed branch (B / D): fresh problem with seam, prefix lane deltas restored (anchored at original init)
        heal_tag = "B" if row == "narrow" else "D"
        seam_V = _seam_basis(prefix_model, row)
        del prefix_model
        prob = _new_problem(row, seam_V=seam_V)
        n_lane = len(prefix_snap)
        with torch.no_grad():
            for i in range(n_lane):
                prob.params[i].copy_(prefix_snap[i].to(prob.params[i].device))
        br = gn_run(prob, cfg, branch_subsets, tau_fork, tag=f"{heal_tag}-seam")
        br["sec_total"] = round(pre["sec"] + br["sec"], 1)
        res_heal = _arm(heal_tag, prob, br, healed=True, row=row, ref_tag="A")
        del prob
        PE._free(dev)
        _mechanism(heal_tag, res_heal["deltas"])
        del res_heal, prefix_snap
        PE._free(dev)

    # ------------------------------------------------------------------ factor read-outs
    def _p3(tag):
        return out["results"][tag]["shifts"]["3"]["first_top1"] if tag in out["results"] else float("nan")
    fac = {}
    for sfx in ("", "-KLM"):
        Bt, Ct, Dt = f"B{sfx}", f"C{sfx}", f"D{sfx}"
        fac[f"matched{sfx or '_none'}"] = {"coverage_C_minus_A": _p3(Ct) - _p3("A"), "healing_B_minus_A": _p3(Bt) - _p3("A"),
                                           "healing_D_minus_C": _p3(Dt) - _p3(Ct),
                                           "interaction": (_p3(Dt) - _p3(Ct)) - (_p3(Bt) - _p3("A"))}
    out["factors_p3_first_top1"] = fac
    out["go_summary"] = {k: v.get("GO") for k, v in out["stats"].items()}
    _dump()
    print(f"\n[factors] {json.dumps(fac)}\n[GO] {out['go_summary']}", flush=True)
    print(f"PHASE F1 DONE in {time.time() - t_all:.0f}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
