#!/usr/bin/env python3
"""phaseF2_optimizer_comparator.py — Phase F Exp F2: fair 3-way optimizer comparator (discovery only).

Question: at the SAME parameter budget, prompts, objective, effective ridge, GPU-seconds and Code/Prose KL, does the
deterministic GN v2 solver beat an ordinary external optimizer, and is the quiet-lane parameterisation better than a
stock-shape LoRA?

Arms (all on Qwen3-0.6B <- Qwen3-1.7B, layers L8..L19, HOP2 attention-routing objective):
  (a) F2-GN              GN v2 on the +256 MLP quiet lane (gate/up rows + down cols), 12*3*256*1024 = 9,437,184 scalars.
                         Same recipe as phaseE_stacking PE-HOP2-MLP-GNv2 (alternating, GN8, gamma=0.05, tau0=0.1, lam=2).
  (b) F2-ADAMW-LANE-*    full-batch AdamW on the IDENTICAL lane (same masked-SVD init, same QuietLaneProblem objective),
                         lr grid (default 1e-4,1e-3,1e-2), weight_decay=0 (ridge is explicit in the loss).
  (c) F2-LORA64-*        stock-shape rank-64 LoRA on gate/up/down in L8..L19, 12*3*64*(1024+3072) = 9,437,184 scalars,
                         B=0 init, scale 1, ridge 0.5*gamma*||BA||_F^2, same AdamW + lr grid, 3 seeds at the selected lr,
                         merged into a vanilla stock-shape checkpoint before scoring.
  (hook) f1_caesar       placeholder for the Phase F Exp F1 Caesar recipe arm (see `run_arm_f1_caesar_recipe`).

Matching
  * Objective: routing KL to the donor on BRIDGE7 + lam_ret=2 forward-KL retention on the same retention batches
    (code_fit[:16], prose_fit[:16], 16 one-hop guards seed 74002), 64 HOP2 calibration prompts seed 74001.
    The baselines call the GN code path (`QuietLaneProblem.eval_loss_and_grad`); the init losses of all three arms are
    compared in `checks.objective_init_losses` (all three are the stock function at init).
  * Ridge: 0.5*0.05*||dW||_F^2 on the effective weight change in every arm (lane: delta from init; LoRA: B A).
  * Compute: each baseline candidate gets the GN arm's measured wall-clock seconds (device-synchronised, problem
    construction and folded-BF16 checks billed) x --budget-mult. Equal-data-pass view: a snapshot at the step count equal
    to GN's full-batch passes (matvecs + gradient + line-search loss evaluations) is also scored for the selected lr.
  * KL: each baseline's delta is alpha-bisected (merged weights = init + alpha * dW) so that
    max_d KL_d / KL_d(GN) = 1 +/- 5% on the fit-disjoint MATCH split (d in {code, prose}); i.e. no domain exceeds GN's
    by more than 5% and the binding one is within 5%. Raw (alpha=1) rows are scored too. Held-out Code/Prose KL is
    reported on code_test/prose_test.
  * Selection: lr (and nothing else) is chosen per method by KL-matched VALIDATION Both (seeds 89201-89203);
    the test set (seeds 89101-89103) is never used for selection. All candidates are scored on test for transparency.

Scoring: fresh HOP2 discovery pairs, n=--n-eval (default 1024) per endpoint: 10KV, Flip, Both (paired), 9KV_5s, 1Hop.
Seeds are disjoint from 74001/74002/80001-3/84001-3/88001 and the sealed 90001-90006 (asserted; sealed_suite_v1 CLOSED).
Item-level predictions are saved for every row; paired bootstrap + exact McNemar of GN vs every baseline row.

Persistence: deltas (`deltas/<tag>.pt`), predictions (`preds/<row>.json`) and the results JSON are written after every
arm/candidate. `--resume` skips finished candidates (GN's budget/KL target are restored from the JSON).

AdamW / LoRA code lives in experiments/baselines/ and is never imported by platonicswap/ (asserted at startup).

A100 command (from the repo root):
  python experiments/phaseF2_optimizer_comparator.py --local-only --out-dir phaseF2_out
CPU smoke:
  python experiments/phaseF2_optimizer_comparator.py --local-only --smoke --device cpu --out-dir /tmp/phaseF2_smoke
"""
from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import math
import os
import re
import resource
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments.phaseD_solver_discovery import BRIDGE7, load_source_tracked_qt0_splits  # noqa: E402
from experiments.baselines import adamw_lane as AL  # noqa: E402
from experiments.baselines import lora_rank64 as LR  # noqa: E402

LANE_LAYERS: Tuple[int, ...] = tuple(range(8, 20))
EXPECTED_BUDGET = 9_437_184
TEST_SEEDS = (89101, 89102, 89103)       # (10KV+Flip, 9KV_5s, 1Hop) — fresh discovery seeds, final scoring only
VAL_SEEDS = (89201, 89202, 89203)        # lr selection only
CAL_SEED, GUARD_SEED = 74001, 74002
FORBIDDEN_SEEDS = {74001, 74002, 80001, 80002, 80003, 84001, 84002, 84003, 88001} | set(range(90001, 90007))
HOP_SPLITS = ["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"]
METRIC_OF = {"HOP2_10KV_SEALED": "10KV", "HOP2_EDGE_FLIP_SEALED": "Flip", "HOP2_PAIRED_BOTH": "Both",
             "HOP2_9KV_5s_SEALED": "9KV_5s", "HOP1_RETENTION_SEALED": "1Hop"}
_LONG = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


# ================================================================================================ small utils
def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, torch.dtype):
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


def check_no_baseline_imports() -> List[str]:
    """platonicswap/ must never import the AdamW / LoRA baselines."""
    bad = []
    for f in sorted(glob.glob(os.path.join(REPO_ROOT, "platonicswap", "*.py"))):
        with open(f, "r", encoding="utf-8") as fh:
            src = fh.read()
        if re.search(r"^\s*(from|import)\s+[\w.]*(baselines|adamw_lane|lora_rank64)", src, flags=re.M) or \
                re.search(r"import_module\([^)]*(baselines|adamw_lane|lora_rank64)", src):
            bad.append(os.path.relpath(f, REPO_ROOT))
    return bad


def make_disc_hop(n: int, seeds: Sequence[int], tag: str) -> Dict[str, Any]:
    s10, s9, s1 = seeds
    for s in seeds:
        assert s not in FORBIDDEN_SEEDS and s not in set(H.SEALED_SEEDS.values()), f"forbidden seed {s}"
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(n, 10, 2, s10)
    p9, t9, v9, _, _ = H.make_hop2_sealed(n, 9, 5, s9)
    p1, t1, v1, _, _ = H.make_hop2_sealed(n, 10, 2, s1, one_hop=True)
    return {
        "HOP2_10KV_SEALED": H._hop_items(f"{tag}10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items(f"{tag}F", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items(f"{tag}9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items(f"{tag}1", p1, t1, v1),
    }


@torch.no_grad()
def fold_lane(m_init, deltas: Dict[str, torch.Tensor], alpha: float = 1.0):
    """m_init + alpha * compact MLP-lane deltas (FP32 add, cast back) — alpha=1 is bit-identical to the GN v2 fold."""
    out = copy.deepcopy(m_init)
    for name, d in deltas.items():
        lpart, kind, blk = name.split(".")
        if kind != "mlp":
            raise ValueError(f"F2 lane arms are MLP-only, got {name}")
        lin = getattr(out.model.layers[int(lpart[1:])].mlp, _LONG[blk])
        w = lin.weight.float()
        dd = d.to(device=w.device, dtype=torch.float32)
        if blk in ("gate", "up"):
            w[w.shape[0] - dd.shape[0]:].add_(dd, alpha=float(alpha))
        else:
            w[:, w.shape[1] - dd.shape[1]:].add_(dd, alpha=float(alpha))
        lin.weight.copy_(w.to(lin.weight.dtype))
    for p in out.parameters():
        p.requires_grad_(False)
    return out.eval()


@torch.no_grad()
def max_weight_diff(a, b) -> float:
    sa, sb = a.state_dict(), b.state_dict()
    return max(float((sa[k].float() - sb[k].float().to(sa[k].device)).abs().max().item()) for k in sa)


# ================================================================================================ task spec (+ F1 hook)
@dataclass
class TaskSpec:
    name: str
    gn_cfg: Any
    target_groups: List[Tuple[int, int]]
    att_batches: List[Any]
    logit_batches: List[Any]
    ret_batches: List[Any]
    teacher_raw: Optional[List[Dict[int, torch.Tensor]]]
    val_suite: Dict[str, Any]
    test_suite: Dict[str, Any]
    primary: str = "Both"
    info: Dict[str, Any] = field(default_factory=dict)

    def teacher_copy(self):
        """Fresh per-arm container (QuietLaneProblem normalises the cache in place); tensors are the same raw FP16 cache."""
        return None if self.teacher_raw is None else [dict(d) for d in self.teacher_raw]


def build_task_hop2(ctx: "Ctx") -> TaskSpec:
    a, tok, mR, mD = ctx.args, ctx.tok, ctx.mR, ctx.mD
    tok.padding_side = "left"
    p_cal, _, _, _, _ = H.make_hop2_sealed(a.n_cal, 10, 2, CAL_SEED)
    p_g, _, _, _, _ = H.make_hop2_sealed(a.n_guard, 10, 2, GUARD_SEED, one_hop=True)
    cal_b = GN.make_batches(tok(p_cal, return_tensors="pt", padding=True), a.train_bs)
    hg_b = GN.make_batches(tok(p_g, return_tensors="pt", padding=True), a.train_bs)
    # forward_kl needs only the stock log-probs (lp_ref); donor/raw-logit caches would not change the objective.
    ret = ctx.ret_code_prose + RO.prepare_retention_group_batches(mR, hg_b, group_names=["1hop_guard"] * len(hg_b),
                                                                  mD=None, need_donor=False, need_raw_logits=False)
    by_l: Dict[int, List[int]] = {}
    for l, g in BRIDGE7:
        by_l.setdefault(l, []).append(g)
    teacher_raw = GN._teacher_cache(mD, cal_b, by_l, {}, None)
    val = make_disc_hop(a.n_val, VAL_SEEDS, "F2V")
    test = make_disc_hop(a.n_eval, TEST_SEEDS, "F2T")
    fit_prompts = set(p_cal) | set(p_g)
    val_prompts = {x["prompt"] for k in HOP_SPLITS for x in val[k]}
    overlap = {
        "test_vs_fit_prompts": sum(it["prompt"] in fit_prompts for k in HOP_SPLITS for it in test[k]),
        "val_vs_fit_prompts": sum(it["prompt"] in fit_prompts for k in HOP_SPLITS for it in val[k]),
        "test_vs_val_prompts": sum(it["prompt"] in val_prompts for k in HOP_SPLITS for it in test[k]),
    }
    assert overlap["test_vs_fit_prompts"] == 0 and overlap["test_vs_val_prompts"] == 0, overlap
    cfg = QGN.QuietLaneGNConfig(active_layers=LANE_LAYERS, edit_head_lane=False, edit_mlp_lane=True, objective="attention",
                                retention_mode="forward_kl", schedule="alternating", gn_steps=a.gn_steps,
                                gamma_ridge=0.05, tau_init=0.10, lam_ret=2.0,
                                max_cg_iters=a.max_cg_iters, n_diag_probes=a.n_diag_probes)
    return TaskSpec(name="hop2", gn_cfg=cfg, target_groups=list(BRIDGE7), att_batches=cal_b, logit_batches=[],
                    ret_batches=ret, teacher_raw=teacher_raw, val_suite=val, test_suite=test,
                    info={"cal_seed": CAL_SEED, "n_cal": len(p_cal), "guard_seed": GUARD_SEED, "n_guard": len(p_g),
                          "val_seeds": VAL_SEEDS, "test_seeds": TEST_SEEDS, "n_val": a.n_val, "n_eval": a.n_eval,
                          "target_groups": [list(x) for x in BRIDGE7], "ret_groups": [gb.group_name for gb in ret],
                          "ret_weights": [gb.weight for gb in ret], "prompt_overlap": overlap})


def build_task_caesar_f1(ctx: "Ctx") -> TaskSpec:
    """HOOK (Phase F Exp F1). Build the F1 Caesar calibration (diverse shifts, L20..L27, donor_logit_kl objective) and a
    Caesar scorer, returning a TaskSpec whose gn_cfg/logit_batches/ret_batches feed all arms unchanged. LoRAProblem
    already supports objective='donor_logit_kl'; a head lane would need q/k/v/o LoRA targets (rank ~154 for +2KV)."""
    raise NotImplementedError("caesar_f1 task: add once the F1 Caesar recipe is frozen (see docstring)")


TASK_BUILDERS: Dict[str, Callable[["Ctx"], TaskSpec]] = {"hop2": build_task_hop2, "caesar_f1": build_task_caesar_f1}


# ================================================================================================ context / scoring
class Ctx:
    def __init__(self, args):
        self.args = args
        self.dev: torch.device = None  # type: ignore[assignment]
        self.rec: Dict[str, Any] = {}
        self.t_all = time.time()
        self.budget_s: Optional[float] = None
        self.gn_passes: Optional[int] = None
        self.km_target: Optional[Dict[str, float]] = None
        self.out_json = os.path.join(args.out_dir, "phaseF2_optimizer_comparator.json")
        self.delta_dir = os.path.join(args.out_dir, "deltas")
        self.pred_dir = os.path.join(args.out_dir, "preds")

    def save(self) -> None:
        self.rec["total_sec"] = round(time.time() - self.t_all, 1)
        tmp = self.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_jsonable(self.rec), f, indent=2)
        os.replace(tmp, self.out_json)

    # ---------------------------------------------------------------- match-split KL (stock reference on the fly)
    @torch.no_grad()
    def match_kl(self, mod) -> Dict[str, float]:
        dev = next(mod.parameters()).device
        res = {}
        for g, batches in self.match_batches.items():
            num, den = 0.0, 0
            for ids, am in batches:
                ids_d, am_d = ids.to(dev), am.to(dev)
                lp = F.log_softmax(mod(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
                lr = F.log_softmax(self.mR(ids_d.to(self.dev), attention_mask=am_d.to(self.dev),
                                           use_cache=False).logits[:, :-1, :].float(), dim=-1).to(dev)
                vm = am_d[:, :-1].bool() & am_d[:, 1:].bool()
                kl = (lr.exp() * (lr - lp)).sum(-1)[vm]
                num += float(kl.sum().item())
                den += int(kl.numel())
                del lp, lr
            res[g] = num / max(den, 1)
        return res

    def kl_match(self, fold_fn: Callable[[float], Any], target: Dict[str, float]) -> Dict[str, Any]:
        """Bisect alpha so that max_d KL_d(alpha)/target_d = 1 +/- tol (assumed non-decreasing in alpha; logged)."""
        tol, a_max, iters = self.args.km_tol, self.args.km_alpha_max, self.args.km_iters
        trace: List[Dict[str, Any]] = []
        best: Dict[str, Any] = {}

        def ev(a: float) -> float:
            m = fold_fn(a).to(self.dev)
            k = self.match_kl(m)
            del m
            _free()
            r = max(k[g] / max(target[g], 1e-12) for g in target)
            trace.append({"alpha": a, "ratio": r, **{f"kl_{g}": v for g, v in k.items()}})
            if not best or abs(r - 1.0) < abs(best["ratio"] - 1.0):
                best.update(alpha=a, ratio=r, kl=k)
            return r

        def done(r: float) -> bool:
            return abs(r - 1.0) <= tol

        r = ev(1.0)
        reason = "alpha1"
        if not done(r):
            if r > 1.0:
                lo, hi = 0.0, 1.0
            else:
                lo, hi = 1.0, 1.0
                while r < 1.0 and hi < a_max and not done(r):
                    lo, hi = hi, min(2.0 * hi, a_max)
                    r = ev(hi)
                reason = "expand"
            if not done(r) and r >= 1.0:
                for _ in range(iters):
                    mid = 0.5 * (lo + hi)
                    r = ev(mid)
                    if done(r):
                        break
                    lo, hi = (mid, hi) if r < 1.0 else (lo, mid)
                reason = "bisect"
        matched = done(best["ratio"])
        rel = {g: best["kl"][g] / max(target[g], 1e-12) - 1.0 for g in target}
        return {"alpha": best["alpha"], "ratio": best["ratio"], "kl": best["kl"], "target": target, "matched": matched,
                "rel_err_by_domain": rel, "all_domains_within_tol": all(abs(v) <= tol for v in rel.values()),
                "reason": reason if matched else ("unreachable_below_target" if best["ratio"] < 1.0 else "not_converged"),
                "trace": trace}

    # ---------------------------------------------------------------- one scored row
    def hop_eval(self, mod, suite) -> Tuple[Dict[str, float], Dict[str, List[int]]]:
        P = H.evaluate_arm(mod, self.tok, suite, ref_mod=None, bs=self.args.eval_bs, splits=HOP_SPLITS)
        met = {METRIC_OF[k]: float(np.mean(P[k]["correct"])) for k in METRIC_OF}
        preds = {METRIC_OF[k]: np.asarray(P[k]["correct"]).astype(int).tolist() for k in METRIC_OF}
        return met, preds

    def score_row(self, row: str, mod, extra: Optional[Dict[str, Any]] = None, retention: bool = True) -> Dict[str, Any]:
        t0 = time.time()
        mod = mod.to(self.dev).eval()
        te, te_p = self.hop_eval(mod, self.task.test_suite)
        va, va_p = self.hop_eval(mod, self.task.val_suite)
        met: Dict[str, Any] = {"test": te, "val": va}
        if retention:
            rc = H.eval_retention_pair(mod, self.mR, self.tok, self.splits["code_test"][:self.args.n_ret_test], bs=max(1, self.args.eval_bs // 2))
            rp = H.eval_retention_pair(mod, self.mR, self.tok, self.splits["prose_test"][:self.args.n_ret_test], bs=max(1, self.args.eval_bs // 2))
            met.update({"code_kl": rc["kl_mean"], "code_p99": rc["kl_p99"], "code_ppl": rc["ppl_ratio"],
                        "prose_kl": rp["kl_mean"], "prose_p99": rp["kl_p99"], "prose_ppl": rp["ppl_ratio"],
                        "match_kl": self.match_kl(mod)})
        met["eval_sec"] = round(time.time() - t0, 1)
        if extra:
            met.update(extra)
        with open(os.path.join(self.pred_dir, f"{row}.json"), "w") as f:
            json.dump({"row": row, "test": te_p, "val": va_p, "test_seeds": TEST_SEEDS, "val_seeds": VAL_SEEDS}, f)
        self.rec["rows"][row] = met
        self.save()
        kl_s = (f" | CodeKL={met['code_kl']:.4f} ProseKL={met['prose_kl']:.4f} matchKL(c/p)="
                f"{met['match_kl']['code']:.4f}/{met['match_kl']['prose']:.4f}") if retention else ""
        print(f"  [{row:34s}] test: 10KV={te['10KV']:.3f} Flip={te['Flip']:.3f} Both={te['Both']:.3f} "
              f"9KV_5s={te['9KV_5s']:.3f} 1Hop={te['1Hop']:.3f} | val Both={va['Both']:.3f}{kl_s} ({met['eval_sec']}s)", flush=True)
        return met

    # ---------------------------------------------------------------- candidate pipeline shared by every arm
    def finish_candidate(self, method: str, tag: str, fold_fn: Callable[[float], Any], train: Dict[str, Any],
                         payload: Dict[str, Any], grid: bool = True, km: bool = True) -> Dict[str, Any]:
        torch.save(payload, os.path.join(self.delta_dir, f"{tag}.pt"))
        cand: Dict[str, Any] = {"method": method, "grid": grid, "train": train, "done": False}
        self.rec["candidates"][tag] = cand
        self.save()
        m1 = fold_fn(1.0)
        self.score_row(f"{tag}@a1", m1, extra={"alpha": 1.0})
        del m1
        _free()
        cand["row_raw"] = f"{tag}@a1"
        if km and self.km_target is not None:
            kmr = self.kl_match(fold_fn, self.km_target)
            cand["kl_match"] = kmr
            if kmr["alpha"] == 1.0:
                cand["row_km"] = f"{tag}@a1"
            else:
                mk = fold_fn(kmr["alpha"])
                self.score_row(f"{tag}@km", mk, extra={"alpha": kmr["alpha"], "km_matched": kmr["matched"]})
                del mk
                _free()
                cand["row_km"] = f"{tag}@km"
            print(f"    [KL-match {tag}] alpha={kmr['alpha']:.4f} ratio={kmr['ratio']:.3f} matched={kmr['matched']} "
                  f"rel_err={ {g: round(v, 3) for g, v in kmr['rel_err_by_domain'].items()} }", flush=True)
        else:
            cand["row_km"] = f"{tag}@a1"
        cand["done"] = True
        self.save()
        return cand

    def select(self, method: str) -> Optional[str]:
        """lr selection on VALIDATION only: KL-matched val Both, then val 10KV, then lower match KL."""
        cands = [(t, c) for t, c in self.rec["candidates"].items() if c["method"] == method and c.get("grid") and c.get("done")]
        if not cands:
            return None

        def key(tc):
            r = self.rec["rows"][tc[1]["row_km"]]
            return (r["val"]["Both"], r["val"]["10KV"], -max(r["match_kl"].values()))
        best = max(cands, key=key)[0]
        self.rec["selection"][method] = {"tag": best, "rule": "max KL-matched val Both, tie: val 10KV, lower match KL",
                                         "lr": self.rec["candidates"][best]["train"].get("lr")}
        self.save()
        return best


# ================================================================================================ arms
def arm_gn(ctx: Ctx) -> None:
    a, task, dev = ctx.args, ctx.task, ctx.dev
    tag = "F2-GN"
    if ctx.rec["candidates"].get(tag, {}).get("done"):
        g = ctx.rec["gn"]
        ctx.budget_s, ctx.km_target = g["budget_s"], g["match_kl_target"]
        ctx.gn_passes = int(a.eqpass_steps) if a.eqpass_steps else g["full_batch_passes"]
        print(f"[resume] {tag} done: budget {ctx.budget_s:.0f}s, passes {ctx.gn_passes}", flush=True)
        return
    print(f"\n--- {tag}: GN v2 on the +{a.add_mlp} MLP lane (L8..L19) ---", flush=True)
    _reset_peak(dev)
    AL.sync(dev)
    t0 = time.time()
    res = QGN.compile_quiet_lane_gn_v2(ctx.m_init, ctx.mR, ctx.mD, task.att_batches, task.ret_batches, task.target_groups,
                                       task.gn_cfg, logit_batches=task.logit_batches or None,
                                       teacher_att_cache=task.teacher_copy())
    AL.sync(dev)
    gn_sec = time.time() - t0
    mem = _peak_mem(dev)
    n_grad = len(res.history)
    n_loss = sum(1 for h in res.history for t in h["trials"] if "loss1" in t)
    n_fold = 1 + sum(1 for h in res.history for t in h["trials"] if "folded_loss" in t)
    passes = int(res.total_matvecs + n_grad + n_loss)
    deltas = {k: v.detach().cpu().clone() for k, v in res.fp32_deltas.items()}
    n_par = int(sum(v.numel() for v in deltas.values()))
    assert n_par == EXPECTED_BUDGET, f"GN lane has {n_par} scalars, expected {EXPECTED_BUDGET}"
    m_ref = res.model
    m_chk = fold_lane(ctx.m_init, deltas, 1.0)
    fold_diff = max_weight_diff(m_chk, m_ref)
    del m_chk
    target = ctx.match_kl(m_ref)
    history, total_matvecs, gn_cfg_rec = res.history, int(res.total_matvecs), res.config
    del res
    _free()
    ctx.budget_s = gn_sec * a.budget_mult
    ctx.gn_passes = int(a.eqpass_steps) if a.eqpass_steps else passes
    ctx.km_target = target
    steps_log = [{"step": h["step"], "subset": h["subset"], "accepted": h["accepted"], "loss0": h["loss0"],
                  "task0": h["task0"], "ret0": h["ret0"],
                  "cg": [t.get("cg", {}).get("iters") for t in h["trials"]],
                  "acc": [(t.get("tau"), t.get("alpha"), t.get("rho"), t.get("loss1")) for t in h["trials"]
                          if t.get("status") == "accepted"]} for h in history]
    ctx.rec["checks"]["objective_init_losses"]["F2-GN"] = history[0]["loss0"] if history else None
    ctx.rec["gn"] = {"wall_clock_s": round(gn_sec, 2), "budget_s": ctx.budget_s, "budget_mult": a.budget_mult,
                     "total_matvecs": total_matvecs, "full_batch_passes": passes, "n_grad_evals": n_grad,
                     "n_loss_evals": n_loss, "n_folded_evals": n_fold, "n_params": n_par, "match_kl_target": target,
                     "peak_mem": mem, "fold_alpha1_vs_gn_model_max_weight_diff": fold_diff, "config": gn_cfg_rec,
                     "steps": steps_log, "history_full": history}
    train = {"wall_clock_s": round(gn_sec, 2), "peak_mem": mem, "n_params": n_par, "full_batch_passes": passes,
             "total_matvecs": total_matvecs, "steps": len(history)}
    print(f"    [{tag}] {gn_sec:.0f}s, {total_matvecs} matvecs, {passes} full-batch passes, fold diff {fold_diff}, "
          f"match KL target {target} | mem {mem}", flush=True)
    ctx.finish_candidate("gn", tag, lambda al: fold_lane(ctx.m_init, deltas, al), train,
                         {"kind": "lane", "deltas": deltas}, grid=False, km=False)
    del m_ref
    _free()


def _run_adamw_candidate(ctx: Ctx, method: str, tag: str, lr: float, build: Callable[[], Any],
                         to_payload: Callable[[Any, Sequence[torch.Tensor]], Dict[str, Any]],
                         fold_from_payload: Callable[[Dict[str, Any]], Callable[[float], Any]],
                         budget_s: float, grid: bool, extra_train: Optional[Dict[str, Any]] = None) -> None:
    a, dev = ctx.args, ctx.dev
    if ctx.rec["candidates"].get(tag, {}).get("done"):
        print(f"[resume] {tag} done", flush=True)
        return
    print(f"\n--- {tag} (lr={lr:g}, budget {budget_s:.0f}s) ---", flush=True)
    _reset_peak(dev)
    AL.sync(dev)
    t0 = time.time()
    prob = build()
    n_par = int(sum(p.numel() for p in prob.params))
    assert n_par == EXPECTED_BUDGET, f"{tag}: {n_par} trainable scalars, expected {EXPECTED_BUDGET}"
    rc = AL.AdamWRunConfig(lr=lr, time_budget_s=budget_s, max_steps=a.max_steps, ckpt_every=a.ckpt_every,
                           pass_snapshot_steps=(ctx.gn_passes,) if ctx.gn_passes else (), log_every=a.log_every)
    r = AL.run_adamw(prob, rc, t_start=t0)
    mem = _peak_mem(dev)
    payload = to_payload(prob, r.best_snap)
    eq_payload = to_payload(prob, r.pass_snaps[ctx.gn_passes]) if ctx.gn_passes in r.pass_snaps else None
    init_loss = r.history[0]["loss_pre"] if r.history else None
    del prob
    _free()
    ctx.rec["checks"]["objective_init_losses"][tag] = init_loss
    if eq_payload is not None:
        torch.save(eq_payload, os.path.join(ctx.delta_dir, f"{tag}-EQPASS.pt"))
    train = {"lr": lr, "wall_clock_s": r.elapsed_s, "budget_s": budget_s, "steps": r.steps, "stop_reason": r.stop_reason,
             "best_step": r.best_step, "best_folded_loss": r.best_folded_loss, "ckpts": r.ckpts,
             "loss_curve": [round(h["loss_pre"], 6) for h in r.history], "peak_mem": mem, "n_params": n_par,
             "eqpass_step": ctx.gn_passes, "eqpass_reached": eq_payload is not None, **(extra_train or {})}
    print(f"    [{tag}] steps={r.steps} ({r.stop_reason}) {r.elapsed_s:.0f}s best folded {r.best_folded_loss:.4f}@{r.best_step} "
          f"init loss {init_loss} | mem {mem}", flush=True)
    ctx.finish_candidate(method, tag, fold_from_payload(payload), train, payload, grid=grid)


def _lane_hooks(ctx: Ctx):
    task = ctx.task

    def build():
        return AL.build_lane_problem(ctx.m_init, ctx.mR, ctx.mD, task.att_batches, task.ret_batches, task.target_groups,
                                     task.gn_cfg, teacher_att_cache=task.teacher_copy(),
                                     logit_batches=task.logit_batches or None)

    def to_payload(prob, snap):
        return {"kind": "lane", "deltas": AL.lane_deltas(prob, snap)}

    def fold_from_payload(pl):
        return lambda al: fold_lane(ctx.m_init, pl["deltas"], al)
    return build, to_payload, fold_from_payload


def _lora_hooks(ctx: Ctx, seed: int):
    task = ctx.task

    def build():
        return LR.LoRAProblem(ctx.mR, ctx.mD, task.att_batches, task.ret_batches, task.target_groups, task.gn_cfg,
                              rank=ctx.args.lora_rank, seed=seed, logit_batches=task.logit_batches or None,
                              teacher_att_cache=task.teacher_copy())

    def to_payload(prob, snap):
        return {"kind": "lora", "rank": prob.rank, "seed": prob.seed, "factors": prob.factors(snap)}

    def fold_from_payload(pl):
        return lambda al: LR.fold_lora(ctx.mR, pl["factors"], al)
    return build, to_payload, fold_from_payload


def _post_selection_rows(ctx: Ctx, method: str, best: str, hooks_for: Callable[[], Tuple]) -> None:
    """Equal-data-pass snapshot of the selected candidate (+ optional extended-budget run)."""
    a = ctx.args
    eq_tag = f"{best}-EQPASS"
    eq_path = os.path.join(ctx.delta_dir, f"{eq_tag}.pt")
    if os.path.isfile(eq_path) and not ctx.rec["candidates"].get(eq_tag, {}).get("done"):
        pl = torch.load(eq_path, map_location="cpu")
        _, _, fold_from_payload = hooks_for()
        ctx.finish_candidate(method, eq_tag, fold_from_payload(pl), {"view": "equal_full_batch_passes",
                             "steps": ctx.gn_passes, "lr": ctx.rec["candidates"][best]["train"]["lr"]}, pl, grid=False)
    elif not os.path.isfile(eq_path):
        ctx.rec["selection"][method]["eqpass_note"] = (f"selected run stopped at {ctx.rec['candidates'][best]['train']['steps']} "
                                                      f"steps < GN-equivalent {ctx.gn_passes} passes within matched seconds")
        ctx.save()
    if a.extra_budget_mult > 0:
        lr = ctx.rec["candidates"][best]["train"]["lr"]
        build, to_payload, fold_from_payload = hooks_for()
        _run_adamw_candidate(ctx, method, f"{best}-X{a.extra_budget_mult:g}", lr, build, to_payload, fold_from_payload,
                             ctx.budget_s * a.extra_budget_mult, grid=False, extra_train={"view": "extended_budget"})


def arm_adamw_lane(ctx: Ctx) -> None:
    build, to_payload, fold_from_payload = _lane_hooks(ctx)
    for lr in ctx.args.adamw_lrs:
        _run_adamw_candidate(ctx, "adamw_lane", f"F2-ADAMW-LANE-lr{lr:g}", lr, build, to_payload, fold_from_payload,
                             ctx.budget_s, grid=True)
    best = ctx.select("adamw_lane")
    print(f"[selection] adamw_lane -> {best}", flush=True)
    _post_selection_rows(ctx, "adamw_lane", best, lambda: _lane_hooks(ctx))


def arm_lora(ctx: Ctx) -> None:
    a = ctx.args
    for lr in a.lora_lrs:
        build, to_payload, fold_from_payload = _lora_hooks(ctx, 0)
        _run_adamw_candidate(ctx, "lora", f"F2-LORA{a.lora_rank}-lr{lr:g}-s0", lr, build, to_payload, fold_from_payload,
                             ctx.budget_s, grid=True, extra_train={"seed": 0})
    best = ctx.select("lora")
    print(f"[selection] lora -> {best}", flush=True)
    lr = ctx.rec["candidates"][best]["train"]["lr"]
    for s in range(1, a.lora_seeds):
        build, to_payload, fold_from_payload = _lora_hooks(ctx, s)
        _run_adamw_candidate(ctx, "lora_seed", f"F2-LORA{a.lora_rank}-lr{lr:g}-s{s}", lr, build, to_payload,
                             fold_from_payload, ctx.budget_s, grid=False, extra_train={"seed": s})
    _post_selection_rows(ctx, "lora", best, lambda: _lora_hooks(ctx, 0))


def run_arm_f1_caesar_recipe(ctx: Ctx) -> None:
    """HOOK (Phase F Exp F1): the F1 Caesar recipe as a 4th arm on the same TaskSpec.

    Contract for whoever fills this in: build the arm's problem from `ctx.task` (same gn_cfg objective, att/logit
    batches, ret_batches, teacher_copy()), give it `ctx.budget_s` seconds (device-synchronised wall clock), assert
    `EXPECTED_BUDGET` trainable scalars (or record the difference), then call
    `ctx.finish_candidate("f1_caesar", "F2-F1-CAESAR", fold_fn, train_info, payload)` where fold_fn(alpha) returns a
    merged vanilla Qwen3ForCausalLM; scoring, KL matching, persistence and the GN comparison are then automatic.
    """
    raise NotImplementedError("F1 Caesar recipe arm: to be added after Phase F Exp F1 lands")


ARM_RUNNERS: Dict[str, Callable[[Ctx], None]] = {"gn": arm_gn, "adamw_lane": arm_adamw_lane, "lora": arm_lora,
                                                 "f1_caesar": run_arm_f1_caesar_recipe}


# ================================================================================================ comparisons
def compare_rows(ctx: Ctx, ref_row: str, other_row: str, n_boot: int) -> Dict[str, Any]:
    with open(os.path.join(ctx.pred_dir, f"{ref_row}.json")) as f:
        A = json.load(f)["test"]
    with open(os.path.join(ctx.pred_dir, f"{other_row}.json")) as f:
        B = json.load(f)["test"]
    out: Dict[str, Any] = {}
    for m in ("Both", "10KV", "Flip", "9KV_5s", "1Hop"):
        a, b = np.asarray(A[m], bool), np.asarray(B[m], bool)
        d = H.paired_bootstrap_diff(a, b, n_boot=n_boot, seed=0)
        out[m] = {**d, "mcnemar": H.mcnemar_exact(a, b), "n": int(a.size)}
    d = out["Both"]
    if d["diff"] >= 0.03 and d["ci_lo"] > 0:
        v = "REF_SUPERIOR (>=3pp, paired 95% lower bound > 0)"
    elif d["diff"] <= -0.03 and d["ci_hi"] < 0:
        v = "OTHER_SUPERIOR (>=3pp, paired 95% lower bound > 0) -> retire the superiority claim"
    elif d["ci_lo"] > -0.03:
        v = "REF_NONINFERIOR (lower bound > -3pp)"
    else:
        v = "UNRESOLVED"
    out["verdict_both_3pp"] = v
    return out


def build_comparisons(ctx: Ctx) -> None:
    rows = ctx.rec["rows"]
    gn = ctx.rec["candidates"].get("F2-GN", {}).get("row_raw")
    if not gn or gn not in rows:
        return
    comps: Dict[str, Any] = {}
    targets = []
    for tag, c in ctx.rec["candidates"].items():
        if c.get("done") and c["method"] != "gn":
            targets.append((tag, c["row_km"]))
            if c["row_raw"] != c["row_km"]:
                targets.append((tag + "@a1", c["row_raw"]))
    for name, row in targets:
        comps[f"GN_vs_{name}"] = compare_rows(ctx, gn, row, ctx.args.n_boot)
    sel = ctx.rec["selection"]
    if "adamw_lane" in sel and "lora" in sel:
        la = ctx.rec["candidates"][sel["adamw_lane"]["tag"]]["row_km"]
        lo = ctx.rec["candidates"][sel["lora"]["tag"]]["row_km"]
        comps["ADAMW-LANE_vs_LORA (parameterisation, selected, KL-matched)"] = compare_rows(ctx, la, lo, ctx.args.n_boot)
    ctx.rec["comparisons"] = comps
    seeds = [c for t, c in ctx.rec["candidates"].items() if c["method"] in ("lora", "lora_seed") and c.get("done")
             and c["train"].get("lr") == sel.get("lora", {}).get("lr") and "view" not in c["train"]]
    if seeds:
        bs = [rows[c["row_km"]]["test"]["Both"] for c in seeds]
        ctx.rec["lora_seed_summary"] = {"n_seeds": len(bs), "test_Both_km": bs, "mean": float(np.mean(bs)),
                                        "sd": float(np.std(bs, ddof=1)) if len(bs) > 1 else 0.0}
    ctx.save()


def print_summary(ctx: Ctx) -> None:
    print("\n=== F2 SUMMARY (test, n=%d) ===" % ctx.args.n_eval, flush=True)
    print(f"{'row':38s} {'10KV':>6s} {'Flip':>6s} {'Both':>6s} {'9KV5s':>6s} {'1Hop':>6s} {'CodeKL':>8s} {'ProseKL':>8s} "
          f"{'train_s':>8s} {'steps':>6s}", flush=True)
    for tag, c in ctx.rec["candidates"].items():
        for row in sorted({c["row_raw"], c.get("row_km", c["row_raw"])}):
            r = ctx.rec["rows"].get(row)
            if not r:
                continue
            t = r["test"]
            print(f"{row:38s} {t['10KV']:6.3f} {t['Flip']:6.3f} {t['Both']:6.3f} {t['9KV_5s']:6.3f} {t['1Hop']:6.3f} "
                  f"{r.get('code_kl', float('nan')):8.4f} {r.get('prose_kl', float('nan')):8.4f} "
                  f"{c['train'].get('wall_clock_s', float('nan')):8.1f} {str(c['train'].get('steps', '-')):>6s}", flush=True)
    for k, v in ctx.rec.get("comparisons", {}).items():
        d = v["Both"]
        print(f"  {k}: dBoth={d['diff']:+.3f} [{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}] McNemar p={d['mcnemar']['p_two_sided']:.3g} "
              f"-> {v['verdict_both_3pp']}", flush=True)


# ================================================================================================ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="phaseF2_out")
    ap.add_argument("--task", default="hop2", choices=sorted(TASK_BUILDERS))
    ap.add_argument("--arms", default="gn,adamw_lane,lora", help=f"comma list from {sorted(ARM_RUNNERS)}; gn must run first")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--extra-prose-jsonl", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU wiring test (n-eval 8, 1 step, 8 cal prompts)")
    # data
    ap.add_argument("--n-eval", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--n-cal", type=int, default=64)
    ap.add_argument("--n-guard", type=int, default=16)
    ap.add_argument("--n-ret-fit", type=int, default=16, help="docs per domain in the retention objective (phaseE: 16)")
    ap.add_argument("--n-match", type=int, default=16, help="docs per domain in the KL-match split")
    ap.add_argument("--n-ret-test", type=int, default=32, help="docs per domain for held-out Code/Prose KL")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=32)
    # GN
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--gn-steps", type=int, default=8)
    ap.add_argument("--max-cg-iters", type=int, default=24)
    ap.add_argument("--n-diag-probes", type=int, default=4)
    # baselines
    ap.add_argument("--adamw-lrs", default="1e-4,1e-3,1e-2")
    ap.add_argument("--lora-lrs", default="1e-4,1e-3,1e-2")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-seeds", type=int, default=3, help="seed 0 for the lr grid, seeds 1.. at the selected lr")
    ap.add_argument("--budget-mult", type=float, default=1.0, help="baseline seconds per candidate = GN seconds x this")
    ap.add_argument("--extra-budget-mult", type=float, default=0.0, help=">0: one extra run at the selected lr with this x budget")
    ap.add_argument("--max-steps", type=int, default=1_000_000)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eqpass-steps", type=int, default=0, help="override the equal-data-pass step (default: GN's passes)")
    # KL match / stats
    ap.add_argument("--km-tol", type=float, default=0.05)
    ap.add_argument("--km-alpha-max", type=float, default=8.0)
    ap.add_argument("--km-iters", type=int, default=14)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--no-donor-row", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.n_eval, args.n_val, args.n_cal, args.n_guard = 8, 8, 8, 4
        args.n_ret_fit, args.n_match, args.n_ret_test, args.max_len = 2, 2, 4, 64
        args.train_bs, args.eval_bs = 4, 8
        args.gn_steps, args.max_cg_iters, args.n_diag_probes = 1, 2, 1
        args.adamw_lrs, args.lora_lrs, args.lora_seeds = "1e-3", "1e-3", 2
        args.max_steps, args.ckpt_every, args.log_every, args.n_boot = 1, 1, 1, 200
        args.km_iters, args.eqpass_steps = 3, 1
    args.adamw_lrs = [float(x) for x in str(args.adamw_lrs).split(",") if x]
    args.lora_lrs = [float(x) for x in str(args.lora_lrs).split(",") if x]
    args.arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    for x in args.arms:
        if x not in ARM_RUNNERS:
            raise SystemExit(f"unknown arm {x!r}")
    if args.n_eval < 512 and not args.smoke:
        raise SystemExit("--n-eval must be >= 512 outside --smoke")
    return args


def main(argv=None):
    args = parse_args(argv)
    ctx = Ctx(args)
    os.makedirs(ctx.delta_dir, exist_ok=True)
    os.makedirs(ctx.pred_dir, exist_ok=True)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    ctx.dev = dev
    bad = check_no_baseline_imports()
    assert not bad, f"platonicswap/ must not import experiments.baselines: {bad}"
    print(f"=== PHASE F2 OPTIMIZER COMPARATOR (dev={dev}, task={args.task}, smoke={args.smoke}, sealed_suite_v1=CLOSED) ===",
          flush=True)

    if args.resume and os.path.isfile(ctx.out_json):
        with open(ctx.out_json) as f:
            ctx.rec = json.load(f)
        print(f"[resume] loaded {ctx.out_json}", flush=True)
    else:
        ctx.rec = {"mode": "PHASE_F2_OPTIMIZER_COMPARATOR", "smoke": args.smoke, "task": args.task,
                   "args": {k: v for k, v in vars(args).items()}, "device": str(dev),
                   "torch": torch.__version__, "rows": {}, "candidates": {}, "selection": {}, "checks": {}}
    ctx.rec.setdefault("checks", {}).setdefault("objective_init_losses", {})
    ctx.rec["checks"]["platonicswap_imports_baselines"] = bad
    if dev.type == "cuda":
        ctx.rec["gpu"] = torch.cuda.get_device_name(dev)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)
    ctx.tok, ctx.mR, ctx.mD = tok, mR, mD

    splits = load_source_tracked_qt0_splits(args.extra_prose_jsonl or None)
    ctx.splits = splits
    tok.padding_side = "right"

    def _rb(docs, bs):
        return GN.make_batches(tok([x["text"] for x in docs], return_tensors="pt", padding=True, truncation=True,
                                   max_length=args.max_len), bs)
    code_fit_b = _rb(splits["code_fit"][:args.n_ret_fit], args.train_bs)
    prose_fit_b = _rb(splits["prose_fit"][:args.n_ret_fit], args.train_bs)
    ctx.match_batches = {"code": _rb(splits["code_match"][:args.n_match], args.train_bs),
                         "prose": _rb(splits["prose_match"][:args.n_match], args.train_bs)}
    ctx.ret_code_prose = RO.prepare_retention_group_batches(
        mR, code_fit_b + prose_fit_b, group_names=["code"] * len(code_fit_b) + ["prose"] * len(prose_fit_b),
        mD=None, need_donor=False, need_raw_logits=False)
    ctx.rec["data"] = {"n_code_fit": len(splits["code_fit"][:args.n_ret_fit]), "n_prose_fit": len(splits["prose_fit"][:args.n_ret_fit]),
                       "n_code_match": len(splits["code_match"][:args.n_match]), "n_prose_match": len(splits["prose_match"][:args.n_match]),
                       "n_code_test": len(splits["code_test"][:args.n_ret_test]), "n_prose_test": len(splits["prose_test"][:args.n_ret_test])}

    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=list(LANE_LAYERS),
                                               max_tokens_per_source=1024)
    ctx.m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=0, add_mlp=args.add_mlp, z_attn_by_layer=z_a, z_mlp_by_layer=z_m,
                                               active_layers=LANE_LAYERS, init_mode="masked_svd", split_gate_up_subspace=True)
    del z_a, z_m
    for p in ctx.m_init.parameters():
        p.requires_grad_(False)

    ctx.task = TASK_BUILDERS[args.task](ctx)
    ctx.rec["task_info"] = ctx.task.info
    cfg0 = mR.config
    ctx.rec["param_budget"] = {
        "lane_formula": f"{len(LANE_LAYERS)}*3*{args.add_mlp}*{cfg0.hidden_size}",
        "lane": len(LANE_LAYERS) * 3 * args.add_mlp * cfg0.hidden_size,
        "lora_formula": f"{len(LANE_LAYERS)}*3*{args.lora_rank}*({cfg0.hidden_size}+{cfg0.intermediate_size})",
        "lora": LR.lora_param_count(len(LANE_LAYERS), cfg0.hidden_size, cfg0.intermediate_size, args.lora_rank),
        "expected": EXPECTED_BUDGET}
    assert ctx.rec["param_budget"]["lane"] == ctx.rec["param_budget"]["lora"] == EXPECTED_BUDGET, ctx.rec["param_budget"]
    ctx.rec["recipe"] = {"objective": "attention routing KL (BRIDGE7) + lam_ret*forward_kl", "lam_ret": 2.0,
                         "ridge": "0.5*0.05*||dW||_F^2 on effective weights (all arms)", "gn": "alternating GN v2, tau0=0.1",
                         "adamw": "full batch, betas (0.9,0.999), eps 1e-8, weight_decay 0, constant lr",
                         "lora": f"rank {args.lora_rank}, scale 1, B=0, A~U(+-1/sqrt(in)), merged before scoring",
                         "km": f"max_d KL_d/KL_d(GN) = 1 +/- {args.km_tol} on match split by alpha bisection on the delta",
                         "selection": "per-method lr by KL-matched validation Both (seeds 89201-89203)"}
    ctx.save()

    if "STOCK" not in ctx.rec["rows"]:
        ctx.score_row("STOCK", mR)
    if not args.no_donor_row and "DONOR" not in ctx.rec["rows"]:
        ctx.score_row("DONOR", mD, retention=False)

    if args.arms[0] != "gn" and not ctx.rec["candidates"].get("F2-GN", {}).get("done"):
        raise SystemExit("the gn arm must run first (it sets the compute budget and the KL target)")
    for arm in args.arms:
        ARM_RUNNERS[arm](ctx)
        build_comparisons(ctx)
        _free()

    il = ctx.rec["checks"]["objective_init_losses"]
    if il:
        vals = [v for v in il.values() if v is not None]
        ctx.rec["checks"]["objective_init_loss_max_rel_spread"] = (max(vals) - min(vals)) / max(abs(min(vals)), 1e-12) if vals else None
    build_comparisons(ctx)
    print_summary(ctx)
    ctx.save()
    print(f"\nPHASE F2 DONE in {ctx.rec['total_sec']}s -> {ctx.out_json}", flush=True)


if __name__ == "__main__":
    main()
