#!/usr/bin/env python3
"""phaseF3_nontwin_4b.py — Phase F / Exp F3: architecture-agnostic NON-TWIN supervision, Qwen3-4B -> Qwen3-0.6B.

STRICTLY DISCOVERY-ONLY: never generates or reads `sealed_suite_v1` (seeds 90001..90006 are rejected by `check_seed`),
never edits `platonicswap/` (the GN v2 solver is reused through `AnswerSpanKLProblem`, a subclass defined HERE), never
touches the locked v1.0 artifacts or `results/socket_manifest.json`.
Specs: audits/phaseF_council_astra_ultra.md §3 and audits/phaseF_council_fable_max.md §3.

Recipe — logits only, ZERO donor layer/head correspondence (donor depth / width / head count are irrelevant):
    L_task = (1/N) sum_n (1/|S_n|) sum_{t in S_n} KL( p_D(. | x_n, yhat_<t) || p_theta(. | x_n, yhat_<t) )
  yhat = the 4B donor's greedy answer (a single answer token for HOP2), S_n = its answer span (including the
  newline / EOS terminator of multi-token answers). Gold labels only FILTER calibration items (donor-right &
  stock-wrong by default) and never become targets, except in the LABEL-ONLY control. Before anything is fitted,
  every donor tokenizer must be IDENTICAL to the recipient's (`assert_tokenizer_compat`: len, special ids / tokens,
  full vocab dict, config.vocab_size).
  Curvature: exact softmax Fisher F(p_theta) = diag(p) - p p^T, which is the exact logit-space Hessian of the KL for
  any normalised target; JVP by forward-mode AD through the FP32 eager quiet-lane copy, VJP by reverse mode. All
  vocab-sized work runs on the gathered span positions only and is chunked (`--span-chunk-elems`), so long prompts
  never materialise (B, T, V) logits. Retention: forward KL to stock on fit-disjoint stdlib code + pydoc prose
  (lam=2), ridge gamma=0.05, alternating GN v2 (out -> in -> coupled) with folded-BF16 acceptance; `run_gn_v2` is a
  line-for-line mirror of `QGN.compile_quiet_lane_gn_v2` that accepts a problem instance (bit-parity is unit-tested).

Arms per stage (identical prompts, teacher-forced prefixes, lane, band and solver budget):
  <S>-4B-SOFT     4B soft targets (reference arm; verified with verify_quiet_lane_deployment)
  <S>-1.7B-SOFT   1.7B soft targets on the SAME prefixes (the 4B greedy path)
  <S>-SHUF-4B     4B targets deranged across items (item i is trained on item pi(i)'s answer + 4B distributions)
  <S>-LABEL-ONLY  smoothed gold, no donor: q = (1 - eps) onehot(gold) + eps p_stock   (eps = --label-smooth)
  plus reference rows STOCK, DONOR-4B and DONOR-1.7B.
  Controls are KL-matched to <S>-4B-SOFT on the fit-disjoint code_match / prose_match split by scaling their deltas
  (alpha bisection on the binding domain). Both domains are reported and must EACH be within --kl-tol (10%);
  otherwise the matched comparison is marked UNRESOLVED and accuracy-vs-KL alpha curves are recorded.

Stages (`--stage f3a|f3b|f3c|all`; `all` stops the ladder after a KILL, KILLED_PREFIT or FAILED stage unless
--ignore-gates):
  F3a  HOP2 (fresh seeds: eval 86001-86003, calibration pool 76001, one-hop guard 76002; n_eval >= 256, default 512).
       GO: 4B-SOFT 10KV >= 0.60 at Code/Prose KL <= 0.005 (alpha-capped row if the raw arm exceeds the cap).
       KILL: raw 10KV < 0.45. HEADLINE flag: 4B-SOFT 10KV > DONOR-1.7B 10KV.
  F3b  In-repo RULER-style variable tracking: 3-5 hop `VAR` binding chains + distractor chains embedded in filler
       paragraphs, 5-char alphanumeric multi-token values; train 512-1024 tokens, eval 1024 / 2048 / 4096 tokens.
       PRE-FIT KILL: dev gap DONOR-4B - STOCK < 20 pp -> {"killed_prefit": true}. GO: >= 50% gap recovery @1024,
       >= SHUF + 15 pp, Code/Prose KL <= 0.02. KILL: < 25% recovery.
  F3c  GSM8K (`openai/gsm8k` via `datasets`, or --gsm8k-jsonl) + SVAMP cross-dataset (--svamp-jsonl / ChilleD/SVAMP).
       PRE-FIT KILL: dev gap < 20 pp. Calibration N in --f3c-n-cal (default 64,256), donor-right & stock-wrong,
       top-k (--f3c-donor-topk) renormalised 4B soft targets over the 4B greedy chain of thought.
       GO per N: >= +5 pp and >= 25% of the gap (McNemar p < 0.01), SVAMP >= +3 pp, 4B-SOFT >= LABEL-ONLY - 3 pp.
       KILL: every N (64 and 256) under +2 pp.
Band: fixed --band (default 8-19), or --auto-band (recipient-only: lanes in every layer at delta=0, each contiguous
  --band-width window scored by the predicted GN reduction 0.5 g^T (H + tau S)^-1 g; diagonal block-Jacobi proxy
  0.5 sum_b |g_b|^2 / ((1 + tau) s_b) by default, exact PCG with --auto-band-mode cg).
Persistence: fp32 deltas (deltas/<ARM>.pt) and phaseF3_results.json are rewritten after EVERY arm; --resume reuses them.

A100 (80 GB recommended), from the repo root:
  python experiments/phaseF3_nontwin_4b.py --stage all --out-dir phaseF3_out --local-only
Smoke (tiny sizes, real models):
  python experiments/phaseF3_nontwin_4b.py --stage all --smoke --out-dir phaseF3_smoke
CPU unit tests (toy models, zero network): python -m unittest tests.test_phaseF3 -v
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import random
import re
import resource
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments.phaseD_solver_discovery import (  # noqa: E402
    load_source_tracked_qt0_splits,
    verify_quiet_lane_deployment,
)

# ================================================================================================ seed policy
SEALED_SEEDS = frozenset(range(90001, 90007)) | frozenset(int(v) for v in H.SEALED_SEEDS.values())
PRIOR_DISCOVERY_SEEDS = frozenset({3001, 3002, 3003, 3004, 70001, 70002, 74001, 74002, 80001, 80002, 80003, 84001, 84002,
                                   84003, 86101, 88001, 89101, 89102, 89103, 89201, 89202, 89203, 87001, 87002, 87003, 87101, 87102, 87103})
F3A_SEEDS = {"eval_10kv": 86001, "eval_9kv5s": 86002, "eval_1hop": 86003, "cal": 76001, "guard": 76002}
F3B_CAL_SEED = 77001
F3B_DEV_SEED = 77101
# Stage verdicts that end `--stage all` (with gates enforced): a fitted KILL, a pre-fit KILL (F3b / F3c donor-stock gap
# below threshold: nothing was fitted, so the later stages would launch for nothing) and a FAILED stage.
LADDER_STOP_VERDICTS = frozenset({"KILL", "KILLED_PREFIT", "FAILED"})
F3C_SPLIT_SEED = 78001
SHUF_SEED = 79001

# Split keys reuse the harness names (they select the scorer); the ITEMS are fresh discovery items, never sealed ones.
HOP_SPLITS = ["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"]
HOP_METRIC = {"HOP2_10KV_SEALED": "10KV", "HOP2_EDGE_FLIP_SEALED": "Flip", "HOP2_PAIRED_BOTH": "Both",
              "HOP2_9KV_5s_SEALED": "9KV_5s", "HOP1_RETENTION_SEALED": "1Hop"}


class SealedSeedError(ValueError):
    """Raised for any seed of sealed_suite_v1 (or of an earlier discovery phase)."""


def check_seed(seed: int, what: str = "") -> int:
    s = int(seed)
    if s in SEALED_SEEDS:
        raise SealedSeedError(f"seed {s} ({what}) belongs to sealed_suite_v1; the seal stays CLOSED")
    if s in PRIOR_DISCOVERY_SEEDS:
        raise SealedSeedError(f"seed {s} ({what}) is claimed by another discovery phase; F3 needs fresh seeds")
    return s


def f3b_eval_seed(n_tokens: int) -> int:
    """One fresh seed per F3b eval length (1024 -> 773024, 2048 -> 774048, 4096 -> 776096)."""
    return check_seed(772000 + int(n_tokens), f"f3b eval @{n_tokens}")


# ================================================================================================ small utils
def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peak_mem(dev: torch.device) -> Dict[str, float]:
    div = (1 << 30) if sys.platform == "darwin" else (1 << 20)
    out = {"rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div, 2)}
    if dev.type == "cuda":
        out["cuda_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated(dev) / (1 << 30), 2)
        out["cuda_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(dev) / (1 << 30), 2)
    return out


def _reset_peak(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        if x.numel() <= 100_000:
            return _jsonable(x.detach().cpu().tolist())
        return f"<tensor shape={tuple(x.shape)} dtype={x.dtype}>"
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, (torch.dtype, torch.device)):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if x is None or isinstance(x, (str, bool, int, float)):
        return x
    return str(x)


def save_json_atomic(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f, indent=2)
    os.replace(tmp, path)


def bits(a: Any) -> str:
    """Compact item-level storage of a boolean vector ("0110...")."""
    return "".join("1" if bool(v) else "0" for v in np.asarray(a).reshape(-1))


def unbits(s: str) -> np.ndarray:
    return np.array([c == "1" for c in s], dtype=bool)


def parse_int_list(s: Any) -> List[int]:
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    return [int(x) for x in str(s).split(",") if str(x).strip()]


def parse_band(s: str) -> Tuple[int, ...]:
    a, b = str(s).split("-")
    lo, hi = int(a), int(b)
    if hi < lo:
        raise ValueError(f"bad band {s!r}")
    return tuple(range(lo, hi + 1))


# ================================================================================================ tokenizer compatibility
class TokenizerMismatch(ValueError):
    """Donor and recipient do not share token-ID semantics (logit KL would compare different tokens)."""


_SPECIAL_ID_ATTRS = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")


def assert_tokenizer_compat(tok_r, tok_d, cfg_r=None, cfg_d=None, name: str = "donor",
                            check_full_vocab: bool = True) -> Dict[str, Any]:
    """Exact token-ID compatibility required by output-distribution distillation across geometries.
    Checks len(tok), every special-token id attribute, all_special_ids / all_special_tokens, the full vocab dict and
    (if configs are given) config.vocab_size. Raises TokenizerMismatch listing every problem; returns the report."""
    problems: List[str] = []
    rep: Dict[str, Any] = {"donor": name, "len_recipient": len(tok_r), "len_donor": len(tok_d)}
    if len(tok_r) != len(tok_d):
        problems.append(f"len(tok) {len(tok_r)} != {len(tok_d)}")
    for attr in _SPECIAL_ID_ATTRS:
        r, d = getattr(tok_r, attr, None), getattr(tok_d, attr, None)
        rep[attr] = [r, d]
        if r != d:
            problems.append(f"{attr} {r} != {d}")
    ids_r = sorted(int(i) for i in (getattr(tok_r, "all_special_ids", None) or []))
    ids_d = sorted(int(i) for i in (getattr(tok_d, "all_special_ids", None) or []))
    rep["n_special_ids"] = [len(ids_r), len(ids_d)]
    if ids_r != ids_d:
        problems.append("all_special_ids differ")
    sp_r = sorted(str(t) for t in (getattr(tok_r, "all_special_tokens", None) or []))
    sp_d = sorted(str(t) for t in (getattr(tok_d, "all_special_tokens", None) or []))
    if sp_r != sp_d:
        problems.append("all_special_tokens differ")
    if check_full_vocab:
        vr, vd = tok_r.get_vocab(), tok_d.get_vocab()
        same = vr == vd
        rep["vocab_identical"] = bool(same)
        if not same:
            n_diff = len(set(vr.items()) ^ set(vd.items()))
            problems.append(f"vocab dicts differ ({n_diff} differing (token, id) entries)")
    if cfg_r is not None and cfg_d is not None:
        vs_r, vs_d = int(getattr(cfg_r, "vocab_size")), int(getattr(cfg_d, "vocab_size"))
        rep["config_vocab_size"] = [vs_r, vs_d]
        if vs_r != vs_d:
            problems.append(f"config.vocab_size {vs_r} != {vs_d}")
    rep["problems"] = problems
    rep["ok"] = not problems
    if problems:
        raise TokenizerMismatch(f"{name}: " + "; ".join(problems))
    return rep


# ================================================================================================ answer-span data
@dataclass
class SpanTargets:
    """Target rows for one item's answer span: dense p (m, V) with idx=None, or renormalised top-k p (m, K) + idx."""
    p: torch.Tensor
    idx: Optional[torch.Tensor] = None

    @property
    def m(self) -> int:
        return int(self.p.shape[0])


@dataclass
class SpanBatch:
    """One left-padded batch of (prompt + answer[:-1]) sequences and the flattened answer-span positions.
    Logits at (pos_b[j], pos_t[j]) predict answer token j of its item; weight = 1 / (N |S_n|)."""
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pos_b: torch.Tensor
    pos_t: torch.Tensor
    weight: torch.Tensor
    tgt_p: torch.Tensor
    tgt_idx: Optional[torch.Tensor] = None
    item_index: List[int] = field(default_factory=list)


def left_pad(seqs: Sequence[Sequence[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if not seqs:
        raise ValueError("left_pad needs at least one sequence")
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), int(pad_id), dtype=torch.long)
    am = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        if len(s):
            ids[i, T - len(s):] = torch.tensor([int(t) for t in s], dtype=torch.long)
            am[i, T - len(s):] = 1
    return ids, am


def _span_rows(prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]], rows: Sequence[int], pad_id: int):
    """Left-padded (prompt + answer[:-1]) batch; the answer span of row r is its LAST len(answer) positions."""
    seqs = []
    for i in rows:
        if len(prompts[i]) < 1 or len(answers[i]) < 1:
            raise ValueError(f"item {i}: empty prompt or empty answer span")
        seqs.append(list(prompts[i]) + list(answers[i][:-1]))
    ids, am = left_pad(seqs, pad_id)
    T = ids.shape[1]
    pb: List[int] = []
    pt: List[int] = []
    for r, i in enumerate(rows):
        m = len(answers[i])
        pb += [r] * m
        pt += list(range(T - m, T))
    return ids, am, torch.tensor(pb, dtype=torch.long), torch.tensor(pt, dtype=torch.long)


def build_span_batches(prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]],
                       targets: Sequence[SpanTargets], pad_id: int, bs: int, n_total: Optional[int] = None,
                       sort_by_len: bool = True) -> List[SpanBatch]:
    """Pack items into SpanBatches with weights 1 / (N |S_n|) (so the weights over all positions sum to 1)."""
    n = len(prompts)
    if n == 0 or n != len(answers) or n != len(targets):
        raise ValueError(f"need equal non-empty prompts/answers/targets, got {n}/{len(answers)}/{len(targets)}")
    if len({t.idx is None for t in targets}) != 1:
        raise ValueError("mixed dense and top-k targets in one arm")
    for i in range(n):
        if targets[i].m != len(answers[i]):
            raise ValueError(f"item {i}: {targets[i].m} target rows for an answer span of {len(answers[i])} tokens")
    N = int(n_total or n)
    order = sorted(range(n), key=lambda i: len(prompts[i]) + len(answers[i])) if sort_by_len else list(range(n))
    out: List[SpanBatch] = []
    for st in range(0, n, max(1, int(bs))):
        rows = order[st:st + max(1, int(bs))]
        ids, am, pb, pt = _span_rows(prompts, answers, rows, pad_id)
        w: List[float] = []
        for i in rows:
            w += [1.0 / (N * len(answers[i]))] * len(answers[i])
        tgt_p = torch.cat([targets[i].p for i in rows], 0).float()
        tgt_idx = None if targets[rows[0]].idx is None else torch.cat([targets[i].idx for i in rows], 0).long()
        out.append(SpanBatch(input_ids=ids, attention_mask=am, pos_b=pb, pos_t=pt,
                             weight=torch.tensor(w, dtype=torch.float32), tgt_p=tgt_p, tgt_idx=tgt_idx,
                             item_index=list(rows)))
    return out


def final_hidden(model, ids: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
    """Post-final-norm hidden states of a decoder-only HF CausalLM (no (B, T, V) logits are materialised)."""
    base = getattr(model, "model", None)
    if base is None or not hasattr(model, "lm_head"):
        raise TypeError("expected a decoder-only HF CausalLM exposing .model and .lm_head")
    return base(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state


def head_logits(model, h: torch.Tensor) -> torch.Tensor:
    lm = model.lm_head
    return lm(h.to(lm.weight.dtype)).float()


@torch.no_grad()
def span_distributions(model, prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]], pad_id: int,
                       bs: int = 8, topk: int = 0, label_eps: Optional[float] = None,
                       chunk_elems: int = 1 << 24) -> Tuple[List[SpanTargets], Dict[str, Any]]:
    """Next-token distributions of `model` at every answer-span position of prompt + answer[:-1] (teacher forcing).
    label_eps=None : q = softmax(model)                                (donor soft targets)
    label_eps=e    : q = (1 - e) onehot(answer token) + e softmax(model) (LABEL-ONLY: smoothed gold, model = stock)
    topk > 0       : keep the top-k entries of q and renormalise them (captured mass is reported)."""
    dev = next(model.parameters()).device
    n = len(prompts)
    if n == 0 or n != len(answers):
        raise ValueError("span_distributions needs equal non-empty prompts/answers")
    V = int(model.lm_head.weight.shape[0])
    step = max(1, int(chunk_elems) // V)
    out: List[Optional[SpanTargets]] = [None] * n
    agree, mass, ent = [], [], []
    for st in range(0, n, max(1, int(bs))):
        rows = list(range(st, min(st + max(1, int(bs)), n)))
        ids, am, pb, pt = _span_rows(prompts, answers, rows, pad_id)
        h = final_hidden(model, ids.to(dev), am.to(dev))
        hs = h[pb.to(dev), pt.to(dev)]
        del h
        y = torch.tensor([int(t) for i in rows for t in answers[i]], dtype=torch.long, device=dev)
        ps, ixs = [], []
        for c in range(0, hs.shape[0], step):
            p = torch.softmax(head_logits(model, hs[c:c + step]), dim=-1)
            yc = y[c:c + step]
            agree.append((p.argmax(-1) == yc).float().cpu())
            if label_eps is not None:
                q = p * float(label_eps)
                q.scatter_add_(-1, yc[:, None], torch.full((yc.shape[0], 1), 1.0 - float(label_eps),
                                                           dtype=q.dtype, device=q.device))
            else:
                q = p
            ent.append((-torch.special.xlogy(q, q).sum(-1)).cpu())
            if topk and 0 < int(topk) < V:
                v, ix = torch.topk(q, int(topk), dim=-1)
                s = v.sum(-1, keepdim=True)
                mass.append(s.squeeze(-1).cpu())
                ps.append((v / s).cpu())
                ixs.append(ix.cpu())
            else:
                mass.append(torch.ones(q.shape[0]))
                ps.append(q.cpu())
            del p, q
        p_all = torch.cat(ps, 0)
        i_all = torch.cat(ixs, 0) if ixs else None
        off = 0
        for i in rows:
            m = len(answers[i])
            out[i] = SpanTargets(p=p_all[off:off + m].clone(),
                                 idx=None if i_all is None else i_all[off:off + m].clone())
            off += m
        del hs, p_all, i_all
    a, ms, en = torch.cat(agree), torch.cat(mass), torch.cat(ent)
    stats = {"n_items": n, "n_positions": int(a.numel()), "argmax_eq_span_token": float(a.mean()),
             "captured_mass_mean": float(ms.mean()), "captured_mass_min": float(ms.min()),
             "target_entropy_mean": float(en.mean()), "topk": int(topk or 0),
             "label_eps": None if label_eps is None else float(label_eps)}
    if any(t is None for t in out):
        raise RuntimeError("span_distributions left an item without targets")
    return list(out), stats


def derangement(n: int, seed: int) -> List[int]:
    """Seeded permutation without fixed points (cyclic shift inside a shuffled order)."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    perm = [0] * n
    for a in range(n):
        perm[order[a]] = order[(a + 1) % n]
    return perm


def filter_mask(kind: str, donor_ok: Sequence[bool], stock_ok: Sequence[bool]) -> np.ndarray:
    d, s = np.asarray(donor_ok, bool), np.asarray(stock_ok, bool)
    if kind == "none":
        return np.ones_like(d)
    if kind == "donor_right":
        return d.copy()
    if kind == "donor_right_stock_wrong":
        return d & ~s
    raise ValueError(f"unknown calibration filter {kind!r}")


# ================================================================================================ answer-span KL problem
class AnswerSpanKLProblem(QGN.QuietLaneProblem):
    """QuietLaneProblem whose TASK term is the exact multi-position answer-span logit KL

        L_task = sum_j w_j KL(q_j || softmax(z_j)),   z_j = lm_head(h_final[pos_j]),   w_j = 1 / (N |S_n|).

    The parent is built with objective="none", so it keeps owning the FP32 eager ActiveSliceLinear copy, the retention
    term (any retention_mode, chunked), the fixed ridge, block structure, Hutchinson block-Jacobi scales and folding.
    This subclass adds the span term to (i) the loss and its exact gradient, (ii) the GGN operator J^T F(p_theta) J
    with F = diag(p) - p p^T (the exact logit-space Hessian of the KL for any normalised q), and (iii) the folded-BF16
    acceptance loss. The JVP is forward-mode AD of the final hidden states; the vocab work (lm_head, softmax, Fisher
    product, projection back through lm_head^T) runs on the gathered span positions in chunks of `chunk_elems`."""

    task_objective = "answer_span_kl"

    def __init__(self, m_exp, mR, span_batches: Sequence[SpanBatch], ret_group_batches, cfg,
                 chunk_elems: int = 1 << 24):
        super().__init__(m_exp=m_exp, mR=mR, mD=None, att_batches=[], ret_group_batches=ret_group_batches,
                         target_groups=[], cfg=dataclasses.replace(cfg, objective="none"))
        if not span_batches:
            raise ValueError("AnswerSpanKLProblem needs at least one SpanBatch")
        self.span_batches = list(span_batches)
        self.span_chunk_elems = max(1, int(chunk_elems))
        self.n_span_positions = int(sum(int(sb.pos_t.numel()) for sb in self.span_batches))
        self.span_weight_sum = float(sum(float(sb.weight.sum()) for sb in self.span_batches))

    # ---------------------------------------------------------------- helpers
    def _step_rows(self, model) -> int:
        return max(1, self.span_chunk_elems // int(model.lm_head.weight.shape[0]))

    def _dev_batch(self, sb: SpanBatch):
        return (sb.input_ids.to(self.dev), sb.attention_mask.to(self.dev),
                sb.pos_b.to(self.dev), sb.pos_t.to(self.dev))

    def _span_value_and_hidden_grad(self, model, sb: SpanBatch, hs: torch.Tensor,
                                    need_grad: bool) -> Tuple[float, Optional[torch.Tensor]]:
        """sum_j w_j KL(q_j || softmax(lm_head(hs_j))) and its exact gradient w.r.t. hs (position-chunked)."""
        lm = model.lm_head
        step = self._step_rows(model)
        P = hs.shape[0]
        g = torch.zeros_like(hs) if need_grad else None
        total = 0.0
        for c in range(0, P, step):
            sl = slice(c, min(c + step, P))
            x = hs[sl].detach()
            if need_grad:
                x.requires_grad_(True)
            with torch.set_grad_enabled(need_grad):
                lp = F.log_softmax(lm(x.to(lm.weight.dtype)).float(), dim=-1)
                q = sb.tgt_p[sl].to(device=lp.device, dtype=torch.float32)
                if sb.tgt_idx is None:
                    cross = (q * lp).sum(-1)
                else:
                    cross = (q * lp.gather(-1, sb.tgt_idx[sl].to(lp.device))).sum(-1)
                kl = torch.special.xlogy(q, q).sum(-1) - cross
                tot = (sb.weight[sl].to(device=lp.device, dtype=torch.float32) * kl).sum()
            if need_grad:
                (gx,) = torch.autograd.grad(tot, x)
                g[sl] = gx.to(g.dtype)
            total += float(tot.detach().item())
            del lp, q, kl, tot, cross
        return total, g

    def _span_task(self, model, need_grad: bool) -> float:
        total = 0.0
        for sb in self.span_batches:
            ids_d, am_d, pb, pt = self._dev_batch(sb)
            with torch.set_grad_enabled(need_grad):
                hs = final_hidden(model, ids_d, am_d)[pb, pt]
            val, g = self._span_value_and_hidden_grad(model, sb, hs, need_grad)
            total += val
            if need_grad and g is not None and hs.requires_grad:
                hs.backward(g.to(hs.dtype))
            del hs, g
        return total

    def _span_jvp(self, sb: SpanBatch, idxs: Sequence[int],
                  v_list: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact forward-mode JVP of the final hidden states at the span positions. On MPS, F.linear is routed through
        torch.matmul for the duration (PyTorch has no MPS forward-AD rule for aten::linear; QGN._jvp_forward_ad does the
        same), so the JVP stays exact there too."""
        ids_d, am_d, pb, pt = self._dev_batch(sb)
        for i, v in zip(idxs, v_list):
            self.wrapped[i][2]._tangent = v
        try:
            with QGN._forward_ad_linear_patch(self.dev.type == "mps"), torch.no_grad(), \
                    torch.autograd.forward_ad.dual_level():
                h = final_hidden(self.mc, ids_d, am_d)
                prim, tang = torch.autograd.forward_ad.unpack_dual(h)
                hs = prim[pb, pt].float()
                dhs = torch.zeros_like(hs) if tang is None else tang[pb, pt].float()
        finally:
            for i in idxs:
                self.wrapped[i][2]._tangent = None
        return hs, dhs

    @torch.no_grad()
    def _span_fisher_back(self, sb: SpanBatch, hs: torch.Tensor, dhs: torch.Tensor) -> torch.Tensor:
        """lm_head^T (w * F(p) (lm_head dhs)) per position: the logit-space Fisher product pulled back to h."""
        lm = self.mc.lm_head
        W = lm.weight.float()
        b = None if lm.bias is None else lm.bias.float()
        step = self._step_rows(self.mc)
        w = sb.weight.to(device=hs.device, dtype=torch.float32)
        g = torch.zeros_like(hs)
        for c in range(0, hs.shape[0], step):
            sl = slice(c, min(c + step, hs.shape[0]))
            p = torch.softmax(F.linear(hs[sl], W, b), dim=-1)
            dz = F.linear(dhs[sl], W)
            cvp = RO.softmax_fisher_vp(p, dz) * w[sl, None]
            g[sl] = cvp @ W
            del p, dz, cvp
        return g

    def _span_vjp(self, sb: SpanBatch, g_hs: torch.Tensor) -> None:
        ids_d, am_d, pb, pt = self._dev_batch(sb)
        with torch.enable_grad():
            hs = final_hidden(self.mc, ids_d, am_d)[pb, pt]
            if hs.requires_grad:
                hs.backward(g_hs.to(hs.dtype))

    # ---------------------------------------------------------------- QuietLaneProblem interface
    def eval_loss_and_grad(self, need_grad: bool = True, active_idxs: Optional[Sequence[int]] = None):
        total, _zero_task, tot_ret, reg, g_list, diag = super().eval_loss_and_grad(need_grad=need_grad,
                                                                                    active_idxs=active_idxs)
        idxs = list(range(len(self.params))) if active_idxs is None else list(active_idxs)
        if need_grad:
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()
        task = self._span_task(self.mc, need_grad)
        if need_grad:
            for j, i in enumerate(idxs):
                gp = self.params[i].grad
                if gp is not None:
                    g_list[j].add_(gp)
        diag = dict(diag)
        diag["span_task"] = {"value": task, "n_positions": self.n_span_positions}
        return total + task, task, tot_ret, reg, g_list, diag

    def exact_ggn_vp(self, idxs: Sequence[int], v_list: Sequence[torch.Tensor], include_ridge: bool = True):
        out = super().exact_ggn_vp(idxs, v_list, include_ridge=include_ridge)   # retention GGN + ridge (+1 matvec)
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
        for sb in self.span_batches:
            hs, dhs = self._span_jvp(sb, idxs, v_list)
            g_hs = self._span_fisher_back(sb, hs, dhs)
            del hs, dhs
            self._span_vjp(sb, g_hs)
            del g_hs
        for j, i in enumerate(idxs):
            gp = self.params[i].grad
            if gp is not None:
                out[j].add_(gp)
        return out

    @torch.no_grad()
    def eval_folded_loss(self, folded):
        total, _zero_task, tot_ret = super().eval_folded_loss(folded)
        task = self._span_task(folded, need_grad=False)
        return total + task, task, tot_ret

    @torch.no_grad()
    def span_task_value(self, model=None) -> float:
        return self._span_task(self.mc if model is None else model, need_grad=False)


# ================================================================================================ GN v2 loop on a problem
def run_gn_v2(prob: QGN.QuietLaneProblem, cfg: QGN.QuietLaneGNConfig, log: Callable[[str], None] = print,
              tag: str = "") -> QGN.QuietLaneGNResult:
    """Line-for-line mirror of `QGN.compile_quiet_lane_gn_v2` (schedule, PCG, rho trust region, 4-step backtracking,
    folded-BF16 best-snapshot acceptance, termination, final fold) that runs on an EXISTING problem instance, so a
    subclass such as AnswerSpanKLProblem uses the canonical solver without any edit to platonicswap/."""
    t_start = time.time()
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
            subset = "out" if k == 0 else ("in" if k == 1 else "all")
        else:
            subset = "all"
        idxs = prob.active_indices(subset)
        if not idxs:
            idxs = prob.active_indices("all")
        loss0, task0, ret0, reg0, g_list, diag0 = prob.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
        g_norm = QGN._norm_list(g_list)
        block_gnorms = {prob.block_names[i]: round(float(g.norm().item()), 6) for i, g in zip(idxs, g_list)}
        scales = prob.estimate_block_jacobi_scales(idxs)
        snap0 = prob.snapshot()
        trials: List[Dict[str, Any]] = []
        accepted = False
        for trial_idx in range(cfg.max_lm_trials):
            def _damped_mv(v_in: List[torch.Tensor], _tau: float = tau) -> List[torch.Tensor]:
                hv = prob.exact_ggn_vp(idxs, v_in, include_ridge=True)
                for j, sc in enumerate(scales):
                    hv[j].add_(v_in[j], alpha=_tau * sc)
                return hv

            inv_M = [1.0 / (sc + tau * sc) for sc in scales]
            rhs = [-gi for gi in g_list]
            s_vec, cg_info = QGN.solve_pcg(_damped_mv, rhs, inv_M, rtol=cfg.cg_rtol, max_iters=cfg.max_cg_iters)
            g_dot_s = QGN._dot_list(g_list, s_vec)
            Hs = prob.exact_ggn_vp(idxs, s_vec, include_ridge=True)
            sHs = QGN._dot_list(s_vec, Hs)
            pred_red = -g_dot_s - 0.5 * sHs
            s_norm = QGN._norm_list(s_vec)
            if g_dot_s >= 0.0 or pred_red <= 1e-12:
                trials.append({"trial": trial_idx, "tau": tau, "status": "non_descent", "g_dot_s": g_dot_s,
                               "pred_red": pred_red, "s_norm": s_norm, "cg": cg_info})
                tau = min(cfg.tau_max, tau * 4.0)
                continue
            step_alpha = 1.0
            trial_accepted = False
            for ls_i in range(4):
                prob.restore(snap0)
                prob.apply_step(idxs, s_vec, alpha=step_alpha)
                loss1, task1, ret1, reg1, _, _ = prob.eval_loss_and_grad(need_grad=False, active_idxs=idxs)
                actual_red = loss0 - loss1
                pred_scaled = -step_alpha * g_dot_s - 0.5 * (step_alpha ** 2) * sHs
                rho = actual_red / max(pred_scaled, 1e-12)
                t_rec = {"trial": trial_idx, "ls": ls_i, "tau": tau, "alpha": step_alpha, "loss0": loss0,
                         "loss1": loss1, "task1": task1, "ret1": ret1, "reg1": reg1, "actual_red": actual_red,
                         "pred_red": pred_scaled, "rho": rho, "s_norm": s_norm * step_alpha, "cg": cg_info}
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
                    log(f"    [F3-GN {tag} {k + 1}/{cfg.gn_steps} {subset:3s}] tau={t_rec['tau']:.4f} "
                        f"a={step_alpha:.2f} rho={rho:.2f} cg={cg_info['iters']}({cg_info['exit']}) | "
                        f"loss {loss0:.5f}->{loss1:.5f} (task {task0:.5f}->{task1:.5f}, ret {ret0:.5f}->{ret1:.5f})")
                    break
                t_rec["status"] = "rejected_ls"
                trials.append(t_rec)
                step_alpha *= 0.5
            if trial_accepted:
                break
            prob.restore(snap0)
            tau = min(cfg.tau_max, tau * 4.0)
        history.append({"step": k + 1, "subset": subset, "accepted": accepted, "loss0": loss0, "task0": task0,
                        "ret0": ret0, "reg0": reg0, "g_norm": g_norm, "block_gnorms": block_gnorms,
                        "scales": [round(s, 6) for s in scales], "trials": trials,
                        "ret_diag0": diag0.get("ret_groups")})
        if not accepted:
            prob.restore(snap0)
            if k < 2 and cfg.schedule == "alternating":
                continue
            break
    prob.restore(best_snap)
    deltas = {w.block_name: w.delta.detach().cpu().clone() for _, _, w, _ in prob.wrapped}
    folded_final = prob.materialize_folded_model(dtype=next(prob.m_exp_ref.parameters()).dtype)
    GN.free_cache(prob.dev)
    config = {"active_layers": list(cfg.active_layers), "edit_head_lane": cfg.edit_head_lane,
              "edit_mlp_lane": cfg.edit_mlp_lane, "objective": getattr(prob, "task_objective", cfg.objective),
              "retention_mode": cfg.retention_mode, "schedule": cfg.schedule, "gamma_ridge": cfg.gamma_ridge,
              "lam_ret": cfg.lam_ret, "tau_init": cfg.tau_init, "gn_steps": cfg.gn_steps,
              "max_cg_iters": cfg.max_cg_iters, "n_diag_probes": cfg.n_diag_probes,
              "use_block_jacobi": cfg.use_block_jacobi, "check_folded_bf16": cfg.check_folded_bf16,
              "ret_chunk_elems": int(getattr(cfg, "ret_chunk_elems", 0) or 0), "best_folded_loss": best_folded_loss}
    return QGN.QuietLaneGNResult(model=folded_final, fp32_deltas=deltas, history=history, config=config,
                                 total_matvecs=prob.matvec_count, total_sec=round(time.time() - t_start, 2))


def gn_config(args, band: Sequence[int]) -> QGN.QuietLaneGNConfig:
    """Shared F3 solver recipe (Phase D/E defaults): alternating GN v2, gamma 0.05, tau0 0.1, lam_ret 2, forward KL."""
    return QGN.QuietLaneGNConfig(
        active_layers=tuple(int(l) for l in band), edit_head_lane=args.add_kv > 0, edit_mlp_lane=args.add_mlp > 0,
        objective="none", retention_mode="forward_kl", schedule="alternating", gn_steps=args.gn_steps,
        max_cg_iters=args.cg_iters, gamma_ridge=args.gamma_ridge, tau_init=args.tau_init, lam_ret=args.lam_ret,
        max_lm_trials=args.max_lm_trials, n_diag_probes=args.n_diag_probes, ret_chunk_elems=args.ret_chunk_elems)


def summarize_compile(res: QGN.QuietLaneGNResult, n_positions: int, dev: torch.device) -> Dict[str, Any]:
    steps = []
    for h in res.history:
        acc = next((t for t in h["trials"] if t.get("status") == "accepted"), None)
        steps.append({"step": h["step"], "subset": h["subset"], "accepted": h["accepted"], "loss0": h["loss0"],
                      "task0": h["task0"], "ret0": h["ret0"], "g_norm": h["g_norm"],
                      "cg_iters": [t.get("cg", {}).get("iters") for t in h["trials"]],
                      "accepted_trial": None if acc is None else {k: acc.get(k) for k in (
                          "tau", "alpha", "rho", "loss1", "task1", "ret1", "folded_loss", "fold_gap")}})
    return {"total_sec": res.total_sec, "total_matvecs": res.total_matvecs,
            "n_params": int(sum(v.numel() for v in res.fp32_deltas.values())), "n_span_positions": int(n_positions),
            "n_accepted": int(sum(1 for h in res.history if h["accepted"])), "steps": steps,
            "peak_mem": _peak_mem(dev), "config": res.config, "history_full": res.history}


# ================================================================================================ recipient-only band choice
def best_window(per_layer: Dict[int, float], width: int, n_layers: int,
                starts: Optional[Sequence[int]] = None) -> Tuple[Tuple[int, ...], Dict[str, float]]:
    """Highest-scoring contiguous window of `width` layers (ties -> earliest start)."""
    cand = [int(s) for s in (range(n_layers - width + 1) if not starts else starts) if 0 <= int(s) <= n_layers - width]
    if not cand:
        raise ValueError(f"no contiguous {width}-layer window fits in {n_layers} layers (starts={starts})")
    scores = {f"{s}-{s + width - 1}": float(sum(per_layer.get(l, 0.0) for l in range(s, s + width))) for s in cand}
    best = max(cand, key=lambda s: (scores[f"{s}-{s + width - 1}"], -s))
    return tuple(range(best, best + width)), scores


def score_bands(m_init, mR, span_batches: Sequence[SpanBatch], ret_batches, cfg: QGN.QuietLaneGNConfig, width: int,
                mode: str = "diag", starts: Optional[Sequence[int]] = None, chunk_elems: int = 1 << 24,
                log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Recipient-only band choice at delta=0: quiet lanes in EVERY layer, predicted GN reduction per window.
    diag: 0.5 sum_b |g_b|^2 / ((1 + tau) s_b) over the window's write blocks (block-Jacobi s_b, Hutchinson);
    cg  : 0.5 g_W^T (H + tau S)^-1 g_W by PCG restricted to the window's write blocks.
    At delta=0 only the write blocks (o_proj / down_proj appended columns) have non-zero gradient."""
    n_layers = int(mR.config.num_hidden_layers)
    prob = AnswerSpanKLProblem(m_init, mR, span_batches, ret_batches,
                               dataclasses.replace(cfg, active_layers=tuple(range(n_layers))), chunk_elems=chunk_elems)
    idxs = prob.active_indices("out")
    loss0, task0, _, _, g_list, _ = prob.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
    scales = prob.estimate_block_jacobi_scales(idxs)
    tau = float(cfg.tau_init)
    layer_of = [int(prob.block_names[i].split(".")[0][1:]) for i in idxs]
    per_layer = {l: 0.0 for l in range(n_layers)}
    per_block: Dict[str, float] = {}
    for j, i in enumerate(idxs):
        v = 0.5 * float(g_list[j].pow(2).sum().item()) / ((1.0 + tau) * scales[j])
        per_block[prob.block_names[i]] = v
        per_layer[layer_of[j]] += v
    band, scores = best_window(per_layer, width, n_layers, starts)
    rec: Dict[str, Any] = {"mode": mode, "width": width, "tau": tau, "loss0": loss0, "task0": task0,
                           "per_layer_diag": per_layer, "per_block_diag": per_block, "window_scores_diag": scores,
                           "band_diag": list(band)}
    if mode == "cg":
        cg_scores: Dict[str, float] = {}
        for key in scores:
            s0, s1 = (int(x) for x in key.split("-"))
            sub = [j for j, l in enumerate(layer_of) if s0 <= l <= s1]
            sidx, gs, sc = [idxs[j] for j in sub], [g_list[j] for j in sub], [scales[j] for j in sub]

            def _mv(v_in, _sidx=sidx, _sc=sc):
                hv = prob.exact_ggn_vp(_sidx, v_in, include_ridge=True)
                for q, s_ in enumerate(_sc):
                    hv[q].add_(v_in[q], alpha=tau * s_)
                return hv

            sol, info = QGN.solve_pcg(_mv, [-x for x in gs], [1.0 / ((1.0 + tau) * x) for x in sc],
                                      rtol=cfg.cg_rtol, max_iters=cfg.max_cg_iters)
            cg_scores[key] = -0.5 * QGN._dot_list(gs, sol)
            log(f"    [auto-band cg] L{key}: pred={cg_scores[key]:.6f} cg={info['iters']}({info['exit']})")
        best_key = max(cg_scores, key=lambda k_: (cg_scores[k_], -int(k_.split("-")[0])))
        s0, s1 = (int(x) for x in best_key.split("-"))
        band = tuple(range(s0, s1 + 1))
        rec["window_scores_cg"] = cg_scores
    rec["band"] = list(band)
    rec["matvecs"] = prob.matvec_count
    del prob
    _free()
    return rec


# ================================================================================================ KL matching / stats
def kl_match_alpha_per_domain(measure: Callable[[float], Dict[str, float]], target: Dict[str, float],
                              tol: float = 0.10, alpha_max: float = 8.0, iters: int = 12) -> Dict[str, Any]:
    """Bisect the delta scale alpha so the BINDING domain sits at its target (max_d KL_d / target_d = 1 +/- tol), then
    report every domain separately. `all_domains_within_tol` is the Astra matched criterion (each domain within tol);
    when it is False the arms have no common operating point on this 1-D path and the comparison is UNRESOLVED."""
    tgt = {g: max(float(v), 1e-12) for g, v in target.items()}
    trace: List[Dict[str, float]] = []
    best: Dict[str, Any] = {}

    def ev(al: float) -> float:
        k = {g: float(v) for g, v in measure(float(al)).items()}
        r = max(k[g] / tgt[g] for g in tgt)
        trace.append({"alpha": float(al), "ratio_max": r, **{f"kl_{g}": k[g] for g in tgt}})
        if not best or abs(r - 1.0) < abs(best["ratio"] - 1.0):
            best.update(alpha=float(al), ratio=r, kl=k)
        return r

    def ok(r: float) -> bool:
        return abs(r - 1.0) <= tol

    r = ev(1.0)
    reason = "alpha1"
    if not ok(r):
        if r > 1.0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = 1.0, 1.0
            while r < 1.0 and hi < alpha_max and not ok(r):
                lo, hi = hi, min(2.0 * hi, alpha_max)
                r = ev(hi)
        if not ok(r) and r > 1.0:
            for _ in range(int(iters)):
                mid = 0.5 * (lo + hi)
                r = ev(mid)
                if ok(r):
                    break
                if r < 1.0:
                    lo = mid
                else:
                    hi = mid
        reason = "bisect"
    matched = ok(best["ratio"])
    rel = {g: best["kl"][g] / tgt[g] - 1.0 for g in tgt}
    return {"alpha": best["alpha"], "ratio_max": best["ratio"], "kl": best["kl"], "target": dict(target), "tol": tol,
            "matched_binding_domain": bool(matched), "rel_err_by_domain": rel,
            "all_domains_within_tol": bool(matched and all(abs(v) <= tol for v in rel.values())),
            "reason": reason if matched else ("unreachable_below_target" if best["ratio"] < 1.0 else "not_converged"),
            "trace": trace}


def paired_stats(a: Sequence[bool], b: Sequence[bool], n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    a_, b_ = np.asarray(a, bool), np.asarray(b, bool)
    if a_.shape != b_.shape or a_.size == 0:
        raise ValueError(f"paired_stats needs equal non-empty vectors, got {a_.shape} vs {b_.shape}")
    d = H.paired_bootstrap_diff(a_, b_, n_boot=n_boot, seed=seed)
    return {"a": float(a_.mean()), "b": float(b_.mean()), "diff": d["diff"], "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"],
            "p_boot_le0": d["p_boot_le0"], "mcnemar": H.mcnemar_exact(a_, b_), "n": int(a_.size)}


def compare_rows(srec: Dict[str, Any], row_a: str, row_b: str, metrics: Sequence[str], n_boot: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"a": row_a, "b": row_b}
    ia, ib = srec["rows"][row_a]["items"], srec["rows"][row_b]["items"]
    for m in metrics:
        if m in ia and m in ib and len(ia[m]) == len(ib[m]) and len(ia[m]) > 0:
            out[m] = paired_stats(unbits(ia[m]), unbits(ib[m]), n_boot=n_boot)
    return out


# ================================================================================================ deployment verification
def verify_promoted_model(mod, mR, tok, ck_dir: str, keep: bool = False) -> Dict[str, Any]:
    """Phase D `verify_quiet_lane_deployment` (bit-identical base slices, 0.0 offline-reload logit diff, 0-bit /
    0.0-logit slice rollback) + an explicit reload check: stock Qwen3ForCausalLM class, no auto_map / custom code,
    hook counts (reloaded, in-memory, untouched stock reference)."""
    from transformers import AutoModelForCausalLM, Qwen3ForCausalLM
    v = dict(verify_quiet_lane_deployment(mod, mR, tok, ck_dir))
    try:
        re_m = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=next(mod.parameters()).dtype, local_files_only=True)
        with open(os.path.join(ck_dir, "config.json")) as f:
            cj = json.load(f)
        v["reload_class_checked"] = type(re_m).__name__
        v["reload_is_stock_qwen3"] = bool(type(re_m) is Qwen3ForCausalLM)
        v["reload_hooks_total"] = int(H.count_hooks(re_m)["total"])
        v["inmemory_hooks_total"] = int(H.count_hooks(mod)["total"])
        v["stock_reference_hooks_total"] = int(H.count_hooks(mR)["total"])
        v["config_has_auto_map"] = bool("auto_map" in cj)
        v["config_architectures"] = cj.get("architectures")
        del re_m
    finally:
        if not keep and os.path.isdir(ck_dir):
            shutil.rmtree(ck_dir)
    v["zero_hooks"] = bool(v.get("reload_hooks_total") == 0 and v.get("inmemory_hooks_total") == 0)
    v["hooks_no_more_than_stock"] = bool(v.get("reload_hooks_total", 1) <= v.get("stock_reference_hooks_total", 0)
                                         and v.get("inmemory_hooks_total", 1) <= v.get("stock_reference_hooks_total", 0))
    v["all_pass_extended"] = bool(v.get("all_pass") and v.get("reload_is_stock_qwen3")
                                  and not v.get("config_has_auto_map") and v["hooks_no_more_than_stock"])
    return v


# ================================================================================================ F3b: variable tracking
VT_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"          # no I / O (confusable with 1 / 0)
VT_DIGITS = "23456789"                           # no 0 / 1
VT_ALNUM = VT_LETTERS + VT_DIGITS
VT_SUBJECTS = ("The old ferryman", "A quiet librarian", "The village baker", "Our neighbour", "The night guard",
               "A young violinist", "The harbour pilot", "The museum curator", "A travelling tinker",
               "The orchard keeper", "The weaver", "A retired sailor", "The schoolteacher", "The blacksmith",
               "A cheerful postman", "The innkeeper", "The gardener", "A patient potter", "The miller",
               "The clockmaker")
VT_VERBS = ("carried", "repaired", "painted", "noticed", "polished", "described", "measured", "sketched",
            "collected", "inspected", "moved", "wrapped", "admired", "cleaned", "borrowed", "returned",
            "photographed", "counted", "sorted", "mended")
VT_OBJECTS = ("a wooden crate", "the copper kettle", "an old lantern", "the red bicycle", "a basket of pears",
              "the garden gate", "a stack of parcels", "the brass compass", "a woollen blanket", "the iron anchor",
              "a jar of honey", "the stone bench", "a box of candles", "the blue umbrella", "a coil of rope",
              "the oak table", "a bundle of firewood", "the silver spoon", "a clay pot", "the broken clock")
VT_TAILS = ("before sunrise", "after the rain", "near the market", "beside the river", "during the festival",
            "at the edge of town", "on a windy afternoon", "under the bridge", "behind the bakery",
            "in the late evening", "while the bells rang", "by the old mill", "after supper", "on the quiet road",
            "at the harbour")
VT_HEADER = ("The text below hides variable assignments of the form VAR NAME = VALUE or VAR NAME = VAR OTHER among "
             "unrelated sentences. Trace each chain of assignments to answer the question at the end.\n\n")
_VT_STMT_RE = re.compile(r"VAR ([A-Z]{4}) = (?:VAR ([A-Z]{4})|([A-Z0-9]{5}))\.")


def approx_token_count(s: str) -> int:
    return max(1, len(s) // 4)


def _vt_name(rng: random.Random, used: set) -> str:
    while True:
        s = "".join(rng.choice(VT_LETTERS) for _ in range(4))
        if s not in used and not s.startswith("VAR"):
            used.add(s)
            return s


def _vt_value(rng: random.Random, used: set) -> str:
    """5-char alphanumeric value with 2-3 digits (always several BPE tokens)."""
    while True:
        s = "".join(rng.choice(VT_ALNUM) for _ in range(5))
        if 2 <= sum(c in VT_DIGITS for c in s) <= 3 and s not in used:
            used.add(s)
            return s


def _vt_chain(names: Sequence[str], value: str) -> List[str]:
    return [f"VAR {names[0]} = {value}."] + [f"VAR {names[j]} = VAR {names[j - 1]}." for j in range(1, len(names))]


def _vt_filler(rng: random.Random) -> str:
    return f"{rng.choice(VT_SUBJECTS)} {rng.choice(VT_VERBS)} {rng.choice(VT_OBJECTS)} {rng.choice(VT_TAILS)}."


def _vt_assemble(prefix: str, stmts: Sequence[str], filler: Sequence[str], slots: Sequence[int], question: str) -> str:
    body: List[str] = []
    si = 0
    for pos in range(len(filler) + 1):
        while si < len(stmts) and slots[si] <= pos:
            body.append(stmts[si])
            si += 1
        if pos < len(filler):
            body.append(filler[pos])
    body.extend(stmts[si:])
    paras = [" ".join(body[k:k + 6]) for k in range(0, len(body), 6)]
    return prefix + "\n\n".join(paras) + "\n\n" + question


def make_vartrack_item(rng: random.Random, target_tokens: int, count_tokens: Callable[[str], int],
                       hops: Tuple[int, int] = (3, 5), n_distractors: int = 3,
                       distractor_hops: Tuple[int, int] = (1, 5)) -> Dict[str, Any]:
    """One RULER-style variable-tracking prompt: a one-shot example, then a `hops`-hop query chain and
    `n_distractors` distractor chains (own values) whose statements keep their chain order, are interleaved, and are
    scattered through filler paragraphs; the prompt is trimmed to <= target_tokens (when the structure fits)."""
    used_n: set = set()
    used_v: set = set()
    dn = [_vt_name(rng, used_n) for _ in range(3)]
    dv = _vt_value(rng, used_v)
    demo = ("Example:\n" + " ".join(_vt_chain(dn, dv)) +
            f"\nQuestion: What is the value of VAR {dn[-1]}? Answer: {dv}\n\nText:\n")
    h = rng.randint(int(hops[0]), int(hops[1]))
    main = [_vt_name(rng, used_n) for _ in range(h + 1)]
    value = _vt_value(rng, used_v)
    chains = [_vt_chain(main, value)]
    for _ in range(int(n_distractors)):
        hd = rng.randint(int(distractor_hops[0]), int(distractor_hops[1]))
        chains.append(_vt_chain([_vt_name(rng, used_n) for _ in range(hd + 1)], _vt_value(rng, used_v)))
    queues = [list(c) for c in chains]
    stmts: List[str] = []
    while any(queues):
        k = rng.choices(range(len(queues)), weights=[len(q) for q in queues])[0]
        stmts.append(queues[k].pop(0))
    question = f"Question: What is the value of VAR {main[-1]}? Answer:"
    prefix = VT_HEADER + demo
    budget = int(target_tokens) - count_tokens(prefix + " ".join(stmts) + "\n\n" + question)
    filler: List[str] = []
    acc = 0
    while acc < budget:
        s = _vt_filler(rng)
        filler.append(s)
        acc += count_tokens(" " + s)
    per = max(1.0, acc / max(len(filler), 1))
    slots = sorted(rng.randint(0, len(filler)) for _ in stmts)
    prompt = _vt_assemble(prefix, stmts, filler, slots, question)
    n_tok = count_tokens(prompt)
    for _ in range(64):
        if n_tok <= int(target_tokens) or not filler:
            break
        k = min(len(filler), max(1, int(math.ceil((n_tok - int(target_tokens)) / per))))
        filler = filler[:len(filler) - k]
        slots = [min(s, len(filler)) for s in slots]
        prompt = _vt_assemble(prefix, stmts, filler, slots, question)
        n_tok = count_tokens(prompt)
    return {"prompt": prompt, "target": value, "hops": h, "query_var": main[-1], "n_chains": len(chains),
            "n_statements": len(stmts), "n_filler": len(filler), "target_tokens": int(target_tokens),
            "n_tokens": int(n_tok)}


def make_vartrack_items(n: int, seed: int, target_tokens: Any, count_tokens: Optional[Callable[[str], int]] = None,
                        hops: Tuple[int, int] = (3, 5), n_distractors: int = 3,
                        id_prefix: str = "VT") -> List[Dict[str, Any]]:
    """Deterministic item set; `target_tokens` is an int or an inclusive (lo, hi) range drawn per item."""
    seed = check_seed(seed, f"vartrack {id_prefix}")
    count = count_tokens or approx_token_count
    items = []
    for i in range(int(n)):
        rng = random.Random(seed * 1_000_003 + i)
        if isinstance(target_tokens, (tuple, list)):
            L = rng.randint(int(target_tokens[0]), int(target_tokens[1]))
        else:
            L = int(target_tokens)
        it = make_vartrack_item(rng, L, count, hops=hops, n_distractors=n_distractors)
        if vt_resolve(it["prompt"], it["query_var"]) != it["target"]:
            raise RuntimeError(f"vartrack generator inconsistency at seed {seed} item {i}")
        it.update({"id": f"{id_prefix}-{i:04d}", "seed": seed, "index": i})
        items.append(it)
    return items


def vt_resolve(text: str, var: str) -> Optional[str]:
    """Independent resolver: parse every assignment after the one-shot example and follow the chain from `var`."""
    tail = text.split("Text:\n", 1)[-1]
    env: Dict[str, Tuple[str, str]] = {}
    for m in _VT_STMT_RE.finditer(tail):
        env[m.group(1)] = ("ref", m.group(2)) if m.group(2) else ("val", m.group(3))
    cur, seen = var, set()
    while cur in env and cur not in seen:
        seen.add(cur)
        kind, x = env[cur]
        if kind == "val":
            return x
        cur = x
    return None


def vt_extract(text: str) -> str:
    line = (text or "").strip().split("\n")[0].strip()
    if not line:
        return ""
    return line.split()[0].strip(".,;:!?\"'`()[]{}")


def vt_is_correct(text: str, target: str) -> bool:
    return vt_extract(text) == target


# ================================================================================================ F3c: GSM8K / SVAMP
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
_NUM_RE = r"-?\d[\d,]*(?:\.\d+)?"


def _clean_num(s: Any) -> Optional[float]:
    t = str(s).replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _boxed_contents(text: str) -> List[str]:
    out: List[str] = []
    i = 0
    while True:
        j = text.find("\\boxed", i)
        if j < 0:
            break
        k = text.find("{", j)
        if k < 0:
            break
        depth, end = 0, None
        for p in range(k, len(text)):
            if text[p] == "{":
                depth += 1
            elif text[p] == "}":
                depth -= 1
                if depth == 0:
                    end = p
                    break
        if end is None:
            break
        out.append(text[k + 1:end])
        i = end + 1
    return out


def extract_answer(text: str) -> Optional[float]:
    """Last \\boxed{...} number, else 'answer is X', else '#### X', else the last number in the text."""
    if not text:
        return None
    for cand in reversed(_boxed_contents(text)):
        nums = re.findall(_NUM_RE, cand.replace("{,}", ","))
        if nums:
            v = _clean_num(nums[0])
            if v is not None:
                return v
    for pat in (r"answer is[^0-9\-]{0,24}(" + _NUM_RE + ")", r"####\s*\$?(" + _NUM_RE + ")"):
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            v = _clean_num(m[-1])
            if v is not None:
                return v
    nums = re.findall(_NUM_RE, text)
    return _clean_num(nums[-1]) if nums else None


def answers_match(pred: Optional[float], gold: Optional[float]) -> bool:
    if pred is None or gold is None:
        return False
    return abs(float(pred) - float(gold)) <= 1e-6 * max(1.0, abs(float(gold)))


def gsm8k_reference_solution(answer_field: str) -> str:
    """GSM8K reference rationale without calculator annotations, ending in the boxed format the prompt asks for."""
    body, _, final = str(answer_field).rpartition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    final = final.strip().replace(",", "")
    return (body + "\n" if body else "") + f"The final answer is \\boxed{{{final}}}."


def _read_json_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    if txt.lstrip().startswith("["):
        return list(json.loads(txt))
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


def _norm_gsm8k(rows: Sequence[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q, ans = str(r.get("question", "")).strip(), str(r.get("answer", ""))
        gold = _clean_num(ans.split("####")[-1]) if "####" in ans else None
        if q and gold is not None:
            out.append({"id": f"gsm8k/{split}/{i:05d}", "question": q, "gold": gold,
                        "solution": gsm8k_reference_solution(ans)})
    return out


def _norm_svamp(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = r.get("question_concat") or " ".join(str(r[k]).strip() for k in ("Body", "Question") if r.get(k)) \
            or r.get("question") or ""
        gold = _clean_num(r.get("Answer", r.get("answer", "")))
        if str(q).strip() and gold is not None:
            out.append({"id": f"svamp/{r.get('ID', r.get('id', i))}", "question": str(q).strip(), "gold": gold})
    return out


def load_gsm8k(path: str = "", hf_id: str = "openai/gsm8k",
               local_only: bool = False) -> Tuple[Optional[Dict[str, List[Dict[str, Any]]]], str]:
    """(data, source) with data = {"train": [...], "test": [...]}, or (None, reason) — never raises."""
    if path:
        if os.path.isdir(path):
            tr, te = os.path.join(path, "train.jsonl"), os.path.join(path, "test.jsonl")
        elif "," in path:
            tr, te = (p.strip() for p in path.split(",", 1))
        else:
            if not os.path.isfile(path):
                return None, f"--gsm8k-jsonl {path}: no such file"
            rows = _read_json_rows(path)
            if rows and "split" in rows[0]:
                return ({"train": _norm_gsm8k([r for r in rows if r.get("split") == "train"], "train"),
                         "test": _norm_gsm8k([r for r in rows if r.get("split") == "test"], "test")}, f"json:{path}")
            return None, (f"--gsm8k-jsonl {path}: expected a directory holding train.jsonl + test.jsonl, "
                          f"'TRAIN.jsonl,TEST.jsonl', or rows carrying a 'split' field")
        for p in (tr, te):
            if not os.path.isfile(p):
                return None, f"--gsm8k-jsonl: missing {p}"
        return {"train": _norm_gsm8k(_read_json_rows(tr), "train"),
                "test": _norm_gsm8k(_read_json_rows(te), "test")}, f"json:{tr},{te}"
    try:
        if local_only:
            os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        import datasets  # noqa: WPS433 (optional dependency)
        ds = datasets.load_dataset(hf_id, "main")
        return {"train": _norm_gsm8k(list(ds["train"]), "train"),
                "test": _norm_gsm8k(list(ds["test"]), "test")}, f"hf:{hf_id}"
    except Exception as e:  # noqa: BLE001 - offline / package missing -> clean skip
        return None, (f"GSM8K unavailable ({type(e).__name__}: {str(e)[:200]}). Offline? Pass --gsm8k-jsonl DIR with "
                      f"train.jsonl + test.jsonl from github.com/openai/grade-school-math (grade_school_math/data).")


def load_svamp(path: str = "", hf_id: str = "ChilleD/SVAMP",
               local_only: bool = False) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    if path:
        if not os.path.isfile(path):
            return None, f"--svamp-jsonl {path}: no such file"
        return _norm_svamp(_read_json_rows(path)), f"json:{path}"
    try:
        if local_only:
            os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        import datasets  # noqa: WPS433
        ds = datasets.load_dataset(hf_id)
        rows: List[Dict[str, Any]] = []
        for split in sorted(ds.keys()):
            rows += list(ds[split])
        return _norm_svamp(rows), f"hf:{hf_id}"
    except Exception as e:  # noqa: BLE001
        return None, (f"SVAMP unavailable ({type(e).__name__}: {str(e)[:200]}); pass --svamp-jsonl FILE "
                      f"(SVAMP.json array or jsonl with Body/Question/Answer)")


def math_prompt(tok, question: str, style: str = "chat") -> str:
    content = f"{question.strip()}\n{MATH_INSTRUCTION}"
    if style == "chat" and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": content}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"Question: {content}\nAnswer:"


def stop_token_ids(tok, chat: bool) -> List[int]:
    """Terminators: <|im_end|> first for chat prompts (used to close LABEL-ONLY spans), then eos / <|endoftext|>."""
    cands: List[Any] = []
    if chat:
        cands.append(tok.convert_tokens_to_ids("<|im_end|>"))
    cands += [getattr(tok, "eos_token_id", None), tok.convert_tokens_to_ids("<|endoftext|>")]
    unk = getattr(tok, "unk_token_id", None)
    out: List[int] = []
    for c in cands:
        if isinstance(c, int) and c >= 0 and c != unk and c not in out:
            out.append(c)
    return out


# ================================================================================================ greedy generation
@torch.no_grad()
def greedy_generate(model, tok, prompt_ids: Sequence[Sequence[int]], max_new_tokens: int, bs: int,
                    stop_ids: Sequence[int] = (), stop_on_newline: bool = False) -> List[Dict[str, Any]]:
    """Greedy decode (length-sorted, left-padded batches). Each answer is cut right AFTER its first stop token (or the
    first token whose text contains a newline when stop_on_newline): {"ids", "text", "terminated"}."""
    dev = next(model.parameters()).device
    n = len(prompt_ids)
    out: List[Optional[Dict[str, Any]]] = [None] * n
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))
    stop_set = {int(s) for s in stop_ids}
    eos_arg: Any = sorted(stop_set) if stop_set else tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    nl_cache: Dict[int, bool] = {}
    for st in range(0, n, max(1, int(bs))):
        rows = order[st:st + max(1, int(bs))]
        ids, am = left_pad([prompt_ids[i] for i in rows], pad)
        gen = model.generate(input_ids=ids.to(dev), attention_mask=am.to(dev), max_new_tokens=int(max_new_tokens),
                             do_sample=False, pad_token_id=pad, eos_token_id=eos_arg)
        new = gen[:, ids.shape[1]:].tolist()
        for r, i in enumerate(rows):
            toks = [int(t) for t in new[r]]
            cut, term = len(toks), False
            for j, t in enumerate(toks):
                if t in stop_set:
                    cut, term = j + 1, True
                    break
                if stop_on_newline:
                    if t not in nl_cache:
                        nl_cache[t] = "\n" in tok.decode([t])
                    if nl_cache[t]:
                        cut, term = j + 1, True
                        break
            ans = toks[:cut]
            out[i] = {"ids": ans, "text": tok.decode(ans, skip_special_tokens=True), "terminated": term}
    return list(out)


# ================================================================================================ run context
class Ctx:
    """Shared state: models, retention / match data, the quiet-lane init, the results record and persistence."""

    def __init__(self, args, dev: torch.device):
        self.args, self.dev = args, dev
        self.t0 = time.time()
        os.makedirs(args.out_dir, exist_ok=True)
        self.out_json = os.path.join(args.out_dir, "phaseF3_results.json")
        self.delta_dir = os.path.join(args.out_dir, "deltas")
        os.makedirs(self.delta_dir, exist_ok=True)
        self.rec: Dict[str, Any] = {}
        self.tok = None
        self.mR = None
        self.donors: Dict[str, Any] = {}
        self.splits: Dict[str, List[Dict[str, str]]] = {}
        self.match_batches: Dict[str, List[GN.Batch]] = {}
        self.ret_code_prose: List[RO.RetentionGroupBatch] = []
        self.m_init = None
        self.enforce_gates = not (args.ignore_gates or (args.smoke and not args.enforce_gates))

    # ---------------------------------------------------------------- persistence
    def save(self) -> None:
        self.rec["elapsed_sec"] = round(time.time() - self.t0, 1)
        save_json_atomic(self.out_json, self.rec)

    def stage(self, name: str) -> Dict[str, Any]:
        st = self.rec.setdefault("stages", {}).setdefault(name, {})
        st.setdefault("status", "pending")
        st.setdefault("rows", {})
        st.setdefault("arms", {})
        return st

    def delta_path(self, tag: str) -> str:
        return os.path.join(self.delta_dir, f"{tag}.pt")

    def load_deltas(self, tag: str) -> Dict[str, torch.Tensor]:
        return torch.load(self.delta_path(tag), map_location="cpu")["deltas"]

    def fold(self, deltas: Dict[str, torch.Tensor], alpha: float):
        return QGN.fold_scaled_deltas(self.m_init, deltas, float(alpha))

    # ---------------------------------------------------------------- donors (offloaded to CPU while compiling)
    def donor(self, key: str):
        m = self.donors[key]
        if self.args.offload_donors and self.dev.type == "cuda":
            moved = False
            for k2, m2 in self.donors.items():
                if k2 != key and next(m2.parameters()).device.type != "cpu":
                    m2.to("cpu")
                    moved = True
            if moved:
                _free()
        if next(m.parameters()).device.type != self.dev.type:
            m.to(self.dev)
        return m

    def offload_donors(self) -> None:
        if self.args.offload_donors and self.dev.type == "cuda":
            for m in self.donors.values():
                if next(m.parameters()).device.type != "cpu":
                    m.to("cpu")
            _free()

    # ---------------------------------------------------------------- retention / KL
    @torch.no_grad()
    def match_kl(self, mod) -> Dict[str, float]:
        """Per-domain mean token KL(stock || mod) on the fit-disjoint MATCH split (stock recomputed on the fly)."""
        dev = next(mod.parameters()).device
        ref_dev = next(self.mR.parameters()).device
        res: Dict[str, float] = {}
        for g, batches in self.match_batches.items():
            num, den = 0.0, 0
            for ids, am in batches:
                lp = F.log_softmax(mod(ids.to(dev), attention_mask=am.to(dev), use_cache=False)
                                   .logits[:, :-1, :].float(), dim=-1)
                lr = F.log_softmax(self.mR(ids.to(ref_dev), attention_mask=am.to(ref_dev), use_cache=False)
                                   .logits[:, :-1, :].float(), dim=-1).to(dev)
                am_d = am.to(dev)
                vm = am_d[:, :-1].bool() & am_d[:, 1:].bool()
                kl = (lr.exp() * (lr - lp)).sum(-1)[vm]
                num += float(kl.sum().item())
                den += int(kl.numel())
                del lp, lr, kl
            res[g] = num / max(den, 1)
        return res

    def retention_metrics(self, mod) -> Dict[str, Any]:
        a = self.args
        out: Dict[str, Any] = {}
        for g in ("code", "prose"):
            r = H.eval_retention_pair(mod, self.mR, self.tok, self.splits[f"{g}_test"][:a.n_ret_test],
                                      bs=max(1, a.ret_bs), max_length=a.max_len)
            b = H.retention_bootstrap(r, n_boot=min(2000, a.n_boot))
            out.update({f"{g}_kl": r["kl_mean"], f"{g}_p99": r["kl_p99"], f"{g}_ppl": r["ppl_ratio"],
                        f"{g}_kl_ci": list(b["kl_mean_ci"]), f"{g}_ppl_ci": list(b["ppl_ratio_ci"])})
        out["match_kl"] = self.match_kl(mod)
        out["retention_limits_ok"] = bool(all(out[f"{g}_kl"] <= 0.02 and out[f"{g}_p99"] <= 0.15
                                              and out[f"{g}_ppl"] <= 1.05 for g in ("code", "prose")))
        return out

    def kl_match(self, fold_fn: Callable[[float], Any], target: Dict[str, float],
                 tol: Optional[float] = None) -> Dict[str, Any]:
        a = self.args

        def measure(al: float) -> Dict[str, float]:
            m = fold_fn(al)
            k = self.match_kl(m)
            del m
            _free()
            return k
        return kl_match_alpha_per_domain(measure, {"code": float(target["code"]), "prose": float(target["prose"])},
                                         tol=a.kl_tol if tol is None else float(tol), alpha_max=a.km_alpha_max,
                                         iters=a.km_iters)

    # ---------------------------------------------------------------- rows / band
    def record_row(self, srec: Dict[str, Any], row: str, met: Dict[str, Any], items: Dict[str, str],
                   extra: Optional[Dict[str, Any]] = None) -> None:
        srec["rows"][row] = {"metrics": met, "items": items, **(extra or {})}
        self.save()
        parts = []
        for k, v in met.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or k.endswith(("_p99", "_ppl")):
                continue
            parts.append(f"{k}={v:.4f}" if k.endswith("_kl") else f"{k}={v:.3f}")
        mk = met.get("match_kl")
        if isinstance(mk, dict):
            parts.append(f"matchKL(c/p)={mk.get('code', float('nan')):.4f}/{mk.get('prose', float('nan')):.4f}")
        print(f"  [{row:32s}] " + " ".join(parts), flush=True)

    def choose_band(self, srec: Dict[str, Any], span_batches: Sequence[SpanBatch], ret) -> Tuple[int, ...]:
        a = self.args
        if srec.get("band", {}).get("chosen"):
            return tuple(int(l) for l in srec["band"]["chosen"])
        default = parse_band(a.band)
        info: Dict[str, Any] = {"default": list(default), "auto": bool(a.auto_band)}
        band = default
        if a.auto_band:
            width = int(a.band_width) if a.band_width > 0 else len(default)
            try:
                sc = score_bands(self.m_init, self.mR, span_batches, ret, gn_config(a, default), width=width,
                                 mode=a.auto_band_mode, starts=parse_int_list(a.auto_band_starts) or None,
                                 chunk_elems=a.span_chunk_elems)
                band = tuple(sc["band"])
                info["scores"] = sc
            except Exception as e:  # noqa: BLE001 - auto-band is advisory; fall back cleanly and record why
                info["auto_band_error"] = f"{type(e).__name__}: {e}"
                band = default
                print(f"[auto-band] failed ({type(e).__name__}: {e}); falling back to L{default[0]}..L{default[-1]}",
                      flush=True)
                _free()
        info["chosen"] = list(band)
        srec["band"] = info
        self.save()
        print(f"[band] L{band[0]}..L{band[-1]} ({'auto' if a.auto_band else 'fixed'})", flush=True)
        return band


# ================================================================================================ stage evaluators
def f3a_eval(ctx: Ctx, mod, suite: Dict[str, List[Dict[str, Any]]], retention: bool = True,
             n_sub: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    sub = suite if not n_sub else {k: v[:n_sub] for k, v in suite.items()}
    P = H.evaluate_arm(mod, ctx.tok, sub, ref_mod=None, bs=ctx.args.eval_bs, splits=HOP_SPLITS)
    met: Dict[str, Any] = {HOP_METRIC[k]: float(np.mean(P[k]["correct"])) for k in HOP_METRIC}
    items = {HOP_METRIC[k]: bits(P[k]["correct"]) for k in HOP_METRIC}
    if retention:
        met.update(ctx.retention_metrics(mod))
    return met, items


def vt_eval(mod, tok, items: Sequence[Dict[str, Any]], prompt_ids: Sequence[Sequence[int]], max_new: int,
            gen_bs: int) -> Dict[str, Any]:
    L = max(len(p) for p in prompt_ids)
    bs = max(1, int(gen_bs) * 1024 // max(1024, L))
    gens = greedy_generate(mod, tok, prompt_ids, max_new, bs, stop_ids=stop_token_ids(tok, chat=False),
                           stop_on_newline=True)
    correct = np.array([vt_is_correct(g["text"], it["target"]) for g, it in zip(gens, items)], dtype=bool)
    return {"correct": correct, "gens": gens}


def f3b_eval(ctx: Ctx, mod, sets: Dict[int, List[Dict[str, Any]]], set_ids: Dict[int, List[List[int]]],
             retention: bool = True, n_sub: Optional[int] = None,
             lengths: Optional[Sequence[int]] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    met: Dict[str, Any] = {}
    items: Dict[str, str] = {}
    for L in (lengths or list(sets)):
        its = sets[L] if not n_sub else sets[L][:n_sub]
        r = vt_eval(mod, ctx.tok, its, set_ids[L][:len(its)], ctx.args.f3b_max_new, ctx.args.gen_bs)
        met[f"acc@{L}"] = float(r["correct"].mean())
        met[f"term@{L}"] = float(np.mean([g["terminated"] for g in r["gens"]]))
        items[f"acc@{L}"] = bits(r["correct"])
    if retention:
        met.update(ctx.retention_metrics(mod))
    return met, items


def math_eval(mod, tok, items: Sequence[Dict[str, Any]], prompt_ids: Sequence[Sequence[int]], max_new: int, bs: int,
              stop_ids: Sequence[int]) -> Dict[str, Any]:
    gens = greedy_generate(mod, tok, prompt_ids, max_new, bs, stop_ids=stop_ids)
    preds = [extract_answer(g["text"]) for g in gens]
    correct = np.array([answers_match(p, it["gold"]) for p, it in zip(preds, items)], dtype=bool)
    return {"correct": correct, "gens": gens, "preds": preds}


def f3c_eval(ctx: Ctx, mod, packs: Dict[str, Any], stop_ids: Sequence[int], retention: bool = True,
             n_sub: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    a = ctx.args
    met: Dict[str, Any] = {}
    items: Dict[str, str] = {}
    for name, pack in packs.items():
        if pack is None:
            continue
        its, ids = pack
        if n_sub:
            its, ids = its[:n_sub], ids[:n_sub]
        r = math_eval(mod, ctx.tok, its, ids, a.f3c_max_new, a.f3c_gen_bs, stop_ids)
        met[name] = float(r["correct"].mean())
        met[f"{name}_term"] = float(np.mean([g["terminated"] for g in r["gens"]]))
        items[name] = bits(r["correct"])
    if retention:
        met.update(ctx.retention_metrics(mod))
    return met, items


def select_cal(args, donor_ok: Sequence[bool], stock_ok: Sequence[bool],
               n_cal: int) -> Tuple[Optional[List[int]], Dict[str, Any]]:
    """First n_cal pool items passing --cal-filter (labels only filter; they never become donor-arm targets)."""
    mask = filter_mask(args.cal_filter, donor_ok, stock_ok)
    passing = [int(i) for i in np.flatnonzero(mask)]
    info: Dict[str, Any] = {"filter": args.cal_filter, "pool_n": int(len(mask)),
                            "pool_donor_acc": float(np.mean(donor_ok)), "pool_stock_acc": float(np.mean(stock_ok)),
                            "n_pass": len(passing), "n_requested": int(n_cal)}
    sel = passing[:int(n_cal)]
    min_needed = max(2, min(int(args.min_cal), int(n_cal)))
    if len(sel) < min_needed:
        if args.smoke:
            sel = list(range(min(int(n_cal), len(mask))))
            info["filter_relaxed_for_smoke"] = True
        else:
            info["reason"] = (f"only {len(sel)} pool items pass filter {args.cal_filter!r} (< {min_needed}); "
                              f"raise --cal-pool-mult or change --cal-filter")
            return None, info
    info["n_used"] = len(sel)
    if len(sel) < int(n_cal):
        info["shortfall"] = int(n_cal) - len(sel)
    info["selected_pool_index"] = sel
    return sel, info


# ================================================================================================ the four arms of a stage
def run_arms(ctx: Ctx, stage: str, srec: Dict[str, Any], arms: Sequence[Tuple[str, List[SpanBatch]]], ret,
             band: Sequence[int], eval_fn: Callable[[Any, bool], Tuple[Dict[str, Any], Dict[str, str]]],
             curve_fn: Optional[Callable[[Any], float]], curve_metric: str, curve_n: Optional[int] = None) -> None:
    """Compile every arm (arms[0] = reference 4B-SOFT), persist its fp32 deltas + the JSON after EVERY arm, verify the
    reference deployment, KL-match each control to the reference (per-domain check), and record alpha curves for
    controls whose operating point cannot be matched in both domains."""
    a = ctx.args
    ref_tag = arms[0][0]
    for tag, sbs in arms:
        arec = srec["arms"].setdefault(tag, {"done": False})
        if arec.get("done"):
            print(f"[resume] {tag} already done", flush=True)
            continue
        n_pos = sum(int(sb.pos_t.numel()) for sb in sbs)
        print(f"\n--- {tag}: band L{band[0]}..L{band[-1]}, {n_pos} answer-span positions ---", flush=True)
        dpath = ctx.delta_path(tag)
        if a.resume and os.path.isfile(dpath):
            deltas = ctx.load_deltas(tag)
            model1 = ctx.fold(deltas, 1.0)
            arec.setdefault("compile", {})["resumed_from"] = dpath
        else:
            cfg = gn_config(a, band)
            _reset_peak(ctx.dev)
            prob = AnswerSpanKLProblem(ctx.m_init, ctx.mR, sbs, ret, cfg, chunk_elems=a.span_chunk_elems)
            res = run_gn_v2(prob, cfg, tag=tag)
            del prob
            _free()
            deltas = res.fp32_deltas
            arec["compile"] = summarize_compile(res, n_pos, ctx.dev)
            torch.save({"deltas": deltas,
                        "meta": _jsonable({"stage": stage, "tag": tag, "band": list(band), "config": res.config,
                                           "total_matvecs": res.total_matvecs, "total_sec": res.total_sec})}, dpath)
            arec["deltas_path"] = dpath
            model1 = res.model
            del res
            ctx.save()
            c = arec["compile"]
            print(f"  [{tag}] compiled in {c['total_sec']}s, {c['total_matvecs']} matvecs, {c['n_accepted']} accepted "
                  f"steps, {c['n_params']} lane scalars | mem {c['peak_mem']}", flush=True)
        met, items = eval_fn(model1, True)
        ctx.record_row(srec, tag, met, items, extra={"alpha": 1.0})
        if tag == ref_tag:
            arec["km_target"] = met["match_kl"]
            arec["row_km"] = tag
            arec["verify"] = verify_promoted_model(model1, ctx.mR, ctx.tok,
                                                   os.path.join(a.out_dir, f"ckpt_{tag}"), keep=a.keep_ckpt)
            v = arec["verify"]
            print(f"  [verify {tag}] all_pass={v.get('all_pass')} extended={v.get('all_pass_extended')} "
                  f"base_bit_identical={v.get('base_weights_100pct_bit_identical')} "
                  f"reload_diff={v.get('reload_max_logit_diff')} rollback_bits={v.get('slice_rollback_max_bit_diff')} "
                  f"class={v.get('reload_class_checked')} hooks={v.get('reload_hooks_total')}", flush=True)
        del model1
        _free()
        if tag != ref_tag:
            target = srec["arms"][ref_tag]["km_target"]
            km = ctx.kl_match(lambda al, _d=deltas: ctx.fold(_d, al), target)
            arec["kl_match"] = km
            arec["km_resolved"] = bool(km["all_domains_within_tol"])
            print(f"  [KL-match {tag}] alpha={km['alpha']:.4f} ratio={km['ratio_max']:.3f} "
                  f"rel_err={ {g: round(v, 3) for g, v in km['rel_err_by_domain'].items()} } "
                  f"all_domains_within_{km['tol']:.0%}={km['all_domains_within_tol']}", flush=True)
            if km["alpha"] == 1.0:
                arec["row_km"] = tag
            else:
                mk = ctx.fold(deltas, km["alpha"])
                met_k, items_k = eval_fn(mk, True)
                del mk
                _free()
                ctx.record_row(srec, f"{tag}@km", met_k, items_k,
                               extra={"alpha": km["alpha"], "km_all_domains_within_tol": km["all_domains_within_tol"]})
                arec["row_km"] = f"{tag}@km"
        arec["done"] = True
        ctx.save()
        del deltas
        _free()

    unresolved = [t for t, _ in arms[1:] if not srec["arms"][t].get("km_resolved", True)]
    if unresolved and curve_fn is not None:
        curves = srec.setdefault("curves", {})
        for t in [ref_tag] + unresolved:
            if t in curves:
                continue
            d = ctx.load_deltas(t)
            pts = []
            for al in a.curve_alphas:
                m = ctx.fold(d, al)
                kl = ctx.match_kl(m)
                prim = float(curve_fn(m))
                del m
                _free()
                pts.append({"alpha": float(al), "kl_code": kl["code"], "kl_prose": kl["prose"], curve_metric: prim})
            curves[t] = {"metric": curve_metric, "n_sub": a.curve_n if curve_n is None else curve_n, "points": pts}
            ctx.save()
            print(f"  [alpha-curve {t}] " + " ".join(f"a={p['alpha']:g}:{p[curve_metric]:.3f}@"
                                                     f"{p['kl_code']:.4f}/{p['kl_prose']:.4f}" for p in pts), flush=True)
        srec["matched_comparison_unresolved_for"] = unresolved


def control_comparisons(srec: Dict[str, Any], ref_tag: str, controls: Sequence[str], metrics: Sequence[str],
                        n_boot: int) -> Dict[str, Any]:
    comps: Dict[str, Any] = {}
    for c in controls:
        arec = srec["arms"].get(c, {})
        if not arec.get("done"):
            continue
        row_km = arec.get("row_km", c)
        res = compare_rows(srec, ref_tag, row_km, metrics, n_boot)
        res["km_resolved"] = bool(arec.get("km_resolved", True))
        comps[f"{ref_tag}_vs_{row_km}"] = res
        if row_km != c:
            comps[f"{ref_tag}_vs_{c}(alpha=1)"] = compare_rows(srec, ref_tag, c, metrics, n_boot)
    return comps


# ================================================================================================ F3a — HOP2
def make_hop_suite(n: int, seeds: Sequence[int], tag: str) -> Dict[str, List[Dict[str, Any]]]:
    s10, s9, s1 = (check_seed(s, f"{tag} eval") for s in seeds)
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(n, 10, 2, s10)
    p9, t9, v9, _, _ = H.make_hop2_sealed(n, 9, 5, s9)
    p1, t1, v1, _, _ = H.make_hop2_sealed(n, 10, 2, s1, one_hop=True)
    return {"HOP2_10KV_SEALED": H._hop_items(f"{tag}10", p10, t10, v10),
            "HOP2_EDGE_FLIP_SEALED": H._hop_items(f"{tag}F", fp10, ft10, v10),
            "HOP2_9KV_5s_SEALED": H._hop_items(f"{tag}9", p9, t9, v9),
            "HOP1_RETENTION_SEALED": H._hop_items(f"{tag}1", p1, t1, v1)}


def _stage_done(ctx: Ctx, srec: Dict[str, Any], name: str) -> Optional[str]:
    if ctx.args.resume and srec.get("status") in ("done", "killed_prefit", "failed", "skipped"):
        print(f"[resume] {name} already {srec['status']} -> {srec.get('verdict')}", flush=True)
        return str(srec.get("verdict", srec["status"]).upper())
    return None


def _fail(ctx: Ctx, srec: Dict[str, Any], reason: str, **extra: Any) -> str:
    srec.update(status="failed", verdict="FAILED", fail_reason=reason, **extra)
    ctx.save()
    print(f"[FAILED] {reason}", flush=True)
    return "FAILED"


def stage_f3a(ctx: Ctx) -> str:
    a, tok = ctx.args, ctx.tok
    srec = ctx.stage("f3a")
    done = _stage_done(ctx, srec, "f3a")
    if done:
        return done
    t_stage = time.time()
    srec["status"] = "running"
    print("\n=== F3a: HOP2 via donor answer-logit KL (Qwen3-4B -> Qwen3-0.6B) ===", flush=True)
    eval_seeds = (F3A_SEEDS["eval_10kv"], F3A_SEEDS["eval_9kv5s"], F3A_SEEDS["eval_1hop"])
    suite = make_hop_suite(a.n_eval, eval_seeds, "F3A")
    cal_seed = check_seed(F3A_SEEDS["cal"], "f3a calibration pool")
    guard_seed = check_seed(F3A_SEEDS["guard"], "f3a one-hop guard")
    pool_n = int(a.n_cal) * int(a.cal_pool_mult)
    pp, ptg, pv, _, _ = H.make_hop2_sealed(pool_n, 10, 2, cal_seed)
    pool = H._hop_items("F3AC", pp, ptg, pv)
    p_guard, _, _, _, _ = H.make_hop2_sealed(a.n_guard, 10, 2, guard_seed, one_hop=True)
    eval_prompts = {it["prompt"] for k in HOP_SPLITS for it in suite[k]}
    overlap = sum(p in eval_prompts for p in pp) + sum(p in eval_prompts for p in p_guard)
    if overlap:
        raise RuntimeError(f"F3a calibration/guard prompts overlap the eval set ({overlap} prompts)")
    srec["config"] = {"eval_seeds": list(eval_seeds), "n_eval": a.n_eval, "cal_seed": cal_seed, "pool_n": pool_n,
                      "n_cal": a.n_cal, "guard_seed": guard_seed, "n_guard": len(p_guard), "cal_filter": a.cal_filter,
                      "label_smooth": a.label_smooth, "span": "single answer token at the last prompt position",
                      "lane": {"add_kv": a.add_kv, "add_mlp": a.add_mlp}, "kl_tol": a.kl_tol,
                      "go_rule": f"F3A-4B-SOFT 10KV >= {a.f3a_go_10kv} at Code/Prose KL <= {a.f3a_kl_cap}",
                      "kill_rule": f"F3A-4B-SOFT raw 10KV < {a.f3a_kill_10kv}",
                      "headline_rule": "F3A-4B-SOFT 10KV (gate row) > DONOR-1.7B 10KV"}
    ctx.save()

    def ev(mod, retention: bool = True, n_sub: Optional[int] = None):
        return f3a_eval(ctx, mod, suite, retention=retention, n_sub=n_sub)

    if "STOCK" not in srec["rows"]:
        ctx.record_row(srec, "STOCK", *ev(ctx.mR))
    for key in ("4B", "1.7B"):
        if f"DONOR-{key}" not in srec["rows"]:
            ctx.record_row(srec, f"DONOR-{key}", *ev(ctx.donor(key), retention=False))

    # ---- calibration: pool -> donor-right & stock-wrong (labels FILTER only) -> first n_cal
    d_ok = H.eval_hop2_items(ctx.donor("4B"), tok, pool, a.eval_bs)["correct"]
    s_ok = H.eval_hop2_items(ctx.mR, tok, pool, a.eval_bs)["correct"]
    sel, cal_info = select_cal(a, d_ok, s_ok, a.n_cal)
    if sel is None:
        return _fail(ctx, srec, cal_info["reason"], cal=cal_info)
    cal = [pool[i] for i in sel]
    pad = int(tok.pad_token_id)
    prompts = [tok(it["prompt"], add_special_tokens=False)["input_ids"] for it in cal]
    gold = [[tok.encode(" " + it["target"], add_special_tokens=False)[0]] for it in cal]
    T4, st4 = span_distributions(ctx.donor("4B"), prompts, gold, pad, bs=a.train_bs, chunk_elems=a.span_chunk_elems)
    T17, st17 = span_distributions(ctx.donor("1.7B"), prompts, gold, pad, bs=a.train_bs,
                                   chunk_elems=a.span_chunk_elems)
    ctx.offload_donors()
    perm = derangement(len(cal), SHUF_SEED)
    TS = [T4[j] for j in perm]
    TL, stL = span_distributions(ctx.mR, prompts, gold, pad, bs=a.train_bs, label_eps=a.label_smooth,
                                 chunk_elems=a.span_chunk_elems)
    srec["cal"] = {**cal_info, "n": len(cal), "ids": [it["id"] for it in cal], "shuf_perm": perm,
                   "targets": {"4B": st4, "1.7B": st17, "LABEL-ONLY": stL}}
    ctx.save()

    def mk(T: List[SpanTargets]) -> List[SpanBatch]:
        return build_span_batches(prompts, gold, T, pad, a.train_bs)
    arms = [("F3A-4B-SOFT", mk(T4)), ("F3A-1.7B-SOFT", mk(T17)), ("F3A-SHUF-4B", mk(TS)), ("F3A-LABEL-ONLY", mk(TL))]
    del T4, T17, TS, TL

    gi, ga = left_pad([tok(p, add_special_tokens=False)["input_ids"] for p in p_guard], pad)
    guard_b = [(gi[s:s + a.train_bs], ga[s:s + a.train_bs]) for s in range(0, gi.shape[0], a.train_bs)]
    ret = ctx.ret_code_prose + RO.prepare_retention_group_batches(ctx.mR, guard_b,
                                                                  group_names=["1hop_guard"] * len(guard_b))
    band = ctx.choose_band(srec, arms[0][1], ret)
    run_arms(ctx, "f3a", srec, arms, ret, band, eval_fn=lambda mod, retention: ev(mod, retention),
             curve_fn=lambda mod: ev(mod, retention=False, n_sub=a.curve_n)[0]["10KV"], curve_metric="10KV")
    del arms, ret
    _free()

    # ---- GO gate at Code/Prose KL <= cap (alpha-capped row when the raw arm exceeds the cap)
    ref = "F3A-4B-SOFT"
    rm = srec["rows"][ref]["metrics"]
    cap = float(a.f3a_kl_cap)
    gate_row = ref
    if max(rm["code_kl"], rm["prose_kl"]) > cap:
        gate_row = f"{ref}@kl-cap"
        if gate_row not in srec["rows"]:
            d = ctx.load_deltas(ref)
            km = ctx.kl_match(lambda al: ctx.fold(d, al), {"code": 0.9 * cap, "prose": 0.9 * cap}, tol=0.10)
            m = ctx.fold(d, km["alpha"])
            met, items = ev(m)
            del m, d
            _free()
            ctx.record_row(srec, gate_row, met, items, extra={"alpha": km["alpha"], "kl_cap_match": km})
    gm = srec["rows"][gate_row]["metrics"]
    d17 = float(srec["rows"]["DONOR-1.7B"]["metrics"]["10KV"])
    kl_ok = bool(max(gm["code_kl"], gm["prose_kl"]) <= cap)
    go = bool(kl_ok and gm["10KV"] >= a.f3a_go_10kv)
    kill = bool(rm["10KV"] < a.f3a_kill_10kv)
    M = ["10KV", "Both", "Flip", "9KV_5s", "1Hop"]
    comps = {f"{ref}_vs_STOCK": compare_rows(srec, ref, "STOCK", M, a.n_boot),
             f"{ref}_vs_DONOR-4B": compare_rows(srec, ref, "DONOR-4B", M, a.n_boot),
             f"{gate_row}_vs_DONOR-1.7B": compare_rows(srec, gate_row, "DONOR-1.7B", M, a.n_boot)}
    comps.update(control_comparisons(srec, ref, ["F3A-1.7B-SOFT", "F3A-SHUF-4B", "F3A-LABEL-ONLY"], M, a.n_boot))
    ni = H.noninferiority(unbits(srec["rows"][ref]["items"]["1Hop"]), unbits(srec["rows"]["STOCK"]["items"]["1Hop"]),
                          margin=0.05, n_boot=a.n_boot)
    verdict = "GO" if go else ("KILL" if kill else "NO-GO")
    srec["comparisons"] = comps
    srec["gate"] = {"gate_row": gate_row, "10KV": gm["10KV"], "Both": gm["Both"], "code_kl": gm["code_kl"],
                    "prose_kl": gm["prose_kl"], "kl_cap": cap, "kl_ok": kl_ok, "go_threshold": a.f3a_go_10kv,
                    "go": go, "raw_10KV": rm["10KV"], "kill_threshold": a.f3a_kill_10kv, "kill": kill,
                    "donor_1p7b_10KV": d17, "donor_4b_10KV": srec["rows"]["DONOR-4B"]["metrics"]["10KV"],
                    "headline_exceeds_1p7b_donor": bool(gm["10KV"] > d17),
                    "one_hop_noninferior_5pp": ni, "retention_limits_ok": rm.get("retention_limits_ok"),
                    "verify_all_pass": srec["arms"][ref].get("verify", {}).get("all_pass"),
                    "verify_all_pass_extended": srec["arms"][ref].get("verify", {}).get("all_pass_extended"),
                    "matched_comparison_unresolved_for": srec.get("matched_comparison_unresolved_for", [])}
    srec.update(verdict=verdict, status="done", sec=round(time.time() - t_stage, 1))
    ctx.save()
    print(f"[F3a {verdict}] gate row {gate_row}: 10KV={gm['10KV']:.3f} (GO >= {a.f3a_go_10kv}) at "
          f"Code/Prose KL {gm['code_kl']:.4f}/{gm['prose_kl']:.4f} (cap {cap}); raw 10KV={rm['10KV']:.3f}; "
          f"HEADLINE(>1.7B donor {d17:.3f})={gm['10KV'] > d17}", flush=True)
    return verdict


# ================================================================================================ F3b — variable tracking
def stage_f3b(ctx: Ctx) -> str:
    a, tok = ctx.args, ctx.tok
    srec = ctx.stage("f3b")
    done = _stage_done(ctx, srec, "f3b")
    if done:
        return done
    t_stage = time.time()
    srec["status"] = "running"
    print("\n=== F3b: in-repo RULER-style multi-hop variable tracking (4B -> 0.6B) ===", flush=True)

    def count(s: str) -> int:
        return len(tok(s, add_special_tokens=False)["input_ids"])

    def ids_of(items: Sequence[Dict[str, Any]]) -> List[List[int]]:
        return [tok(it["prompt"], add_special_tokens=False)["input_ids"] for it in items]

    lengths = parse_int_list(a.f3b_eval_tokens)
    L0 = lengths[0]
    tr = parse_int_list(a.f3b_train_tokens)
    tr_lo, tr_hi = (tr[0], tr[-1]) if tr else (L0, L0)
    hops_l = parse_int_list(a.f3b_hops)
    hops = (hops_l[0], hops_l[-1])
    gen_kw = dict(hops=hops, n_distractors=a.f3b_distractors)
    pad = int(tok.pad_token_id)
    srec["config"] = {"eval_tokens": lengths, "train_tokens": [tr_lo, tr_hi], "hops": list(hops),
                      "n_distractor_chains": a.f3b_distractors, "value_format": "5-char alphanumeric (2-3 digits)",
                      "n_eval": a.n_eval, "n_dev": a.f3b_n_dev, "n_cal": a.f3b_n_cal, "cal_filter": a.cal_filter,
                      "seeds": {"cal": F3B_CAL_SEED, "dev": F3B_DEV_SEED,
                                "eval": {str(L): f3b_eval_seed(L) for L in lengths}},
                      "span": "4B greedy answer tokens incl. the newline/EOS terminator",
                      "go_rule": f"recovery@{L0} >= 0.5 and 4B-SOFT - SHUF@km >= 0.15 and Code/Prose KL <= 0.02",
                      "kill_rule": f"recovery@{L0} < 0.25", "prefit_rule": f"DONOR-4B - STOCK >= {a.prefit_gap} on dev"}
    ctx.save()

    # ---- pre-fit kill gate on a dev set (never used for fitting or scoring)
    dev_items = make_vartrack_items(a.f3b_n_dev, F3B_DEV_SEED, L0, count, id_prefix="VTD", **gen_kw)
    if "gate_prefit" not in srec:
        dev_ids = ids_of(dev_items)
        s_dev = vt_eval(ctx.mR, tok, dev_items, dev_ids, a.f3b_max_new, a.gen_bs)["correct"]
        d_dev = vt_eval(ctx.donor("4B"), tok, dev_items, dev_ids, a.f3b_max_new, a.gen_bs)["correct"]
        gap = float(d_dev.mean() - s_dev.mean())
        srec["gate_prefit"] = {"n_dev": len(dev_items), "length": L0, "stock": float(s_dev.mean()),
                               "donor_4b": float(d_dev.mean()), "gap": gap, "threshold": a.prefit_gap,
                               "pass": bool(gap >= a.prefit_gap), "enforced": bool(ctx.enforce_gates)}
        ctx.save()
    gp = srec["gate_prefit"]
    print(f"[F3b pre-fit gate] dev@{L0}: stock={gp['stock']:.3f} donor4B={gp['donor_4b']:.3f} gap={gp['gap']:+.3f} "
          f"(need >= {a.prefit_gap}) -> {'PASS' if gp['pass'] else 'FAIL'}", flush=True)
    if not gp["pass"] and ctx.enforce_gates:
        srec.update(killed_prefit=True, status="killed_prefit", verdict="KILLED_PREFIT",
                    sec=round(time.time() - t_stage, 1))
        ctx.save()
        print("[F3b] killed before fitting (donor-stock gap < threshold)", flush=True)
        return "KILLED_PREFIT"
    srec["killed_prefit"] = False

    # ---- eval sets and calibration pool (seed-disjoint, prompt-disjoint)
    sets = {L: make_vartrack_items(a.n_eval, f3b_eval_seed(L), L, count, id_prefix=f"VT{L}", **gen_kw) for L in lengths}
    set_ids = {L: ids_of(v) for L, v in sets.items()}
    pool = make_vartrack_items(int(a.f3b_n_cal) * int(a.cal_pool_mult), F3B_CAL_SEED, (tr_lo, tr_hi), count,
                               id_prefix="VTC", **gen_kw)
    pool_ids = ids_of(pool)
    held = {it["prompt"] for v in sets.values() for it in v} | {it["prompt"] for it in dev_items}
    if any(it["prompt"] in held for it in pool):
        raise RuntimeError("F3b calibration pool overlaps dev/eval prompts")
    srec["data"] = {"eval_tokens_mean": {str(L): float(np.mean([len(x) for x in set_ids[L]])) for L in lengths},
                    "eval_tokens_max": {str(L): int(max(len(x) for x in set_ids[L])) for L in lengths},
                    "pool_tokens_mean": float(np.mean([len(x) for x in pool_ids])),
                    "pool_eval_shared_values": len({it["target"] for it in pool}
                                                   & {it["target"] for v in sets.values() for it in v})}
    ctx.save()

    def ev(mod, retention: bool = True, n_sub: Optional[int] = None, lens: Optional[Sequence[int]] = None):
        return f3b_eval(ctx, mod, sets, set_ids, retention=retention, n_sub=n_sub, lengths=lens)

    if "STOCK" not in srec["rows"]:
        ctx.record_row(srec, "STOCK", *ev(ctx.mR))
    for key in ("4B", "1.7B"):
        if f"DONOR-{key}" not in srec["rows"]:
            ctx.record_row(srec, f"DONOR-{key}", *ev(ctx.donor(key), retention=False))

    # ---- calibration: yhat = 4B greedy answer tokens (incl. terminator); labels only filter
    g4 = vt_eval(ctx.donor("4B"), tok, pool, pool_ids, a.f3b_max_new, a.gen_bs)
    gs = vt_eval(ctx.mR, tok, pool, pool_ids, a.f3b_max_new, a.gen_bs)
    sel, cal_info = select_cal(a, g4["correct"], gs["correct"], a.f3b_n_cal)
    if sel is None:
        return _fail(ctx, srec, cal_info["reason"], cal=cal_info)
    prompts = [pool_ids[i] for i in sel]
    term = stop_token_ids(tok, chat=False)
    y4 = [g4["gens"][i]["ids"] or term[:1] for i in sel]
    gold = [tok(" " + pool[i]["target"] + "\n", add_special_tokens=False)["input_ids"] for i in sel]
    T4, st4 = span_distributions(ctx.donor("4B"), prompts, y4, pad, bs=a.f3b_train_bs, chunk_elems=a.span_chunk_elems)
    T17, st17 = span_distributions(ctx.donor("1.7B"), prompts, y4, pad, bs=a.f3b_train_bs,
                                   chunk_elems=a.span_chunk_elems)
    ctx.offload_donors()
    perm = derangement(len(sel), SHUF_SEED)
    yS, TS = [y4[j] for j in perm], [T4[j] for j in perm]
    TL, stL = span_distributions(ctx.mR, prompts, gold, pad, bs=a.f3b_train_bs, label_eps=a.label_smooth,
                                 chunk_elems=a.span_chunk_elems)
    srec["cal"] = {**cal_info, "n": len(sel), "ids": [pool[i]["id"] for i in sel], "shuf_perm": perm,
                   "donor_span_len_mean": float(np.mean([len(y) for y in y4])),
                   "donor_terminated_frac": float(np.mean([g4["gens"][i]["terminated"] for i in sel])),
                   "prompt_tokens_mean": float(np.mean([len(p) for p in prompts])),
                   "targets": {"4B": st4, "1.7B": st17, "LABEL-ONLY": stL}}
    ctx.save()

    def mk(ans: Sequence[Sequence[int]], T: List[SpanTargets]) -> List[SpanBatch]:
        return build_span_batches(prompts, ans, T, pad, a.f3b_train_bs)
    arms = [("F3B-4B-SOFT", mk(y4, T4)), ("F3B-1.7B-SOFT", mk(y4, T17)), ("F3B-SHUF-4B", mk(yS, TS)),
            ("F3B-LABEL-ONLY", mk(gold, TL))]
    del T4, T17, TS, TL
    ret = ctx.ret_code_prose
    band = ctx.choose_band(srec, arms[0][1], ret)
    key = f"acc@{L0}"
    run_arms(ctx, "f3b", srec, arms, ret, band, eval_fn=lambda mod, retention: ev(mod, retention),
             curve_fn=lambda mod: ev(mod, retention=False, n_sub=a.curve_n, lens=[L0])[0][key], curve_metric=key)
    del arms
    _free()

    # ---- verdict
    ref = "F3B-4B-SOFT"
    R = srec["rows"]

    def _rec(L: int) -> Dict[str, float]:
        k = f"acc@{L}"
        s_, d_, r_ = R["STOCK"]["metrics"][k], R["DONOR-4B"]["metrics"][k], R[ref]["metrics"][k]
        g_ = d_ - s_
        return {"stock": s_, "donor_4b": d_, "donor_1p7b": R["DONOR-1.7B"]["metrics"][k], "arm": r_, "gap": g_,
                "recovery": (r_ - s_) / g_ if g_ > 1e-9 else float("nan")}
    per_len = {str(L): _rec(L) for L in lengths}
    recovery = per_len[str(L0)]["recovery"]
    shuf_row = srec["arms"]["F3B-SHUF-4B"]["row_km"]
    shuf_margin = R[ref]["metrics"][key] - R[shuf_row]["metrics"][key]
    rm = R[ref]["metrics"]
    kl_ok = bool(max(rm["code_kl"], rm["prose_kl"]) <= 0.02)
    go = bool(math.isfinite(recovery) and recovery >= 0.5 and shuf_margin >= 0.15 and kl_ok)
    kill = bool(math.isfinite(recovery) and recovery < 0.25)
    M = [f"acc@{L}" for L in lengths]
    comps = {f"{ref}_vs_STOCK": compare_rows(srec, ref, "STOCK", M, a.n_boot),
             f"{ref}_vs_DONOR-1.7B": compare_rows(srec, ref, "DONOR-1.7B", M, a.n_boot)}
    comps.update(control_comparisons(srec, ref, ["F3B-1.7B-SOFT", "F3B-SHUF-4B", "F3B-LABEL-ONLY"], M, a.n_boot))
    verdict = "GO" if go else ("KILL" if kill else "NO-GO")
    srec["comparisons"] = comps
    srec["gate"] = {"primary_length": L0, "per_length": per_len, "recovery": recovery, "shuf_row": shuf_row,
                    "shuf_margin": shuf_margin, "kl_ok": kl_ok, "code_kl": rm["code_kl"], "prose_kl": rm["prose_kl"],
                    "go": go, "kill": kill, "retention_limits_ok": rm.get("retention_limits_ok"),
                    "verify_all_pass": srec["arms"][ref].get("verify", {}).get("all_pass"),
                    "matched_comparison_unresolved_for": srec.get("matched_comparison_unresolved_for", [])}
    srec.update(verdict=verdict, status="done", sec=round(time.time() - t_stage, 1))
    ctx.save()
    print(f"[F3b {verdict}] recovery@{L0}={recovery:.3f} (GO >= 0.5, KILL < 0.25) SHUF margin={shuf_margin:+.3f} "
          f"(>= 0.15) KL ok={kl_ok} | per-length " + " ".join(
              f"{L}:{per_len[str(L)]['arm']:.3f}" for L in lengths), flush=True)
    return verdict


# ================================================================================================ F3c — GSM8K + SVAMP
def stage_f3c(ctx: Ctx) -> str:
    a, tok = ctx.args, ctx.tok
    srec = ctx.stage("f3c")
    done = _stage_done(ctx, srec, "f3c")
    if done:
        return done
    t_stage = time.time()
    srec["status"] = "running"
    print("\n=== F3c: GSM8K (+ SVAMP cross-dataset) via answer-span KL over the 4B chain of thought ===", flush=True)
    data, src = load_gsm8k(a.gsm8k_jsonl, a.gsm8k_hf, a.local_only)
    if data is None or not data.get("train") or not data.get("test"):
        reason = src if data is None else f"{src}: empty train or test split"
        srec.update(status="skipped", verdict="SKIPPED", skip_reason=reason)
        ctx.save()
        print(f"[F3c SKIPPED] {reason}", flush=True)
        return "SKIPPED"
    svamp, svamp_src = load_svamp(a.svamp_jsonl, a.svamp_hf, a.local_only)
    if not svamp:
        print(f"[F3c] SVAMP cross-dataset check unavailable: {svamp_src}", flush=True)
    chat = a.f3c_prompt == "chat"
    stop = stop_token_ids(tok, chat=chat)
    if not stop:
        return _fail(ctx, srec, "the tokenizer exposes no usable stop-token id")
    pad = int(tok.pad_token_id)
    seed = check_seed(F3C_SPLIT_SEED, "f3c train split")
    n_cals = sorted(set(parse_int_list(a.f3c_n_cal)))
    pool_n = max(n_cals) * int(a.cal_pool_mult)
    train = data["train"]
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    dev_items = [train[i] for i in order[:a.f3c_n_dev]]
    pool = [train[i] for i in order[a.f3c_n_dev:a.f3c_n_dev + pool_n]]
    test = data["test"][:a.f3c_n_test] if a.f3c_n_test > 0 else data["test"]
    sv = (svamp[:a.f3c_n_svamp] if a.f3c_n_svamp > 0 else svamp) if svamp else None

    def ids_of(items: Sequence[Dict[str, Any]]) -> List[List[int]]:
        return [tok(math_prompt(tok, it["question"], a.f3c_prompt), add_special_tokens=False)["input_ids"]
                for it in items]
    dev_ids, pool_ids, test_ids = ids_of(dev_items), ids_of(pool), ids_of(test)
    packs = {"gsm8k": (test, test_ids), "svamp": (sv, ids_of(sv)) if sv else None}
    srec["config"] = {"gsm8k_source": src, "svamp_source": svamp_src, "n_train": len(train), "n_test": len(test),
                      "n_svamp": len(sv) if sv else 0, "n_dev": len(dev_items), "pool_n": len(pool),
                      "n_cal": n_cals, "split_seed": seed, "prompt": a.f3c_prompt, "max_new": a.f3c_max_new,
                      "stop_ids": stop, "donor_topk": a.f3c_donor_topk, "cal_filter": a.cal_filter,
                      "label_only_target": "GSM8K reference rationale (no <<calc>>) + boxed answer, smoothed toward stock",
                      "go_rule": "per N: gain >= +5pp, recovery >= 25% of gap, McNemar p < 0.01, SVAMP >= +3pp, "
                                 "4B-SOFT >= LABEL-ONLY@km - 3pp", "kill_rule": "every N under +2pp",
                      "prefit_rule": f"DONOR-4B - STOCK >= {a.prefit_gap} on dev (GSM8K train slice)"}
    ctx.save()

    # ---- pre-fit kill gate on a GSM8K-train dev slice (disjoint from the calibration pool and from test)
    if "gate_prefit" not in srec:
        s_dev = math_eval(ctx.mR, tok, dev_items, dev_ids, a.f3c_max_new, a.f3c_gen_bs, stop)["correct"]
        d_dev = math_eval(ctx.donor("4B"), tok, dev_items, dev_ids, a.f3c_max_new, a.f3c_gen_bs, stop)["correct"]
        gap = float(d_dev.mean() - s_dev.mean())
        srec["gate_prefit"] = {"n_dev": len(dev_items), "stock": float(s_dev.mean()), "donor_4b": float(d_dev.mean()),
                               "gap": gap, "threshold": a.prefit_gap, "pass": bool(gap >= a.prefit_gap),
                               "enforced": bool(ctx.enforce_gates)}
        ctx.save()
    gp = srec["gate_prefit"]
    print(f"[F3c pre-fit gate] dev: stock={gp['stock']:.3f} donor4B={gp['donor_4b']:.3f} gap={gp['gap']:+.3f} "
          f"(need >= {a.prefit_gap}) -> {'PASS' if gp['pass'] else 'FAIL'}", flush=True)
    if not gp["pass"] and ctx.enforce_gates:
        srec.update(killed_prefit=True, status="killed_prefit", verdict="KILLED_PREFIT",
                    sec=round(time.time() - t_stage, 1))
        ctx.save()
        print("[F3c] killed before fitting (donor-stock gap < threshold)", flush=True)
        return "KILLED_PREFIT"
    srec["killed_prefit"] = False

    def ev(mod, retention: bool = True, n_sub: Optional[int] = None):
        return f3c_eval(ctx, mod, packs, stop, retention=retention, n_sub=n_sub)

    if "STOCK" not in srec["rows"]:
        ctx.record_row(srec, "STOCK", *ev(ctx.mR))
    for key in ("4B", "1.7B"):
        if f"DONOR-{key}" not in srec["rows"]:
            ctx.record_row(srec, f"DONOR-{key}", *ev(ctx.donor(key), retention=False))

    # ---- calibration pool: 4B greedy chains of thought + stock correctness (cached for --resume)
    cache_path = os.path.join(a.out_dir, "f3c_pool_cache.pt")
    pool_keys = [it["id"] for it in pool]
    cache: Optional[Dict[str, Any]] = None
    if os.path.isfile(cache_path):
        try:
            c = torch.load(cache_path, map_location="cpu")
            if c.get("pool_keys") == pool_keys and c.get("max_new") == a.f3c_max_new and c.get("prompt") == a.f3c_prompt:
                cache = c
        except Exception:  # noqa: BLE001 - stale or unreadable cache -> regenerate
            cache = None
    if cache is None:
        g4 = math_eval(ctx.donor("4B"), tok, pool, pool_ids, a.f3c_max_new, a.f3c_gen_bs, stop)
        gs = math_eval(ctx.mR, tok, pool, pool_ids, a.f3c_max_new, a.f3c_gen_bs, stop)
        cache = {"pool_keys": pool_keys, "max_new": a.f3c_max_new, "prompt": a.f3c_prompt,
                 "donor_ids": [[int(t) for t in g["ids"]] for g in g4["gens"]],
                 "donor_ok": [bool(x) for x in g4["correct"]],
                 "donor_term": [bool(g["terminated"]) for g in g4["gens"]],
                 "stock_ok": [bool(x) for x in gs["correct"]]}
        torch.save(cache, cache_path)
    donor_ok = np.array(cache["donor_ok"], bool) & np.array(cache["donor_term"], bool)
    stock_ok = np.array(cache["stock_ok"], bool)
    srec["pool"] = {"n": len(pool), "donor_right_and_terminated": float(donor_ok.mean()),
                    "stock_right": float(stock_ok.mean()), "n_donor_right_stock_wrong": int((donor_ok & ~stock_ok).sum()),
                    "donor_cot_tokens_mean": float(np.mean([len(x) for x in cache["donor_ids"]]))}
    ctx.save()
    ret = ctx.ret_code_prose
    K = int(a.f3c_donor_topk)
    per_n: Dict[str, Any] = srec.setdefault("per_n", {})
    for N in n_cals:
        p = f"F3C-N{N}"
        sel, cal_info = select_cal(a, donor_ok, stock_ok, N)
        if sel is None:
            per_n[str(N)] = {"failed": cal_info["reason"], "cal": cal_info}
            ctx.save()
            print(f"[F3c N={N}] skipped: {cal_info['reason']}", flush=True)
            continue
        prompts = [pool_ids[i] for i in sel]
        y4 = [cache["donor_ids"][i] or stop[:1] for i in sel]
        gold = [tok(pool[i]["solution"], add_special_tokens=False)["input_ids"] + stop[:1] for i in sel]
        T4, st4 = span_distributions(ctx.donor("4B"), prompts, y4, pad, bs=a.f3c_train_bs, topk=K,
                                     chunk_elems=a.span_chunk_elems)
        T17, st17 = span_distributions(ctx.donor("1.7B"), prompts, y4, pad, bs=a.f3c_train_bs, topk=K,
                                       chunk_elems=a.span_chunk_elems)
        ctx.offload_donors()
        perm = derangement(len(sel), SHUF_SEED)
        yS, TS = [y4[j] for j in perm], [T4[j] for j in perm]
        TL, stL = span_distributions(ctx.mR, prompts, gold, pad, bs=a.f3c_train_bs, topk=K, label_eps=a.label_smooth,
                                     chunk_elems=a.span_chunk_elems)
        srec.setdefault("cal", {})[str(N)] = {**cal_info, "n": len(sel), "ids": [pool[i]["id"] for i in sel],
                                              "shuf_perm": perm, "donor_span_len_mean": float(np.mean([len(y) for y in y4])),
                                              "gold_span_len_mean": float(np.mean([len(g) for g in gold])),
                                              "targets": {"4B": st4, "1.7B": st17, "LABEL-ONLY": stL}}
        ctx.save()

        def mk(ans: Sequence[Sequence[int]], T: List[SpanTargets], _prompts=prompts) -> List[SpanBatch]:
            return build_span_batches(_prompts, ans, T, pad, a.f3c_train_bs)
        arms = [(f"{p}-4B-SOFT", mk(y4, T4)), (f"{p}-1.7B-SOFT", mk(y4, T17)), (f"{p}-SHUF-4B", mk(yS, TS)),
                (f"{p}-LABEL-ONLY", mk(gold, TL))]
        del T4, T17, TS, TL
        band = ctx.choose_band(srec, arms[0][1], ret)
        run_arms(ctx, "f3c", srec, arms, ret, band, eval_fn=lambda mod, retention: ev(mod, retention),
                 curve_fn=lambda mod: ev(mod, retention=False, n_sub=a.f3c_curve_n)[0]["gsm8k"],
                 curve_metric="gsm8k", curve_n=a.f3c_curve_n)
        del arms
        _free()

        ref = f"{p}-4B-SOFT"
        R = srec["rows"]
        s_, d_, r_ = (R[k]["metrics"]["gsm8k"] for k in ("STOCK", "DONOR-4B", ref))
        gain, gap = r_ - s_, d_ - s_
        recov = gain / gap if gap > 1e-9 else float("nan")
        mc = H.mcnemar_exact(unbits(R[ref]["items"]["gsm8k"]), unbits(R["STOCK"]["items"]["gsm8k"]))
        sv_gain = (R[ref]["metrics"]["svamp"] - R["STOCK"]["metrics"]["svamp"]) if "svamp" in R[ref]["metrics"] else None
        lab_row = srec["arms"][f"{p}-LABEL-ONLY"].get("row_km", f"{p}-LABEL-ONLY")
        vs_label = r_ - R[lab_row]["metrics"]["gsm8k"]
        core = bool(gain >= 0.05 and math.isfinite(recov) and recov >= 0.25 and mc["p_two_sided"] < 0.01
                    and vs_label >= -0.03)
        M = ["gsm8k", "svamp"]
        comps = {f"{ref}_vs_STOCK": compare_rows(srec, ref, "STOCK", M, a.n_boot),
                 f"{ref}_vs_DONOR-1.7B": compare_rows(srec, ref, "DONOR-1.7B", M, a.n_boot)}
        comps.update(control_comparisons(srec, ref, [f"{p}-1.7B-SOFT", f"{p}-SHUF-4B", f"{p}-LABEL-ONLY"], M, a.n_boot))
        per_n[str(N)] = {"ref": ref, "stock": s_, "donor_4b": d_, "arm": r_, "gain": gain, "gap": gap,
                         "recovery": recov, "mcnemar_vs_stock": mc, "svamp_gain": sv_gain,
                         "label_row": lab_row, "minus_label_only": vs_label, "core_go": core,
                         "go": bool(core and sv_gain is not None and sv_gain >= 0.03),
                         "svamp_missing": sv_gain is None, "comparisons": comps,
                         "retention_limits_ok": R[ref]["metrics"].get("retention_limits_ok"),
                         "verify_all_pass": srec["arms"][ref].get("verify", {}).get("all_pass")}
        ctx.save()
        print(f"[F3c N={N}] gsm8k {s_:.3f} -> {r_:.3f} (donor {d_:.3f}; gain {gain:+.3f}, recovery {recov:.2f}, "
              f"McNemar p={mc['p_two_sided']:.3g}) SVAMP gain={sv_gain} vs LABEL-ONLY {vs_label:+.3f} "
              f"-> GO={per_n[str(N)]['go']}", flush=True)

    ran = [v for v in per_n.values() if "gain" in v]
    if not ran:
        return _fail(ctx, srec, "no calibration size could be run (see per_n)")
    if any(v["go"] for v in ran):
        verdict = "GO"
    elif all(v["gain"] < 0.02 for v in ran):
        verdict = "KILL"
    elif any(v["core_go"] and v["svamp_missing"] for v in ran):
        verdict = "INCOMPLETE (GSM8K criteria met, SVAMP unavailable)"
    else:
        verdict = "NO-GO"
    srec["gate"] = {"verdict_rule": "GO if any N passes every criterion; KILL if every N gains < +2pp",
                    "per_n": {k: {kk: v.get(kk) for kk in ("gain", "recovery", "svamp_gain", "minus_label_only",
                                                           "core_go", "go")} for k, v in per_n.items()}}
    srec.update(verdict=verdict, status="done", sec=round(time.time() - t_stage, 1))
    ctx.save()
    print(f"[F3c {verdict}]", flush=True)
    return verdict


STAGE_FNS: Dict[str, Callable[[Ctx], str]] = {"f3a": stage_f3a, "f3b": stage_f3b, "f3c": stage_f3c}


# ================================================================================================ CLI
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "phaseF3_nontwin_4b").split("\n")[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["f3a", "f3b", "f3c", "all"], default="all")
    ap.add_argument("--out-dir", default="phaseF3_out")
    ap.add_argument("--extra-prose-jsonl", default="", help="retention prose JSONL (default: CPython pydoc topics)")
    ap.add_argument("--n-eval", type=int, default=512, help="items per F3a endpoint / F3b eval length (>= 256)")
    ap.add_argument("--gn-steps", type=int, default=8)
    ap.add_argument("--cg-iters", type=int, default=24)
    ap.add_argument("--donor-4b", default="Qwen/Qwen3-4B")
    ap.add_argument("--donor-1p7b", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--recipient", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--local-only", action="store_true", help="never touch the network (HF cache / local files only)")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes for a fast end-to-end wiring check")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--resume", action="store_true", help="reuse phaseF3_results.json, deltas/*.pt and pool caches")
    ap.add_argument("--keep-ckpt", action="store_true", help="keep the verified reference checkpoints on disk")
    ap.add_argument("--ignore-gates", action="store_true", help="never abort a stage or the ladder on a gate")
    ap.add_argument("--enforce-gates", action="store_true", help="enforce gates even under --smoke")
    ap.add_argument("--no-offload-donors", dest="offload_donors", action="store_false",
                    help="keep both donors on the GPU (default: CPU while compiling)")
    # lane / band
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--band", default="8-19", help="fixed lane band (e.g. 8-19 or 14-25)")
    ap.add_argument("--auto-band", action="store_true", help="recipient-only band choice at delta=0")
    ap.add_argument("--auto-band-mode", choices=["diag", "cg"], default="diag")
    ap.add_argument("--band-width", type=int, default=12)
    ap.add_argument("--auto-band-starts", default="", help="restrict candidate window starts, e.g. '8,14'")
    # solver
    ap.add_argument("--n-diag-probes", type=int, default=4)
    ap.add_argument("--max-lm-trials", type=int, default=5)
    ap.add_argument("--gamma-ridge", type=float, default=0.05)
    ap.add_argument("--tau-init", type=float, default=0.10)
    ap.add_argument("--lam-ret", type=float, default=2.0)
    ap.add_argument("--ret-chunk-elems", type=int, default=1 << 24)
    ap.add_argument("--span-chunk-elems", type=int, default=1 << 24)
    # retention / match / KL-test corpora
    ap.add_argument("--n-ret-fit", type=int, default=16)
    ap.add_argument("--n-match", type=int, default=16)
    ap.add_argument("--n-ret-test", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--ret-bs", type=int, default=8)
    ap.add_argument("--match-bs", type=int, default=4)
    # calibration / targets
    ap.add_argument("--cal-filter", choices=["donor_right_stock_wrong", "donor_right", "none"],
                    default="donor_right_stock_wrong")
    ap.add_argument("--cal-pool-mult", type=int, default=4, help="calibration pool = n_cal x this, then filtered")
    ap.add_argument("--min-cal", type=int, default=8)
    ap.add_argument("--label-smooth", type=float, default=0.1)
    # KL matching / stats / gates
    ap.add_argument("--kl-tol", type=float, default=0.10)
    ap.add_argument("--km-alpha-max", type=float, default=8.0)
    ap.add_argument("--km-iters", type=int, default=12)
    ap.add_argument("--curve-alphas", default="0.25,0.5,0.75,1,1.5,2")
    ap.add_argument("--curve-n", type=int, default=256)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--prefit-gap", type=float, default=0.20)
    # F3a
    ap.add_argument("--n-cal", type=int, default=64)
    ap.add_argument("--n-guard", type=int, default=16)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--f3a-kl-cap", type=float, default=0.005)
    ap.add_argument("--f3a-go-10kv", type=float, default=0.60)
    ap.add_argument("--f3a-kill-10kv", type=float, default=0.45)
    # F3b
    ap.add_argument("--f3b-n-cal", type=int, default=48)
    ap.add_argument("--f3b-n-dev", type=int, default=128)
    ap.add_argument("--f3b-train-tokens", default="512,1024", help="inclusive token range of calibration prompts")
    ap.add_argument("--f3b-eval-tokens", default="1024,2048,4096")
    ap.add_argument("--f3b-hops", default="3,5")
    ap.add_argument("--f3b-distractors", type=int, default=3)
    ap.add_argument("--f3b-train-bs", type=int, default=2)
    ap.add_argument("--f3b-max-new", type=int, default=16)
    ap.add_argument("--gen-bs", type=int, default=32, help="F3b generation batch at 1024 tokens (scaled down with length)")
    # F3c
    ap.add_argument("--gsm8k-jsonl", default="", help="DIR with train.jsonl+test.jsonl, 'TRAIN,TEST', or rows with 'split'")
    ap.add_argument("--svamp-jsonl", default="", help="SVAMP json array or jsonl (Body/Question/Answer)")
    ap.add_argument("--gsm8k-hf", default="openai/gsm8k")
    ap.add_argument("--svamp-hf", default="ChilleD/SVAMP")
    ap.add_argument("--f3c-n-cal", default="64,256")
    ap.add_argument("--f3c-n-dev", type=int, default=200)
    ap.add_argument("--f3c-n-test", type=int, default=0, help="0 = all 1319 GSM8K test items")
    ap.add_argument("--f3c-n-svamp", type=int, default=0, help="0 = all SVAMP items")
    ap.add_argument("--f3c-max-new", type=int, default=384)
    ap.add_argument("--f3c-gen-bs", type=int, default=48)
    ap.add_argument("--f3c-train-bs", type=int, default=4)
    ap.add_argument("--f3c-donor-topk", type=int, default=64, help="0 = dense full-vocab targets")
    ap.add_argument("--f3c-prompt", choices=["chat", "plain"], default="chat")
    ap.add_argument("--f3c-curve-n", type=int, default=200)
    args = ap.parse_args(argv)
    if args.smoke:
        args.n_eval, args.n_cal, args.n_guard, args.cal_pool_mult, args.min_cal = 8, 4, 4, 4, 2
        args.gn_steps, args.cg_iters = min(args.gn_steps, 2), min(args.cg_iters, 2)
        args.n_diag_probes, args.max_lm_trials = 1, 2
        args.n_ret_fit, args.n_match, args.n_ret_test, args.max_len, args.ret_bs, args.match_bs = 2, 2, 4, 64, 2, 2
        args.train_bs, args.eval_bs, args.curve_n, args.curve_alphas = 4, 8, 8, "0.5,1"
        args.km_iters, args.n_boot = 3, 200
        args.f3b_n_cal, args.f3b_n_dev, args.f3b_train_tokens, args.f3b_eval_tokens = 4, 8, "448,512", "512,768"
        args.f3b_distractors, args.f3b_train_bs, args.gen_bs, args.f3b_max_new = 1, 2, 8, 12
        args.f3c_n_cal, args.f3c_n_dev, args.f3c_n_test, args.f3c_n_svamp = "4", 8, 8, 8
        args.f3c_max_new, args.f3c_gen_bs, args.f3c_train_bs, args.f3c_curve_n = 48, 8, 2, 8
    elif args.n_eval < 256:
        raise SystemExit("--n-eval must be >= 256 (default 512) outside --smoke")
    args.curve_alphas = [float(x) for x in str(args.curve_alphas).split(",") if x.strip()]
    for L in parse_int_list(args.f3b_eval_tokens):
        f3b_eval_seed(L)
    if not parse_int_list(args.f3c_n_cal):
        raise SystemExit("--f3c-n-cal needs at least one size")
    parse_band(args.band)
    return args


def write_pydoc_prose_jsonl(path: str) -> int:
    """CPython reference-manual topics as file-clustered retention prose (never the sealed handwritten prose)."""
    try:
        import pydoc_data.topics as T
    except Exception:  # noqa: BLE001 - CPython always ships it
        return 0
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for k in sorted(T.topics):
            if len(T.topics[k].strip()) >= 400:
                f.write(json.dumps({"text": T.topics[k], "source": f"pydoc/{k}"}) + "\n")
                n += 1
    return n


def print_summary(ctx: Ctx) -> None:
    print("\n=== F3 SUMMARY ===", flush=True)
    for name, st in ctx.rec.get("stages", {}).items():
        print(f"  {name}: status={st.get('status')} verdict={st.get('verdict')}", flush=True)
        for row, r in st.get("rows", {}).items():
            m = r["metrics"]
            keys = [k for k in m if isinstance(m[k], (int, float)) and not isinstance(m[k], bool)
                    and (k in ("10KV", "Both", "1Hop", "gsm8k", "svamp", "code_kl", "prose_kl") or k.startswith("acc@"))]
            print(f"    {row:34s} " + " ".join(f"{k}={m[k]:.4f}" for k in keys), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        if args.device == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("--device mps requested but MPS is unavailable")
        dev = torch.device(args.device)
    if args.local_only:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    ctx = Ctx(args, dev)
    if args.resume and os.path.isfile(ctx.out_json):
        with open(ctx.out_json) as f:
            ctx.rec = json.load(f)
        print(f"[resume] loaded {ctx.out_json}", flush=True)
    else:
        ctx.rec = {"mode": "PHASE_F3_NONTWIN_4B"}
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ctx.rec.update({"sealed_suite_v1": "CLOSED (never generated or read)", "args": vars(args), "device": str(dev),
                    "torch": torch.__version__, "transformers": transformers.__version__,
                    "python": sys.version.split()[0], "smoke": bool(args.smoke), "enforce_gates": ctx.enforce_gates,
                    "seed_policy": {"sealed_rejected": sorted(SEALED_SEEDS), "f3a": F3A_SEEDS,
                                    "f3b": {"cal": F3B_CAL_SEED, "dev": F3B_DEV_SEED, "eval": "772000 + n_tokens"},
                                    "f3c_split": F3C_SPLIT_SEED, "shuf": SHUF_SEED}})
    if dev.type == "cuda":
        ctx.rec["gpu"] = torch.cuda.get_device_name(dev)
    ctx.save()
    print(f"=== PHASE F3 NON-TWIN {args.donor_4b} -> {args.recipient} (stage={args.stage}, dev={dev}, "
          f"smoke={args.smoke}, gates={'on' if ctx.enforce_gates else 'off'}, sealed_suite_v1=CLOSED) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.recipient, local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained(args.recipient, dtype=torch.bfloat16,
                                              local_files_only=args.local_only).to(dev).eval()
    for p in mR.parameters():
        p.requires_grad_(False)
    ctx.tok, ctx.mR = tok, mR
    compat: Dict[str, Any] = {"recipient": args.recipient, "recipient_geometry": {
        "layers": mR.config.num_hidden_layers, "hidden": mR.config.hidden_size,
        "q_heads": mR.config.num_attention_heads, "kv_heads": mR.config.num_key_value_heads}}
    for key, name in (("4B", args.donor_4b), ("1.7B", args.donor_1p7b)):
        tok_d = AutoTokenizer.from_pretrained(name, local_files_only=args.local_only)
        if tok_d.pad_token is None:
            tok_d.pad_token = tok_d.eos_token
        m_d = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, local_files_only=args.local_only).eval()
        for p in m_d.parameters():
            p.requires_grad_(False)
        compat[key] = assert_tokenizer_compat(tok, tok_d, mR.config, m_d.config, name=name)
        compat[key]["donor_geometry"] = {"layers": m_d.config.num_hidden_layers, "hidden": m_d.config.hidden_size,
                                         "q_heads": m_d.config.num_attention_heads,
                                         "kv_heads": m_d.config.num_key_value_heads,
                                         "layer_or_head_map_used": False}
        if not (args.offload_donors and dev.type == "cuda"):
            m_d.to(dev)
        ctx.donors[key] = m_d
        del tok_d
    ctx.rec["tokenizer_compat"] = compat
    ctx.save()
    print("[tokenizer] both donors share the recipient's exact token-ID semantics (len, specials, vocab, "
          "vocab_size); no layer/head correspondence is used", flush=True)

    prose_jsonl = args.extra_prose_jsonl
    n_topics = None
    if not prose_jsonl:
        prose_jsonl = os.path.join(args.out_dir, "_pydoc_prose.jsonl")
        n_topics = write_pydoc_prose_jsonl(prose_jsonl)
    splits = load_source_tracked_qt0_splits(prose_jsonl)
    if any(d["source"].startswith("fallback_prose") for k in ("prose_fit", "prose_match", "prose_test")
           for d in splits[k]):
        raise RuntimeError("retention prose fell back to the tiny built-in list; pass --extra-prose-jsonl")
    ctx.splits = splits
    tok.padding_side = "right"

    def _rb(docs: Sequence[Dict[str, str]], bs: int) -> List[GN.Batch]:
        return GN.make_batches(tok([x["text"] for x in docs], return_tensors="pt", padding=True, truncation=True,
                                   max_length=args.max_len), bs)
    code_fit_b = _rb(splits["code_fit"][:args.n_ret_fit], args.ret_bs)
    prose_fit_b = _rb(splits["prose_fit"][:args.n_ret_fit], args.ret_bs)
    ctx.match_batches = {"code": _rb(splits["code_match"][:args.n_match], args.match_bs),
                         "prose": _rb(splits["prose_match"][:args.n_match], args.match_bs)}
    ctx.ret_code_prose = RO.prepare_retention_group_batches(
        mR, code_fit_b + prose_fit_b, group_names=["code"] * len(code_fit_b) + ["prose"] * len(prose_fit_b))
    ctx.rec["retention_data"] = {
        "prose_source": args.extra_prose_jsonl or f"pydoc topics ({n_topics})",
        "n_fit": {"code": len(splits["code_fit"][:args.n_ret_fit]), "prose": len(splits["prose_fit"][:args.n_ret_fit])},
        "n_match": {"code": len(splits["code_match"][:args.n_match]), "prose": len(splits["prose_match"][:args.n_match])},
        "n_test": {"code": len(splits["code_test"][:args.n_ret_test]),
                   "prose": len(splits["prose_test"][:args.n_ret_test])},
        "match_split": "fit-disjoint code_match / prose_match (KL matching only)",
        "test_split": "code_test / prose_test (reported Code/Prose KL)"}
    n_layers = int(mR.config.num_hidden_layers)
    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b},
                                               layers=list(range(n_layers)), max_tokens_per_source=1024)
    ctx.m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=args.add_kv, add_mlp=args.add_mlp, z_attn_by_layer=z_a,
                                               z_mlp_by_layer=z_m, active_layers=range(n_layers),
                                               init_mode="masked_svd", split_gate_up_subspace=True)
    for p in ctx.m_init.parameters():
        p.requires_grad_(False)
    del z_a, z_m
    ctx.rec["lane"] = {"add_kv": args.add_kv, "add_mlp": args.add_mlp, "init": "masked_svd (all layers, writes = 0)",
                       "band": args.band, "auto_band": bool(args.auto_band), "band_width": args.band_width}
    ctx.save()

    stages = ["f3a", "f3b", "f3c"] if args.stage == "all" else [args.stage]
    verdicts: Dict[str, str] = {}
    for st in stages:
        v = STAGE_FNS[st](ctx)
        verdicts[st] = v
        ctx.rec["ladder"] = {"stages_requested": stages, "verdicts": dict(verdicts)}
        ctx.save()
        _free()
        if args.stage == "all" and v in LADDER_STOP_VERDICTS and ctx.enforce_gates:
            ctx.rec["ladder"]["stopped_after"] = st
            ctx.save()
            print(f"[ladder] stopping after {st} ({v}); --ignore-gates runs the remaining stages", flush=True)
            break
    print_summary(ctx)
    ctx.save()
    print(f"\nPHASE F3 DONE in {ctx.rec['elapsed_sec']}s -> {ctx.out_json}", flush=True)
    return ctx.rec


if __name__ == "__main__":
    main()
