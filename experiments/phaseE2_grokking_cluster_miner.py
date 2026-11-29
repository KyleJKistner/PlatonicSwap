#!/usr/bin/env python3
"""phaseE2_grokking_cluster_miner.py — Phase E / Path 2 v2: coherent-cluster grokking miner -> quiet-lane organs.

STRICTLY DISCOVERY-ONLY. `sealed_suite_v1` (seeds 90001..90006) stays CLOSED: every seed this script uses goes through
`check_seed`, the only HOP2 items are the Phase D/E discovery cross-check (seeds 84001..84003), and no sealed builder of
`platonicswap.sealed_eval` is ever called. Nothing under `platonicswap/` and no locked v1.0 artifact is modified; corpus,
chunking, scoring, KL-matching and deployment verification are imported from `phaseE_outcome_gap.py` (PE) and
`phaseD_solver_discovery.py` (PD).

Why v2
------
Phase E v1 ranked tokens by the raw gap NLL_0.6B(y) - NLL_1.7B(y). Its 64 windows had mean gap 11.65 nats, mean
p_0.6B(y) = 1.9e-5 and 0/64 math tokens -- rare-identifier memorisation, not a missing computation. Compiling them cost
CodeKL 0.047 (2.4x the 0.02 budget) and made held-out NLL worse. v2 removes memorisation BEFORE compiling:

Stage 1  Moderate confusion band (not the extreme-surprise tail). Source-disjoint mine / fit_ret / match / heldout splits
         over code (stdlib), execution traces, math derivations and prose (PE.build_corpus; generated corpora contain no
         `->` arrows and no chained lookups, so HOP2 / Caesar stay clean cross-checks). A token qualifies when
         gap_min <= NLL_R(y) - NLL_D(y) <= gap_max, p_D(y) >= 0.5 with argmax_D == y, p_R(y) >= 0.01 and argmax_R != y.
         Candidates are drawn under per-source caps / min separation / near-duplicate suppression and round-robin
         balanced across code / prose / trace / math.
Stage 2  Alpha-renaming / literal-perturbation survival. code: scope-exact alpha renaming of function locals,
         parameters (except those passed by keyword anywhere in the file) and module-private helpers to `_v0`, `_v1`, ...
         / `_h0`, ... (builtins, keywords, attributes, imports, globals, class attributes, self/cls, f-string and
         dynamic-scope functions are never renamed); the renamed file must re-parse to the same AST shape. trace: the
         doctest text is parsed back, block variables are renamed, integer literals >= 2 shifted and word literals swapped,
         then every statement is RE-EXECUTED so every printed value is exact. math: the generator is replayed with
         shifted operands and swapped names, so every derived number is recomputed. prose: not perturbed
         (`perturbation_applicable=False`, logged separately). The target is tracked through the edit map (a target that
         starts a renamed identifier becomes the first token of the new name; a target inside one is dropped). One
         batched forward of each model on the perturbed windows keeps a token only if p_D'(y') >= 0.5, argmax_D' == y',
         argmax_R' != y' and gap' >= 0.75. Per-domain n_before / n_after / survival_rate / kill reasons / examples.
Stage 3  Exact gradient-coherence clustering on the quiet lane at delta = 0 (`m_init`). For one window the donor-KL
         gradient w.r.t. the appended write columns is
             G_{i,l} = dL_i/dW_l[:, start:] = sum_t u_{i,l,t} a_{i,l,t}^T     (W = o_proj or down_proj, start = q0 / f0)
         with u = dL_i/d(module output at position t) and a = the lane activation feeding the appended columns. Each
         POSITION contributes a rank-1 outer product, but the gap-token loss reads every earlier position through the
         attention of later layers, so G_{i,l} is a sum of T rank-1 terms; it is exactly rank-1 (u_T a_T^T) only in the
         last layer. The exact inner product is <G_i, G_j> = sum_l sum_{t,s} (u_it . u_js)(a_it . a_js) = sum_l
         <U_il^T A_il, U_jl^T A_jl>_F. It is evaluated exactly (no projection) by materialising the d x m factor products
         for all windows one layer group at a time (`--gram-mem-gb`) -- never the 9.4M-dim concatenation for all layers --
         from ONE batched backward per group (rows of a batch are independent, so one backward of sum_i L_i gives every
         per-window activation gradient). The single-position rank-1 Gram sum_l (u_iT . u_jT)(a_iT . a_jT) is logged as a
         diagnostic together with its correlation to the exact Gram. Per (layer, block) Grams give the per-layer coherence
         profile. Isolated windows (mean top-k cosine < --min-neighbor-cos) form the OUTLIER-GAP memorisation pool;
         deterministic greedy seed expansion (or spectral seeding) on max(C, 0) extracts the top-K dense clusters, each
         spanning >= --min-cluster-sources sources; each cluster's band is its most coherent contiguous --band-width
         layers (or --band a-b).
Stage 4  Per cluster: frozen-base +2KV / +256 MLP quiet lane, GN v2 (`QGN.compile_quiet_lane_gn_v2`, donor logit KL at the
         gap position + forward-KL retention on fit-disjoint code+prose, use_prefix_cache=True). Controls for cluster 0
         (all clusters with --control-clusters all), each KL-matched per domain (code_match AND prose_match, within
         --km-tol) to the cluster arm by scaling the appended-slice delta: PE2-OUTLIER-GAP (same count of isolated
         high-gap windows), PE2-SHUF-TEACHER (cluster windows, deranged donor targets), PE2-RAND-WINDOWS (random corpus
         windows). Eval: held-out perturbation-surviving moderate-gap hard tokens (original AND perturbed windows,
         overall + per domain, top-1 + NLL gap closure), held-out cluster-matched hard tokens (cosine to the training
         cluster centroid), file-clustered held-out NLL ratio / KL per type, CodeKL / ProseKL with the strict 0.02 budget,
         HOP2 discovery 84001..84003 (n=128) and Caesar +3. fp32 deltas are torch.save'd; phaseE2_results.json and
         phaseE2_clusters.json are rewritten after every arm; `verify_quiet_lane_deployment` runs on every cluster arm.

Usage
-----
  python experiments/phaseE2_grokking_cluster_miner.py --out-dir /content/work/phaseE2 --device cuda --gram-mem-gb 16
  python experiments/phaseE2_grokking_cluster_miner.py --out-dir phaseE2_smoke --local-only --smoke
  python -m unittest tests.test_phaseE2_cluster_miner -v
"""
from __future__ import annotations

import argparse
import ast
import bisect
import builtins
import contextlib
import copy
import gc
import hashlib
import inspect
import io
import json
import keyword
import math
import os
import random
import re
import shutil
import string
import sys
import time
import tokenize
import traceback
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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

E2_VERSION = "2.0.0"
SOURCE_TYPES: Tuple[str, ...] = tuple(PE.SOURCE_TYPES)          # ("code", "prose", "trace", "math")
PERTURBABLE_TYPES: Tuple[str, ...] = ("code", "trace", "math")
SPLIT_SEED = PE.SPLIT_SEED
BRIDGE7 = PD.BRIDGE7

# ================================================================================================ seed policy
SEALED_SEEDS = frozenset(range(90001, 90007)) | frozenset(int(v) for v in H.SEALED_SEEDS.values())
OTHER_DISCOVERY_SEEDS = frozenset({
    3001, 3002, 3003, 3004, 70001, 70002, 74001, 74002, 76001, 76002, 77001, 77101, 78001, 79001,
    80001, 80002, 80003, 86001, 86002, 86003, 86101, 87001, 87002, 87003, 87101, 87102, 87103,
    88001, 89101, 89102, 89103, 89201, 89202, 89203})
HOP2_XCHECK_SEEDS: Tuple[int, int, int] = (84001, 84002, 84003)  # Phase D/E discovery eval seeds = declared cross-check
E2_SEEDS: Dict[str, int] = {"cand_order": SPLIT_SEED + 31, "rand_windows": SPLIT_SEED + 37, "shuf_teacher": SPLIT_SEED + 41,
                            "perturb": SPLIT_SEED + 43, "held_order": SPLIT_SEED + 47}
GEN_SEED_BASES: Dict[str, int] = {"trace_mine": 510000, "math_mine": 610000, "trace_held": 520000, "math_held": 620000}


class SealedSeedError(ValueError):
    """Raised for any seed of sealed_suite_v1 or one claimed by another discovery phase."""


def check_seed(seed: int, role: str = "") -> int:
    s = int(seed)
    if s in SEALED_SEEDS:
        raise SealedSeedError(f"seed {s} ({role}) belongs to sealed_suite_v1; the seal stays CLOSED")
    if s in OTHER_DISCOVERY_SEEDS:
        raise SealedSeedError(f"seed {s} ({role}) is claimed by another discovery phase")
    return s


def seed_firewall(args) -> Dict[str, Any]:
    """Check every seed this run uses (cross-check, internal RNG, generator ranges) BEFORE anything is loaded."""
    used: Dict[str, int] = {f"hop2_xcheck_{i}": s for i, s in enumerate(HOP2_XCHECK_SEEDS)}
    used.update({f"e2_{k}": v for k, v in E2_SEEDS.items()})
    used["split_seed"] = SPLIT_SEED
    for role, s in used.items():
        check_seed(s, role)
    ranges = {}
    for key, n in (("trace_mine", args.n_gen_seeds), ("math_mine", args.n_gen_seeds),
                   ("trace_held", args.n_gen_seeds_held), ("math_held", args.n_gen_seeds_held)):
        lo, hi = GEN_SEED_BASES[key], GEN_SEED_BASES[key] + max(int(n), 0) - 1
        bad = sorted(s for s in (SEALED_SEEDS | OTHER_DISCOVERY_SEEDS) if lo <= s <= hi)
        if bad:
            raise SealedSeedError(f"generator seed range {key}=[{lo},{hi}] contains forbidden seeds {bad}")
        ranges[key] = [lo, hi]
    return {"sealed_suite_v1": "CLOSED", "sealed_seeds_rejected": sorted(SEALED_SEEDS), "seeds_used": used,
            "generator_seed_ranges": ranges, "ok": True}


# ================================================================================================ small utils
def _sha_int(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16], 16)


def _free(dev: torch.device) -> None:
    gc.collect()
    GN.free_cache(dev)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params


def _last_logits(mod, ids: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
    """Last-position logits; asks HF for one logit row when the model supports `logits_to_keep`."""
    if _accepts_kwarg(getattr(mod, "forward", mod), "logits_to_keep"):
        return mod(ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return mod(ids, attention_mask=am, use_cache=False).logits[:, -1, :]


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def _write_json(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _decode(tok, ids: Sequence[int]) -> str:
    try:
        return tok.decode([int(x) for x in ids])
    except Exception:  # pragma: no cover - logging only
        return "<undecodable>"


def parse_layers(spec: Optional[str], n_layers: int) -> List[int]:
    if spec is None or str(spec).strip() in ("", "all"):
        return list(range(n_layers))
    out: List[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(l for l in out if 0 <= l < n_layers))


def parse_band(spec: Optional[str]) -> Optional[Tuple[int, ...]]:
    if spec is None or str(spec).strip().lower() in ("", "auto"):
        return None
    a, b = str(spec).strip().split("-")
    return tuple(range(int(a), int(b) + 1))


def band_tag(band: Sequence[int]) -> str:
    return f"L{band[0]}-{band[-1]}"


def round_robin(per_type: Dict[str, List[Any]], n_total: int) -> List[Any]:
    """Take one item per type in SOURCE_TYPES order until n_total or every list is exhausted (balanced domains)."""
    out: List[Any] = []
    idx = {t: 0 for t in per_type}
    while len(out) < n_total:
        progressed = False
        for t in SOURCE_TYPES:
            lst = per_type.get(t, [])
            if idx.get(t, 0) < len(lst):
                out.append(lst[idx[t]])
                idx[t] += 1
                progressed = True
                if len(out) >= n_total:
                    break
        if not progressed:
            break
    return out


def balanced_subset(items: Sequence[Dict[str, Any]], n_total: int) -> List[Dict[str, Any]]:
    return round_robin({t: [c for c in items if c["type"] == t] for t in SOURCE_TYPES}, n_total)


def encode_with_offsets(tok, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Token ids + character offsets (same ids as `tok(text, add_special_tokens=False)`); [] offsets if unavailable."""
    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(x) for x in enc["input_ids"]]
        offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        if len(ids) == len(offs):
            return ids, offs
    except (NotImplementedError, TypeError, ValueError, KeyError):
        pass
    ids = [int(x) for x in tok(text, add_special_tokens=False)["input_ids"]]
    offs: List[Tuple[int, int]] = []
    pos = 0
    for t in ids:
        s = tok.decode([t])
        if not text.startswith(s, pos):
            return ids, []
        offs.append((pos, pos + len(s)))
        pos += len(s)
    return ids, offs


# ================================================================================================ Stage 1: confusion band
@dataclass
class BandRule:
    gap_min: float = 1.0
    gap_max: float = 5.0
    p_donor_min: float = 0.5
    p_recip_min: float = 0.01
    require_argmax: bool = True       # argmax_D == y AND argmax_R != y


def band_candidates(chunks: Sequence[Dict[str, Any]], sR, sD, rule: BandRule) -> List[Dict[str, Any]]:
    """Moderate confusion zone: gap in [gap_min, gap_max], p_D(y) >= p_donor_min, p_R(y) >= p_recip_min, argmax rules."""
    out: List[Dict[str, Any]] = []
    for ci, c in enumerate(chunks):
        j0, j1 = int(c["j_lo"]), len(c["ids"]) - 1
        if j1 <= j0:
            continue
        y = np.asarray(c["ids"][1:], dtype=np.int64)[j0:j1]
        nR = np.asarray(sR[ci]["nll"][j0:j1], dtype=np.float64)
        nD = np.asarray(sD[ci]["nll"][j0:j1], dtype=np.float64)
        aR = np.asarray(sR[ci]["argmax"][j0:j1], dtype=np.int64)
        aD = np.asarray(sD[ci]["argmax"][j0:j1], dtype=np.int64)
        gap, pD, pR = nR - nD, np.exp(-nD), np.exp(-nR)
        m = (gap >= rule.gap_min) & (gap <= rule.gap_max) & (pD >= rule.p_donor_min) & (pR >= rule.p_recip_min)
        if rule.require_argmax:
            m &= (aD == y) & (aR != y)
        for k in np.flatnonzero(m):
            j = j0 + int(k)
            out.append({"ci": ci, "j": j, "gap": float(gap[k]), "pD": float(pD[k]), "pR": float(pR[k]), "y": int(y[k]),
                        "yR": int(aR[k]), "type": c["type"], "source": c["source"], "doc_id": c["doc_id"],
                        "doc_pos": int(c["doc_off"]) + j, "uid": f"{c['doc_id']}@{int(c['doc_off']) + j}"})
    return out


def select_balanced(cands, chunks, n_total: int, per_source_cap: int, min_sep: int, dedupe_tail: int,
                    order: str = "random", seed: int = 0) -> List[Dict[str, Any]]:
    """Per type: seeded shuffle (or gap-descending), PE greedy caps (per source / min separation / near-duplicate),
    then round-robin across domains so code / prose / trace / math are balanced up to n_total."""
    per_type: Dict[str, List[Dict[str, Any]]] = {}
    for ti, t in enumerate(SOURCE_TYPES):
        lst = [c for c in cands if c["type"] == t]
        if order == "gap":
            lst.sort(key=lambda c: (-c["gap"], c["source"], c["doc_pos"]))
        else:
            random.Random(int(seed) + 1009 * ti).shuffle(lst)
        per_type[t] = PE._greedy_select(lst, chunks, n_total, per_source_cap, min_sep, dedupe_tail)
    return round_robin(per_type, n_total)


def v1_rule_summary(chunks, sR, sD, n_windows: int = 64) -> Dict[str, Any]:
    """What the v1 rule (top raw gap, p_D >= 0.5, argmax_R != y) picks on this corpus, for side-by-side comparison."""
    cand = PE.gap_candidates(chunks, sR, sD, 0.5)
    top = PE.select_gap_windows(cand, chunks, n_windows, 3, 24)
    return {"n_v1_rule_candidates": len(cand), "v1_top_mix": PE.type_mix(top)}


# ================================================================================================ Stage 2: perturbation engine
@dataclass
class DocPerturbation:
    """Original / perturbed document pair with a sorted, non-overlapping edit map (o0, o1, p0, p1, kind)."""
    applicable: bool
    reason: str
    orig: str = ""
    pert: str = ""
    edits: List[Tuple[int, int, int, int, str]] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._o0 = [e[0] for e in self.edits]
        cum = [0]
        for (o0, o1, p0, p1, _k) in self.edits:
            cum.append(cum[-1] + (p1 - p0) - (o1 - o0))
        self._cum = cum

    def edit_at(self, c: int) -> Optional[int]:
        i = bisect.bisect_right(self._o0, c) - 1
        if i >= 0 and self.edits[i][0] <= c < self.edits[i][1]:
            return i
        return None

    def map_static(self, c: int) -> int:
        """Perturbed offset of an original offset that is not strictly inside an edit."""
        i = bisect.bisect_right(self._o0, c) - 1
        k = 0 if i < 0 else (i + 1 if self.edits[i][1] <= c else i)
        return c + self._cum[k]

    def map_lenient(self, c: int) -> int:
        i = self.edit_at(c)
        return self.edits[i][2] if i is not None else self.map_static(c)

    def overlaps(self, a: int, b: int) -> bool:
        """Does any edit intersect the original span [a, b)?"""
        j = bisect.bisect_left(self._o0, b)
        return j > 0 and self.edits[j - 1][1] > a


def doc_from_segments(segs: Sequence[Tuple[str, str, str]], info: Optional[Dict[str, Any]] = None) -> DocPerturbation:
    """Build a DocPerturbation from parallel (orig_text, pert_text, kind) segments; kind "s" segments must agree."""
    o_parts: List[str] = []
    p_parts: List[str] = []
    edits: List[Tuple[int, int, int, int, str]] = []
    o_pos = p_pos = 0
    for o, p, kind in segs:
        if kind == "s":
            if o != p:
                raise ValueError("static segment differs between original and perturbed text")
        elif o != p:
            edits.append((o_pos, o_pos + len(o), p_pos, p_pos + len(p), kind))
        o_parts.append(o)
        p_parts.append(p)
        o_pos += len(o)
        p_pos += len(p)
    return DocPerturbation(True, "ok", "".join(o_parts), "".join(p_parts), edits, dict(info or {}))


# ---------------------------------------------------------------------------- value-line lexical alignment (traces)
def _lexical_segments(s: str) -> Optional[List[Tuple[int, int, str, str]]]:
    """Python-lexical segmentation of a one-line repr: tokens (NUMBER/STRING/OP/NAME) plus whitespace gaps ("WS")."""
    toks: List[Tuple[int, int, str]] = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(s).readline):
            if t.type in (tokenize.NUMBER, tokenize.STRING, tokenize.OP, tokenize.NAME):
                if t.start[0] != 1 or t.end[0] != 1:
                    return None
                toks.append((t.start[1], t.end[1], tokenize.tok_name[t.type]))
            elif t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT):
                return None
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    segs: List[Tuple[int, int, str, str]] = []
    pos = 0
    for a, b, ty in toks:
        if a < pos:
            return None
        if a > pos:
            segs.append((pos, a, "WS", s[pos:a]))
        segs.append((a, b, ty, s[a:b]))
        pos = b
    if pos < len(s):
        segs.append((pos, len(s), "WS", s[pos:]))
    return segs


def _align_value(o: str, p: str, off: int) -> Tuple[Optional[int], str]:
    so, sp = _lexical_segments(o), _lexical_segments(p)
    same = (so is not None and sp is not None and len(so) == len(sp)
            and all(a[2] == b[2] and (a[2] not in ("OP", "WS") or a[3] == b[3]) for a, b in zip(so, sp)))
    if not same:
        return (0, "val_start") if off == 0 else (None, "val_structure_changed")
    for (a0, a1, ty, tx), (b0, _b1, _ty2, tx2) in zip(so, sp):
        if a0 <= off < a1:
            inner = off - a0
            if ty in ("OP", "WS"):
                return b0 + inner, "val_static"
            if inner == 0:
                return b0, f"val_{ty.lower()}_start"
            if ty == "NUMBER" and len(tx) == len(tx2):
                return b0 + inner, "val_number_digit"
            if ty == "STRING" and inner < len(tx2) - 1:
                return b0 + inner, "val_string_char"
            return None, f"val_inside_{ty.lower()}"
    return None, "val_offset_out_of_range"


def _intra_edit(kind: str, o: str, p: str, off: int) -> Tuple[Optional[int], str]:
    if kind == "num":
        return (off, "num_digit") if len(o) == len(p) else (None, "num_length_changed")
    if kind == "val":
        return _align_value(o, p, off)
    return None, f"inside_renamed_{kind}"


def map_target(pd: DocPerturbation, c0: int, c1: int) -> Tuple[Optional[int], str, Optional[int]]:
    """Map the target token's original char span [c0, c1) to its perturbed start.
    Returns (perturbed_start or None, role, perturbed start of an edited unit the token must cover or None)."""
    i = pd.edit_at(c0)
    if i is not None:
        o0, o1, p0, p1, kind = pd.edits[i]
        if c0 == o0:
            return p0, f"{kind}_start", p0
        off, role = _intra_edit(kind, pd.orig[o0:o1], pd.pert[p0:p1], c0 - o0)
        return (None if off is None else p0 + off), role, None
    cp = pd.map_static(c0)
    j = bisect.bisect_right(pd._o0, c0)               # first edit starting after c0
    if j < len(pd.edits) and pd.edits[j][0] < c1:     # e.g. token " count" = static space + renamed identifier
        return cp, f"{pd.edits[j][4]}_start", pd.edits[j][2]
    return cp, "static", None


def _is_static_role(role: str) -> bool:
    return role == "static" or role.endswith("_static")


def align_candidate(pd: DocPerturbation, orig_ids: Sequence[int], orig_offs: Sequence[Tuple[int, int]],
                    pert_ids: Sequence[int], pert_offs: Sequence[Tuple[int, int]], pert_starts: Sequence[int],
                    k_s: int, k_t: int, max_len: int) -> Dict[str, Any]:
    """Perturbed window + target for the original window tokens [k_s, k_t) predicting token k_t.
    status: "aligned" | "unaligned" (perturbed, but the target cannot be tracked) | "not_applicable"."""
    if not pd.applicable:
        return {"status": "not_applicable", "reason": pd.reason}
    if k_t >= len(orig_offs) or k_s >= k_t:
        return {"status": "not_applicable", "reason": "orig_offsets_short"}
    c0, c1 = orig_offs[k_t]
    s0 = orig_offs[k_s][0]
    if c1 <= c0:
        return {"status": "unaligned", "reason": "empty_target_span"}
    if not pd.overlaps(s0, c1):
        return {"status": "not_applicable", "reason": "no_edit_in_window"}
    cp, role, ep0 = map_target(pd, c0, c1)
    if cp is None:
        return {"status": "unaligned", "reason": role}
    lo, hi = bisect.bisect_left(pert_starts, cp), bisect.bisect_right(pert_starts, cp)
    if lo == hi:
        return {"status": "unaligned", "reason": "no_token_boundary", "role": role}
    static = _is_static_role(role)
    kp = None
    for k in range(lo, hi):
        if static:
            if int(pert_ids[k]) == int(orig_ids[k_t]):
                kp = k
                break
        elif pert_offs[k][1] > pert_offs[k][0]:
            kp = k
            break
    if kp is None:
        return {"status": "unaligned", "reason": "static_target_retokenized" if static else "empty_pert_token", "role": role}
    if ep0 is not None and pert_offs[kp][1] <= ep0:
        return {"status": "unaligned", "reason": "target_boundary_shift", "role": role}
    ksp = bisect.bisect_left(pert_starts, pd.map_lenient(s0))
    if ksp >= kp:
        return {"status": "unaligned", "reason": "empty_window", "role": role}
    win = [int(x) for x in pert_ids[ksp:kp]][-int(max_len):]
    return {"status": "aligned", "reason": "ok", "role": role, "window": win, "target": int(pert_ids[kp]),
            "orig_target": int(orig_ids[k_t]), "target_changed": int(pert_ids[kp]) != int(orig_ids[k_t])}


# ---------------------------------------------------------------------------- code: scope-exact alpha renaming
_BUILTIN_NAMES = frozenset(dir(builtins))
_KEYWORDS = frozenset(keyword.kwlist) | frozenset(getattr(keyword, "softkwlist", ()))
_NEVER_RENAME = frozenset({"self", "cls", "mcs", "metacls", "_", "__class__"})
_DYNAMIC_SCOPE_CALLS = frozenset({"locals", "vars", "eval", "exec", "globals", "dir"})


class _Scope:
    def __init__(self, kind: str, node: Optional[ast.AST], parent: Optional["_Scope"]):
        self.kind, self.node, self.parent = kind, node, parent
        self.children: List["_Scope"] = []
        self.bound: set = set()
        self.binds: List[Tuple[str, int, int, bool]] = []      # (name, lineno, col_byte, is_param) with positions
        self.loads: List[Tuple[str, int, int, bool]] = []      # (name, lineno, col_byte, in_fstring)
        self.declared: set = set()                             # global / nonlocal
        self.excluded: set = set()                             # bound without a renamable position
        self.dyn_calls: set = set()                            # locals()/vars()/eval/exec/globals()/dir() called here
        if parent is not None:
            parent.children.append(self)

    @property
    def dynamic(self) -> bool:
        return bool(self.dyn_calls)


def _all_args(a: ast.arguments) -> List[ast.arg]:
    out = list(getattr(a, "posonlyargs", [])) + list(a.args)
    if a.vararg is not None:
        out.append(a.vararg)
    out += list(a.kwonlyargs)
    if a.kwarg is not None:
        out.append(a.kwarg)
    return out


class _ScopeBuilder(ast.NodeVisitor):
    """Python scope tree with every binding / load position (defaults, decorators and annotations are evaluated in the
    enclosing scope; the first comprehension iterator too; walrus targets bind in the enclosing function)."""

    def __init__(self):
        self.module = _Scope("module", None, None)
        self.cur = self.module
        self.fdepth = 0
        self.kwarg_names: set = set()
        self.str_consts: set = set()
        self.module_defs: Counter = Counter()
        self.module_def_nodes: Dict[str, ast.AST] = {}
        self.module_nopos: Counter = Counter()

    def _bind(self, name: str, pos: Optional[Tuple[int, int]] = None, scope: Optional[_Scope] = None,
              is_param: bool = False) -> None:
        s = self.cur if scope is None else scope
        s.bound.add(name)
        if pos is None or self.fdepth > 0:
            s.excluded.add(name)
            if pos is None and s is self.module:
                self.module_nopos[name] += 1
        if pos is not None:
            s.binds.append((name, pos[0], pos[1], is_param))

    def _push(self, kind: str, node: ast.AST) -> _Scope:
        self.cur = _Scope(kind, node, self.cur)
        return self.cur

    def _pop(self, s: _Scope) -> None:
        self.cur = s.parent

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.cur.loads.append((node.id, node.lineno, node.col_offset, self.fdepth > 0))
        else:
            self._bind(node.id, (node.lineno, node.col_offset))

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.fdepth += 1
        try:
            self.generic_visit(node)
        finally:
            self.fdepth -= 1

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.str_consts.add(node.value)

    def visit_Global(self, node) -> None:
        self.cur.declared.update(node.names)

    visit_Nonlocal = visit_Global

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self._bind((a.asname or a.name).split(".")[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for a in node.names:
            if a.name != "*":
                self._bind(a.asname or a.name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._bind(node.name)
        for st in node.body:
            self.visit(st)

    def visit_MatchAs(self, node) -> None:
        if node.name:
            self._bind(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node) -> None:
        if node.name:
            self._bind(node.name)

    def visit_MatchMapping(self, node) -> None:
        if node.rest:
            self._bind(node.rest)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        for kw in node.keywords:
            if kw.arg:
                self.kwarg_names.add(kw.arg)
        if isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC_SCOPE_CALLS:
            self.cur.dyn_calls.add(node.func.id)
        self.generic_visit(node)

    def _args_outer(self, args: ast.arguments) -> None:
        for d in args.defaults:
            self.visit(d)
        for d in args.kw_defaults:
            if d is not None:
                self.visit(d)
        for a in _all_args(args):
            if a.annotation is not None:
                self.visit(a.annotation)

    def _args_inner(self, args: ast.arguments) -> None:
        for a in _all_args(args):
            self._bind(a.arg, (a.lineno, a.col_offset), is_param=True)

    def visit_FunctionDef(self, node) -> None:
        for d in node.decorator_list:
            self.visit(d)
        self._args_outer(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        if self.cur is self.module:
            self.module_defs[node.name] += 1
            self.module_def_nodes[node.name] = node
        self._bind(node.name)
        s = self._push("func", node)
        self._args_inner(node.args)
        for st in node.body:
            self.visit(st)
        self._pop(s)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._args_outer(node.args)
        s = self._push("func", node)
        self._args_inner(node.args)
        self.visit(node.body)
        self._pop(s)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for d in node.decorator_list:
            self.visit(d)
        for b in node.bases:
            self.visit(b)
        for k in node.keywords:
            self.visit(k.value)
        self._bind(node.name)
        s = self._push("class", node)
        for st in node.body:
            self.visit(st)
        self._pop(s)

    def _comp(self, node, elts: Sequence[ast.AST]) -> None:
        gens = node.generators
        self.visit(gens[0].iter)
        s = self._push("comp", node)
        for i, g in enumerate(gens):
            if i:
                self.visit(g.iter)
            self.visit(g.target)
            for c in g.ifs:
                self.visit(c)
        for e in elts:
            self.visit(e)
        self._pop(s)

    def visit_ListComp(self, node) -> None:
        self._comp(node, [node.elt])

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node) -> None:
        self._comp(node, [node.key, node.value])

    def visit_NamedExpr(self, node) -> None:
        self.visit(node.value)
        s = self.cur
        while s.kind == "comp" and s.parent is not None:
            s = s.parent
        t = node.target
        self._bind(t.id, (t.lineno, t.col_offset), scope=s)


def _scope_iter(s: _Scope):
    yield s
    for ch in s.children:
        yield from _scope_iter(ch)


def _is_unit(s: _Scope) -> bool:
    """Renaming units: function/comprehension scopes not nested inside another function (top-level defs, methods,
    module/class-level lambdas and comprehensions). Nested functions belong to their outermost unit."""
    if s.kind not in ("func", "comp"):
        return False
    p = s.parent
    while p is not None:
        if p.kind in ("func", "comp"):
            return False
        p = p.parent
    return True


def _resolves_within(S: _Scope, name: str, U: _Scope) -> bool:
    """Does a load of `name` in scope S resolve to a binding inside unit U (Python LEGB with class-scope skipping)?"""
    s = S
    while s is not None:
        if name in s.declared:
            return False
        if (s.kind in ("func", "comp") or s is S) and name in s.bound:
            return True
        if s is U:
            return False
        s = s.parent
    return False


def plan_python_renames(src: str) -> Tuple[Optional[List[Tuple[int, int, str, str]]], Dict[str, Any]]:
    """Scope-exact alpha-renaming plan: sorted (start, end, new_name, "id") edits over `src`, or (None, info)."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        return None, {"reason": f"parse_error:{type(e).__name__}"}
    sb = _ScopeBuilder()
    try:
        sb.visit(tree)
    except RecursionError:
        return None, {"reason": "scope_recursion"}
    line_starts = [0] + [m.end() for m in re.finditer("\n", src)]

    def _off(lineno: int, col_b: int) -> Optional[int]:
        if lineno < 1 or lineno > len(line_starts):
            return None
        ls = line_starts[lineno - 1]
        le = line_starts[lineno] - 1 if lineno < len(line_starts) else len(src)
        line = src[ls:le]
        cc = col_b if line.isascii() else len(line.encode("utf-8")[:col_b].decode("utf-8", errors="ignore"))
        return ls + cc

    def _ok_at(o: Optional[int], name: str) -> bool:
        if o is None or src[o:o + len(name)] != name:
            return False
        if o > 0 and (src[o - 1].isalnum() or src[o - 1] == "_"):
            return False
        e = o + len(name)
        return not (e < len(src) and (src[e].isalnum() or src[e] == "_"))

    def _prefix(cands: Sequence[str]) -> Optional[str]:
        for p in cands:
            if not re.search(rf"\b{re.escape(p)}\d+\b", src):
                return p
        return None

    vpre, hpre = _prefix(("_v", "_w", "_u", "_q", "_z")), _prefix(("_h", "_g", "_f"))
    edits: Dict[int, Tuple[int, str, str]] = {}
    info: Counter = Counter()
    every = list(_scope_iter(sb.module))
    for U in [s for s in every if _is_unit(s)]:
        info["n_units"] += 1
        scopes = list(_scope_iter(U))
        if vpre is None:
            break
        if any(s.dynamic for s in scopes):
            info["n_units_dynamic_skipped"] += 1
            continue
        bound_fn: set = set()
        excl: set = set()
        for s in scopes:
            if s.kind in ("func", "comp"):
                bound_fn |= s.bound
            else:
                excl |= s.bound                       # class attributes inside the unit
            excl |= s.excluded | s.declared
            for (n, _ln, _cb, inf) in s.loads:
                if inf or not _resolves_within(s, n, U):
                    excl.add(n)
        params = {n for s in scopes for (n, _ln, _cb, isp) in s.binds if isp}
        excl |= params & sb.kwarg_names
        R = {n for n in bound_fn - excl
             if n not in _BUILTIN_NAMES and n not in _KEYWORDS and n not in _NEVER_RENAME
             and not (n.startswith("__") and n.endswith("__")) and n not in sb.str_consts}
        if not R:
            continue
        occ: Dict[str, set] = {}
        for s in scopes:
            for (n, ln, cb, _x) in s.binds + s.loads:
                if n in R:
                    occ.setdefault(n, set()).add((ln, cb))
        resolved: Dict[str, List[int]] = {}
        for n in sorted(R):
            offs = [_off(ln, cb) for (ln, cb) in sorted(occ.get(n, ()))]
            if offs and all(_ok_at(o, n) for o in offs) and not any(o in edits for o in offs):
                resolved[n] = sorted(set(int(o) for o in offs))
            else:
                info["n_names_unverifiable"] += 1
        names = sorted(resolved, key=lambda n: (resolved[n][0], n))
        for k, n in enumerate(names):
            for o in resolved[n]:
                edits[o] = (o + len(n), f"{vpre}{k}", "id")
            info["n_names_renamed"] += 1
            info["n_occurrences"] += len(resolved[n])
        info["n_units_renamed"] += int(bool(names))
    # module-private helper functions (`def _name` at module level, referenced only as the module global). A function-
    # local locals() cannot see module helpers; globals()/eval/exec anywhere, or any dynamic call at module level, can.
    helper_blocked = bool(sb.module.dyn_calls) or any(s.dyn_calls & {"globals", "eval", "exec"} for s in every)
    if hpre is not None and not helper_blocked:
        non_module = set().union(*[s.bound for s in every if s is not sb.module]) if len(every) > 1 else set()
        declared_any = set().union(*[s.declared for s in every])
        fstr = {n for s in every for (n, _l, _c, inf) in s.loads if inf}
        mod_binds = Counter(n for (n, _l, _c, _p) in sb.module.binds)
        k = 0
        for name in sorted(sb.module_defs):
            if (sb.module_defs[name] != 1 or not re.fullmatch(r"_[A-Za-z0-9]\w*", name) or name.startswith("__")
                    or name in non_module or name in declared_any or name in fstr or name in sb.str_consts
                    or mod_binds.get(name) or sb.module_nopos.get(name, 0) != 1):
                continue
            node = sb.module_def_nodes[name]
            o_def = _off(node.lineno, node.col_offset)
            m = re.compile(r"(?:async\s+)?def\s+").match(src, o_def) if o_def is not None else None
            offs = [m.end()] if m is not None else [None]
            offs += [_off(ln, cb) for s in every for (n, ln, cb, _inf) in s.loads if n == name]
            if not all(_ok_at(o, name) for o in offs) or any(o in edits for o in offs):
                info["n_helpers_unverifiable"] += 1
                continue
            for o in sorted(set(offs)):
                edits[o] = (o + len(name), f"{hpre}{k}", "id")
            k += 1
            info["n_helpers_renamed"] += 1
            info["n_occurrences"] += len(set(offs))
    out = sorted((o, e, new, kind) for o, (e, new, kind) in edits.items())
    for a, b in zip(out, out[1:]):
        if a[1] > b[0]:
            return None, {"reason": "overlapping_edits", **dict(info)}
    return out, dict(info)


def _ast_signature(tree: ast.AST) -> List[str]:
    sig: List[str] = []
    for n in ast.walk(tree):
        sig.append(type(n).__name__)
        if isinstance(n, ast.Attribute):
            sig.append("." + n.attr)
        elif isinstance(n, ast.Constant):
            sig.append(repr(n.value)[:48])
        elif isinstance(n, ast.keyword):
            sig.append(f"kw={n.arg}")
    return sig


def perturb_python_source(src: str) -> DocPerturbation:
    edits, info = plan_python_renames(src)
    if edits is None:
        return DocPerturbation(False, str(info.get("reason", "plan_failed")), info=info)
    if not edits:
        return DocPerturbation(False, "no_renamable_identifiers", info=info)
    segs: List[Tuple[str, str, str]] = []
    pos = 0
    for o, e, new, kind in edits:
        segs.append((src[pos:o], src[pos:o], "s"))
        segs.append((src[o:e], new, kind))
        pos = e
    segs.append((src[pos:], src[pos:], "s"))
    pd = doc_from_segments(segs, info)
    try:
        t0, t1 = ast.parse(src), ast.parse(pd.pert)
    except (SyntaxError, ValueError, RecursionError):
        return DocPerturbation(False, "renamed_source_unparsable", info=info)
    if _ast_signature(t0) != _ast_signature(t1):
        return DocPerturbation(False, "rename_changed_ast_shape", info=info)
    return pd


# ---------------------------------------------------------------------------- trace: parse, rename / shift, re-execute
_TRACE_SHORT_NAMES = list("pqrtmkzwghcefj")
_TRACE_LONG_NAMES = ["vals", "nums", "seq", "arr", "acc", "res", "lst", "buf", "tot", "cnt", "items", "data"]
_WORDSET = frozenset(PE._WORDS)
_WORD_LIT = re.compile(r"'([a-z]{3,})'")


def _shift_int(v: int, rng: random.Random, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    """Deterministic small shift (+-1..3), preferring the same digit count, staying in [lo, hi]."""
    deltas = [1, -1, 2, -2, 3, -3]
    rng.shuffle(deltas)
    for same_digits in (True, False):
        for dl in deltas:
            w = v + dl
            if (lo is not None and w < lo) or (hi is not None and w > hi):
                continue
            if same_digits and len(str(w)) != len(str(v)):
                continue
            return w
    return v


def parse_trace_doc(text: str) -> Optional[List[List[Dict[str, Any]]]]:
    """Parse PE.make_trace_doc output back into blocks of {"stmt", "compound", "value"}."""
    lines = text.split("\n")
    blocks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln == "":
            if cur:
                blocks.append(cur)
                cur = []
            i += 1
            continue
        if not ln.startswith(">>> "):
            return None
        stmt = [ln[4:]]
        i += 1
        compound = False
        while i < len(lines) and lines[i].startswith("... "):
            stmt.append(lines[i][4:])
            i += 1
            compound = True
        if compound:
            if i < len(lines) and lines[i] == "...":
                i += 1
            else:
                return None
            cur.append({"stmt": "\n".join(stmt), "compound": True, "value": None})
            continue
        value = None
        if i < len(lines) and lines[i] != "" and not lines[i].startswith(">>> ") and lines[i] != "...":
            value = lines[i]
            i += 1
        cur.append({"stmt": stmt[0], "compound": False, "value": value})
    if cur:
        blocks.append(cur)
    return blocks


def render_trace_lines(blocks: Sequence[Sequence[Dict[str, Any]]]) -> List[str]:
    out: List[str] = []
    for blk in blocks:
        for st in blk:
            ls = st["stmt"].split("\n")
            out.append(">>> " + ls[0])
            out.extend("... " + x for x in ls[1:])
            if len(ls) > 1:
                out.append("...")
            if st["value"] is not None:
                out.append(st["value"])
        out.append("")
    return out


def exec_trace_block(stmts: Sequence[str]) -> List[Optional[str]]:
    """Execute one block exactly like PE.make_trace_doc (eval if possible, else exec) and return the reprs."""
    ns: Dict[str, Any] = {}
    g = {"__builtins__": builtins}
    vals: List[Optional[str]] = []
    for s in stmts:
        try:
            code = compile(s, "<trace>", "eval")
        except SyntaxError:
            exec(compile(s, "<trace>", "exec"), g, ns)  # noqa: S102 - our own deterministic generator output
            vals.append(None)
            continue
        v = eval(code, g, ns)  # noqa: S307
        vals.append(None if v is None else repr(v))
    return vals


def _stmt_tokens(stmt: str) -> List[Tuple[int, str, int, int, int]]:
    toks = []
    for t in tokenize.generate_tokens(io.StringIO(stmt + "\n").readline):
        if t.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING, tokenize.OP) and t.start[0] == t.end[0]:
            toks.append((t.type, t.string, t.start[0] - 1, t.start[1], t.end[1]))
    return toks


def _perturb_trace_block(stmts: Sequence[str], rng: random.Random, rename: bool = True):
    """Rename bound variables, swap word literals, shift integer literals >= 2. Returns (new_stmts, edits, meta) with
    edits[s] = [(line_idx, col0, col1, new_text, kind)]."""
    toks = [_stmt_tokens(s) for s in stmts]
    used = {tt[1] for ts in toks for tt in ts if tt[0] == tokenize.NAME}
    rmap: Dict[str, str] = {}
    wmap: Dict[str, str] = {}
    if rename:
        bound: List[str] = []
        for s in stmts:
            for n in ast.walk(ast.parse(s)):
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id not in bound:
                    bound.append(n.id)
        for v in bound:
            if v in _BUILTIN_NAMES or v in _KEYWORDS:
                continue
            pool = _TRACE_SHORT_NAMES if len(v) == 1 else _TRACE_LONG_NAMES
            avail = [p for p in pool if p not in used and p not in rmap.values() and p not in _BUILTIN_NAMES]
            if avail:
                rmap[v] = rng.choice(avail)
        words = sorted({m.group(1) for ts in toks for tt in ts if tt[0] == tokenize.STRING
                        for m in [_WORD_LIT.fullmatch(tt[1])] if m and m.group(1) in _WORDSET})
        for w in words:
            avail = [x for x in PE._WORDS if x not in words and x not in wmap.values()]
            if avail:
                wmap[w] = rng.choice(avail)
    new_stmts: List[str] = []
    all_edits: List[List[Tuple[int, int, int, str, str]]] = []
    n_lit = 0
    for s, ts in zip(stmts, toks):
        e_s: List[Tuple[int, int, int, str, str]] = []
        for k, (ty, st, li, c0, c1) in enumerate(ts):
            prev = ts[k - 1][1] if k > 0 else None
            nxt = ts[k + 1][1] if k + 1 < len(ts) else None
            if ty == tokenize.NAME and st in rmap:
                if prev == "." or (nxt == "=" and prev in ("(", ",")):
                    continue                                          # attribute / keyword-argument name
                e_s.append((li, c0, c1, rmap[st], "id"))
            elif ty == tokenize.NUMBER and st.isdigit() and int(st) >= 2:
                nv = _shift_int(int(st), rng, lo=2)
                if nv != int(st):
                    e_s.append((li, c0, c1, str(nv), "num"))
                    n_lit += 1
            elif ty == tokenize.STRING and wmap:
                m = _WORD_LIT.fullmatch(st)
                if m and m.group(1) in wmap:
                    e_s.append((li, c0, c1, "'" + wmap[m.group(1)] + "'", "str"))
        lines = s.split("\n")
        for li in range(len(lines)):
            le = sorted((e for e in e_s if e[0] == li), key=lambda e: e[1])
            parts: List[str] = []
            pos = 0
            for (_li, a, b, new, _k) in le:
                parts.append(lines[li][pos:a])
                parts.append(new)
                pos = b
            parts.append(lines[li][pos:])
            lines[li] = "".join(parts)
        new_stmts.append("\n".join(lines))
        all_edits.append(e_s)
    return new_stmts, all_edits, {"renamed": dict(rmap), "words": dict(wmap), "n_literals": n_lit}


def _trace_segments(blocks_o, blocks_p, edits) -> List[Tuple[str, str, str]]:
    segs: List[Tuple[str, str, str]] = []
    for blk_o, blk_p, blk_e in zip(blocks_o, blocks_p, edits):
        for st_o, st_p, e_s in zip(blk_o, blk_p, blk_e):
            lines = st_o["stmt"].split("\n")
            for li, line in enumerate(lines):
                pre = ">>> " if li == 0 else "... "
                segs.append((pre, pre, "s"))
                pos = 0
                for (_li, a, b, new, kind) in sorted((e for e in e_s if e[0] == li), key=lambda e: e[1]):
                    segs.append((line[pos:a], line[pos:a], "s"))
                    segs.append((line[a:b], new, kind))
                    pos = b
                segs.append((line[pos:], line[pos:], "s"))
                segs.append(("\n", "\n", "s"))
            if len(lines) > 1:
                segs.append(("...\n", "...\n", "s"))
            if st_o["value"] is not None:
                segs.append((st_o["value"], st_p["value"], "val"))
                segs.append(("\n", "\n", "s"))
        segs.append(("\n", "\n", "s"))
    if segs and segs[-1] == ("\n", "\n", "s"):
        segs.pop()
    return segs


def perturb_trace_document(text: str, rng: random.Random) -> DocPerturbation:
    blocks = parse_trace_doc(text)
    if blocks is None:
        return DocPerturbation(False, "trace_parse_failed")
    if "\n".join(render_trace_lines(blocks)) != text:
        return DocPerturbation(False, "trace_render_mismatch")
    info: Counter = Counter()
    pert_blocks, all_edits = [], []
    for blk in blocks:
        stmts = [st["stmt"] for st in blk]
        try:
            ref_vals = exec_trace_block(stmts)
        except Exception:
            return DocPerturbation(False, "trace_replay_error")
        if ref_vals != [st["value"] for st in blk]:
            return DocPerturbation(False, "trace_replay_mismatch")
        new_blk, edits = None, None
        for rename in (True, False):
            try:
                ns, ed, meta = _perturb_trace_block(stmts, rng, rename=rename)
                vals = exec_trace_block(ns)
            except Exception:
                continue
            if any((v is None) != (st["value"] is None) for v, st in zip(vals, blk)):
                continue
            new_blk = [{"stmt": s2, "compound": st["compound"], "value": v} for s2, st, v in zip(ns, blk, vals)]
            edits = ed
            info["n_vars_renamed"] += len(meta["renamed"])
            info["n_words_swapped"] += len(meta["words"])
            info["n_literals_shifted"] += meta["n_literals"]
            info["n_blocks_literal_only"] += int(not rename)
            break
        if new_blk is None:
            new_blk, edits = [dict(st) for st in blk], [[] for _ in blk]
            info["n_blocks_unperturbed"] += 1
        pert_blocks.append(new_blk)
        all_edits.append(edits)
    info["n_blocks"] = len(blocks)
    pd = doc_from_segments(_trace_segments(blocks, pert_blocks, all_edits), dict(info))
    if pd.orig != text:
        return DocPerturbation(False, "trace_segment_mismatch")
    if not pd.edits:
        return DocPerturbation(False, "trace_no_edits", info=dict(info))
    return pd


# ---------------------------------------------------------------------------- math: replayed generator, recomputed numbers
_PCTS = [5, 10, 12, 15, 20, 25, 30, 40, 75]
_MATH_TEMPLATES: Dict[int, str] = {
    0: "Problem {idx}. Compute {a} × {b}.\nSolution. {a} × {b} = {a} × {bt} + {a} × {bo} = {abt} + {abo} = {ab}.\n"
       "Answer: {ab}",
    1: "Problem {idx}. Each {cont} holds {per} {thing}. {nm} buys {n} {cont}s and already has {extra} {thing}. "
       "How many {thing} does {nm} have now?\nSolution. {n} × {per} = {npr}. {npr} + {extra} = {tot}.\nAnswer: {tot}",
    2: "Problem {idx}. Add {x0}, {x1} and {x2}.\nSolution. {x0} + {x1} = {s1}. {s1} + {x2} = {tot}.\nAnswer: {tot}",
    3: "Problem {idx}. What is {p}% of {base}?\nSolution. {base} × {p} = {bp}. {bp} / 100 = {res}.\nAnswer: {res}",
    4: "Problem {idx}. {nm} shares {n} stickers equally among {d} friends. How many does each friend get, and how many "
       "are left over?\nSolution. {d} × {q} = {dq}. {n} - {dq} = {r}.\nAnswer: {q} each, {r} left over",
    5: "Problem {idx}. Solve {k}{var} + {c} = {rhs}.\nSolution. {k}{var} = {rhs} - {c} = {kx}. {var} = {kx} / {k} = {x}.\n"
       "Answer: {var} = {x}",
    6: "Problem {idx}. A train travels at {sp} km per hour for {hrs} hours and {mins} minutes. How far does it go?\n"
       "Solution. {sp} × {hrs} = {sh}. {mins} minutes is {mins}/60 of an hour, so {sp} × {mins} / 60 = {sm}. "
       "{sh} + {sm} = {dist}.\nAnswer: {dist} km",
}
_MATH_WORD_FIELDS = frozenset({"nm", "cont", "thing", "var"})
_FMT = string.Formatter()


def _math_params(rng: random.Random) -> Tuple[int, Dict[str, Any]]:
    """Consumes `rng` exactly like PE._math_problem."""
    kind = rng.randrange(7)
    P: Dict[str, Any] = {"nm": rng.choice(PE._NAMES)}
    if kind == 0:
        P["a"], P["b"] = rng.randint(13, 99), rng.randint(13, 99)
    elif kind == 1:
        P["cont"], P["thing"] = rng.choice(PE._ITEMS)
        P["per"], P["n"], P["extra"] = rng.randint(6, 48), rng.randint(3, 25), rng.randint(1, 40)
    elif kind == 2:
        xs = [rng.randint(100, 2999) for _ in range(3)]
        P["x0"], P["x1"], P["x2"] = xs
    elif kind == 3:
        P["p"] = rng.choice(_PCTS)
        P["base"] = rng.randint(2, 60) * 20
    elif kind == 4:
        P["d"] = rng.randint(3, 19)
        P["n"] = rng.randint(100, 2000)
    elif kind == 5:
        P["k"], P["x"], P["c"] = rng.randint(2, 12), rng.randint(2, 30), rng.randint(1, 99)
        P["var"] = "x"
    else:
        P["sp"], P["hrs"], P["mins"] = rng.randint(30, 95), rng.randint(1, 6), rng.choice([0, 15, 30, 45])
    return kind, P


def _math_values(kind: int, P: Dict[str, Any]) -> Dict[str, Any]:
    v = dict(P)
    if kind == 0:
        bt, bo = (P["b"] // 10) * 10, P["b"] % 10
        v.update(bt=bt, bo=bo, abt=P["a"] * bt, abo=P["a"] * bo, ab=P["a"] * P["b"])
    elif kind == 1:
        v.update(npr=P["n"] * P["per"], tot=P["n"] * P["per"] + P["extra"])
    elif kind == 2:
        s1 = P["x0"] + P["x1"]
        v.update(s1=s1, tot=s1 + P["x2"])
    elif kind == 3:
        bp = P["base"] * P["p"]
        v.update(bp=bp, res=bp // 100)
    elif kind == 4:
        q, r = divmod(P["n"], P["d"])
        v.update(q=q, r=r, dq=P["d"] * q)
    elif kind == 5:
        v.update(rhs=P["k"] * P["x"] + P["c"], kx=P["k"] * P["x"])
    else:
        sh, sm = P["sp"] * P["hrs"], P["sp"] * P["mins"] // 60
        v.update(sh=sh, sm=sm, dist=sh + sm)
    return v


def _perturb_math_params(kind: int, P: Dict[str, Any], prng: random.Random) -> Dict[str, Any]:
    Q = dict(P)
    Q["nm"] = prng.choice([x for x in PE._NAMES if x != P["nm"]])
    if kind == 0:
        Q["a"], Q["b"] = _shift_int(P["a"], prng, 13, 99), _shift_int(P["b"], prng, 13, 99)
    elif kind == 1:
        Q["cont"], Q["thing"] = prng.choice([it for it in PE._ITEMS if it[0] != P["cont"]])
        Q["per"] = _shift_int(P["per"], prng, 6, 48)
        Q["n"] = _shift_int(P["n"], prng, 3, 25)
        Q["extra"] = _shift_int(P["extra"], prng, 1, 40)
    elif kind == 2:
        for key in ("x0", "x1", "x2"):
            Q[key] = _shift_int(P[key], prng, 100, 2999)
    elif kind == 3:
        Q["p"] = prng.choice([p for p in _PCTS if p != P["p"]])
        Q["base"] = 20 * _shift_int(P["base"] // 20, prng, 2, 60)
    elif kind == 4:
        Q["d"], Q["n"] = _shift_int(P["d"], prng, 3, 19), _shift_int(P["n"], prng, 100, 2000)
    elif kind == 5:
        Q["k"], Q["x"], Q["c"] = _shift_int(P["k"], prng, 2, 12), _shift_int(P["x"], prng, 2, 30), _shift_int(P["c"], prng, 1, 99)
        Q["var"] = prng.choice(["y", "n", "t", "m", "z"])
    else:
        Q["sp"], Q["hrs"] = _shift_int(P["sp"], prng, 30, 95), _shift_int(P["hrs"], prng, 1, 6)
        Q["mins"] = prng.choice([m for m in (0, 15, 30, 45) if m != P["mins"]])
    return Q


def math_doc_perturbation(gen_seed: int, prng: random.Random, n_problems: int = 12) -> DocPerturbation:
    """Replay PE.make_math_doc(gen_seed) with perturbed operands / names; every derived number is recomputed."""
    rng = random.Random(gen_seed)
    segs: List[Tuple[str, str, str]] = []
    for i in range(n_problems):
        kind, P = _math_params(rng)
        Q = _perturb_math_params(kind, P, prng)
        vo, vp = _math_values(kind, P), _math_values(kind, Q)
        vo["idx"] = vp["idx"] = i + 1
        if i:
            segs.append(("\n\n", "\n\n", "s"))
        for lit, fld, _spec, _conv in _FMT.parse(_MATH_TEMPLATES[kind]):
            if lit:
                segs.append((lit, lit, "s"))
            if fld is not None:
                kind_f = "s" if fld == "idx" else ("word" if fld in _MATH_WORD_FIELDS else "num")
                segs.append((str(vo[fld]), str(vp[fld]), kind_f))
    segs.append(("\n", "\n", "s"))
    return doc_from_segments(segs, {"n_problems": n_problems})


# ---------------------------------------------------------------------------- dispatch
def perturb_document(doc: Dict[str, Any], seed: int) -> DocPerturbation:
    t = doc["type"]
    try:
        if t == "code":
            full = doc.get("full_text") or doc["text"]
            if not full.startswith(doc["text"]):
                return DocPerturbation(False, "code_full_text_mismatch")
            return perturb_python_source(full)
        if t == "trace":
            return perturb_trace_document(doc["text"], random.Random(_sha_int(seed, doc["source"])))
        if t == "math":
            m = re.fullmatch(r"math/s(\d+)", str(doc["source"]))
            if m is None:
                return DocPerturbation(False, "math_source_not_generated")
            pd = math_doc_perturbation(int(m.group(1)), random.Random(_sha_int(seed, doc["source"])))
            if pd.orig != doc["text"]:
                return DocPerturbation(False, "math_replica_mismatch")
            return pd
    except Exception as e:  # pragma: no cover - one odd document must never kill a long run
        return DocPerturbation(False, f"perturb_error:{type(e).__name__}")
    return DocPerturbation(False, "prose_not_perturbed" if t == "prose" else f"{t}_not_perturbed")


# ================================================================================================ Stage 2: survival
@dataclass
class SurvivalRule:
    p_donor_min: float = 0.5
    gap_min: float = 0.75
    require_argmax: bool = True


@torch.no_grad()
def last_token_stats(mod, seqs: Sequence[Sequence[int]], targets: Sequence[int], pad_id: int, bs: int = 8
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Left-padded batched NLL of `targets` at the last position + last-position argmax."""
    dev = next(mod.parameters()).device
    nll = np.zeros(len(seqs), dtype=np.float64)
    amax = np.zeros(len(seqs), dtype=np.int64)
    for st in range(0, len(seqs), bs):
        sub = [list(s) for s in seqs[st:st + bs]]
        ids, am = PE._pad_left(sub, pad_id)
        lp = F.log_softmax(_last_logits(mod, ids.to(dev), am.to(dev)).float(), dim=-1)
        t = torch.tensor([int(x) for x in targets[st:st + bs]], device=lp.device, dtype=torch.long)
        nll[st:st + len(sub)] = (-lp.gather(-1, t[:, None]).squeeze(-1)).double().cpu().numpy()
        amax[st:st + len(sub)] = lp.argmax(-1).cpu().numpy()
        del lp
    return nll, amax


@torch.no_grad()
def donor_last_probs(mD, seqs: Sequence[Sequence[int]], pad_id: int, bs: int = 8) -> torch.Tensor:
    dev = next(mD.parameters()).device
    out = []
    for st in range(0, len(seqs), bs):
        ids, am = PE._pad_left([list(s) for s in seqs[st:st + bs]], pad_id)
        out.append(F.softmax(_last_logits(mD, ids.to(dev), am.to(dev)).float(), dim=-1).cpu())
    return torch.cat(out, 0)


def stage2_align(tok, docs_by_id: Dict[str, Dict[str, Any]], chunks, cands, ctx: int, seed: int) -> Dict[str, Any]:
    """Perturb every document that holds a candidate and track each candidate's target into the perturbed text."""
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for c in cands:
        by_doc.setdefault(c["doc_id"], []).append(c)
    doc_info: Dict[str, Any] = {}
    for doc_id in sorted(by_doc):
        cs = by_doc[doc_id]
        doc = docs_by_id[doc_id]
        pd = perturb_document(doc, seed)
        doc_info[doc_id] = {"type": doc["type"], "applicable": pd.applicable, "reason": pd.reason, "n_edits": len(pd.edits),
                            **{k: v for k, v in pd.info.items() if isinstance(v, (int, float, str))}}
        if not pd.applicable:
            for c in cs:
                c["pert"] = {"status": "not_applicable", "reason": pd.reason}
            continue
        orig_ids, orig_offs = encode_with_offsets(tok, doc["text"])
        L = min(len(pd.pert), pd.map_lenient(len(doc["text"])) + 256)
        pert_ids, pert_offs = encode_with_offsets(tok, pd.pert[:L])
        if not orig_offs or not pert_offs:
            for c in cs:
                c["pert"] = {"status": "not_applicable", "reason": "offsets_unavailable"}
            continue
        pert_starts = [o[0] for o in pert_offs]
        for c in cs:
            ch = chunks[c["ci"]]
            k_s = int(ch["doc_off"])
            k_t = k_s + int(c["j"]) + 1
            if [int(x) for x in orig_ids[k_s:k_s + len(ch["ids"])]] != [int(x) for x in ch["ids"]]:
                c["pert"] = {"status": "not_applicable", "reason": "orig_tokenization_mismatch"}
                continue
            c["pert"] = align_candidate(pd, orig_ids, orig_offs, pert_ids, pert_offs, pert_starts, k_s, k_t, ctx)
    return doc_info


def stage2_survival(mR, mD, cands, pad_id: int, bs: int, rule: SurvivalRule) -> None:
    rows = [c for c in cands if c.get("pert", {}).get("status") == "aligned"]
    if not rows:
        return
    seqs = [c["pert"]["window"] for c in rows]
    tg = [c["pert"]["target"] for c in rows]
    nR, aR = last_token_stats(mR, seqs, tg, pad_id, bs)
    nD, aD = last_token_stats(mD, seqs, tg, pad_id, bs)
    for c, a, b, ar, ad in zip(rows, nR, nD, aR, aD):
        p = c["pert"]
        y = int(p["target"])
        p.update(nll_R=float(a), nll_D=float(b), amax_R=int(ar), amax_D=int(ad), pR=float(np.exp(-a)),
                 pD=float(np.exp(-b)), gap=float(a - b))
        kills = []
        if p["pD"] < rule.p_donor_min or (rule.require_argmax and int(ad) != y):
            kills.append("donor_lost")
        if rule.require_argmax and int(ar) == y:
            kills.append("recipient_solved")
        if p["gap"] < rule.gap_min:
            kills.append("gap_collapsed")
        p["survived"] = not kills
        p["kill_reasons"] = kills


def apply_keep_policy(cands, prose_policy: str, inapplicable_policy: str) -> None:
    for c in cands:
        st = c.get("pert", {}).get("status")
        if st == "aligned":
            c["keep"] = bool(c["pert"].get("survived", False))
        elif c["type"] == "prose":
            c["keep"] = prose_policy == "keep"
        else:
            c["keep"] = inapplicable_policy == "keep"


def _cand_row(c: Dict[str, Any], chunks, tok, n_tail: int = 40) -> Dict[str, Any]:
    ids = chunks[c["ci"]]["ids"]
    row = {"uid": c["uid"], "source": c["source"], "type": c["type"], "gap": round(c["gap"], 4), "pD": round(c["pD"], 4),
           "pR": round(c["pR"], 5), "ctx_len": c["j"] + 1, "ctx_tail": _decode(tok, ids[max(0, c["j"] - n_tail):c["j"] + 1]),
           "target": _decode(tok, [ids[c["j"] + 1]]), "recipient_argmax": _decode(tok, [c["yR"]])}
    p = c.get("pert")
    if p:
        row["pert_status"] = p.get("status")
        row["pert_reason"] = p.get("reason")
        if p.get("status") == "aligned":
            row.update(pert_role=p.get("role"), pert_tail=_decode(tok, p["window"][-n_tail:]),
                       pert_target=_decode(tok, [p["target"]]), pert_pD=round(p.get("pD", float("nan")), 4),
                       pert_pR=round(p.get("pR", float("nan")), 5), pert_gap=round(p.get("gap", float("nan")), 4),
                       survived=p.get("survived"), kill_reasons=p.get("kill_reasons"))
    return row


def survival_stats(cands, chunks, tok, n_examples: int = 4) -> Dict[str, Any]:
    by: Dict[str, Any] = {}
    ex: Dict[str, Any] = {}
    for t in SOURCE_TYPES:
        cs = [c for c in cands if c["type"] == t]
        al = [c for c in cs if c["pert"]["status"] == "aligned"]
        sv = [c for c in al if c["pert"].get("survived")]
        kl = [c for c in al if not c["pert"].get("survived")]
        by[t] = {
            "perturbation_applicable": t in PERTURBABLE_TYPES,
            "n_before": len(cs), "n_applicable": len(al), "n_not_applicable": len(cs) - len(al), "n_after": len(sv),
            "survival_rate": (len(sv) / len(al)) if al else None, "n_kept": int(sum(bool(c.get("keep")) for c in cs)),
            "not_applicable_reasons": dict(Counter(c["pert"]["reason"] for c in cs if c["pert"]["status"] != "aligned")),
            "kill_reasons": dict(Counter(k for c in kl for k in c["pert"].get("kill_reasons", []))),
            "target_roles": dict(Counter(c["pert"].get("role") for c in al)),
            "target_changed_frac": float(np.mean([c["pert"]["target_changed"] for c in al])) if al else None,
            "mean_gap_before": float(np.mean([c["gap"] for c in al])) if al else None,
            "mean_gap_after_survivors": float(np.mean([c["pert"]["gap"] for c in sv])) if sv else None,
            "mean_pR_before": float(np.mean([c["pR"] for c in cs])) if cs else None,
        }
        ex[t] = {"killed_memorization": [_cand_row(c, chunks, tok) for c in kl[:n_examples]],
                 "survived_algorithmic": [_cand_row(c, chunks, tok) for c in sv[:n_examples]]}
    tot_al = sum(v["n_applicable"] for v in by.values())
    tot_sv = sum(v["n_after"] for v in by.values())
    return {"by_domain": by, "examples": ex, "overall": {"n_before": len(cands), "n_applicable": tot_al, "n_after": tot_sv,
                                                         "survival_rate": (tot_sv / tot_al) if tot_al else None,
                                                         "n_kept": int(sum(bool(c.get("keep")) for c in cands))}}


# ================================================================================================ Stage 3: exact gradient Gram
def lane_geometry(cfg_exp, cfg0) -> Dict[str, int]:
    hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
    return {"hd": int(hd), "d": int(cfg0.hidden_size),
            "q0": int(cfg0.num_attention_heads * hd), "q1": int(cfg_exp.num_attention_heads * hd),
            "k0": int(cfg0.num_key_value_heads * hd), "f0": int(cfg0.intermediate_size), "f1": int(cfg_exp.intermediate_size)}


def rank1_gram(u: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Single-position Gram: K_ij = sum_l (u_il . u_jl)(a_il . a_jl) for u (N, L, d), a (N, L, m)."""
    return np.einsum("ijl,ijl->ij", np.einsum("ild,jld->ijl", u, u), np.einsum("ilm,jlm->ijl", a, a))


def factor_gram_pairwise(U_list: Sequence[Sequence[np.ndarray]], A_list: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
    """Exact <G_i, G_j>_F for G_i = concat_l U_il^T A_il via the factored identity sum_l sum_{t,s} (u_it.u_js)(a_it.a_js)
    (U_il: (T_i, d_l), A_il: (T_i, m_l)); never forms any G. O(N^2 T^2 (d+m)) reference implementation."""
    n = len(U_list)
    K = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            v = 0.0
            for l in range(len(U_list[i])):
                v += float(((np.asarray(U_list[i][l], np.float64) @ np.asarray(U_list[j][l], np.float64).T)
                            * (np.asarray(A_list[i][l], np.float64) @ np.asarray(A_list[j][l], np.float64).T)).sum())
            K[i, j] = K[j, i] = v
    return K


def factor_gram_materialized(U_list, A_list, n_cols: Optional[int] = None) -> np.ndarray:
    """Same Gram via per-layer materialisation G_il = U_il^T A_il (the production path, in float64)."""
    n = len(U_list)
    n_cols = n if n_cols is None else n_cols
    K = np.zeros((n, n_cols), dtype=np.float64)
    for l in range(len(U_list[0])):
        G = np.stack([(np.asarray(U_list[i][l], np.float64).T @ np.asarray(A_list[i][l], np.float64)).reshape(-1)
                      for i in range(n)])
        K += G @ G[:n_cols].T
    return K


def _gram_cols(buf: torch.Tensor, n_cols: int, acc64: bool, chunk: int = 1 << 16) -> Tuple[np.ndarray, np.ndarray]:
    N, D = buf.shape
    dt = torch.float64 if acc64 else torch.float32
    K = torch.zeros((N, n_cols), dtype=dt, device=buf.device)
    SQ = torch.zeros((N,), dtype=dt, device=buf.device)
    for c0 in range(0, D, chunk):
        X = buf[:, c0:c0 + chunk].to(dt)
        K += X @ X[:n_cols].T
        SQ += (X * X).sum(1)
        del X
    return K.double().cpu().numpy(), SQ.double().cpu().numpy()


def lane_gradient_grams(model32, seqs: Sequence[Sequence[int]], donor_probs: torch.Tensor, n_cols: int,
                        layers: Sequence[int], geo: Dict[str, int], pad_id: int, bs: int = 8, mem_gb: float = 12.0,
                        mode: str = "exact", log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Exact per-(layer, block) Grams of the donor-KL gradients w.r.t. the appended write columns at delta = 0.

    rows = all windows (pool first, then extra rows such as held-out tokens); columns = the first `n_cols` rows.
    K[(l, b)] (N, n_cols) and SQ[(l, b)] (N,) are exact (G_il = U_il^T A_il materialised per layer group, float64
    accumulation where supported); KD / SQD are the single-position (last token, rank-1) diagnostic Grams."""
    dev = next(model32.parameters()).device
    N, d = len(seqs), geo["d"]
    blocks: List[Tuple[str, int, int]] = []
    if geo["q1"] > geo["q0"]:
        blocks.append(("attn", geo["q1"] - geo["q0"], geo["q0"]))
    if geo["f1"] > geo["f0"]:
        blocks.append(("mlp", geo["f1"] - geo["f0"], geo["f0"]))
    if not blocks:
        raise ValueError("model has no appended quiet-lane slices")
    layers = list(layers)
    wdt = torch.float64 if next(model32.parameters()).dtype == torch.float64 else torch.float32   # float64 only in tests
    per_layer = (8 if wdt == torch.float64 else 4) * N * d * sum(m for _, m, _ in blocks)
    lpg = max(1, int((float(mem_gb) * 2 ** 30) // max(per_layer, 1))) if mode == "exact" else len(layers)
    groups = [layers[i:i + lpg] for i in range(0, len(layers), lpg)]
    acc64 = dev.type in ("cuda", "cpu")
    use_ltk = _accepts_kwarg(model32.forward, "logits_to_keep")
    K: Dict[Tuple[int, str], np.ndarray] = {}
    SQ: Dict[Tuple[int, str], np.ndarray] = {}
    KD: Dict[Tuple[int, str], np.ndarray] = {}
    SQD: Dict[Tuple[int, str], np.ndarray] = {}
    t0 = time.time()
    for gi, grp in enumerate(groups):
        bufs: Dict[Tuple[int, str], torch.Tensor] = {}
        if mode == "exact":
            for l in grp:
                for (b, m, _s) in blocks:
                    bufs[(l, b)] = torch.zeros((N, d * m), dtype=wdt, device=dev)
        u_last: Dict[Tuple[int, str], List[torch.Tensor]] = {(l, b): [] for l in grp for (b, _m, _s) in blocks}
        a_last: Dict[Tuple[int, str], List[torch.Tensor]] = {(l, b): [] for l in grp for (b, _m, _s) in blocks}
        for st in range(0, N, bs):
            sub = [list(s) for s in seqs[st:st + bs]]
            B = len(sub)
            # Right-pad (not left-pad) so every causal query row sees at least t=0 (avoids eager-attention
            # all-(-inf) softmax NaNs at left-padded queries) while matching unpadded position_ids 0..L_i-1.
            max_len = max(len(s) for s in sub)
            ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            last_idx = torch.tensor([len(s) - 1 for s in sub], dtype=torch.long, device=dev)
            for bi, s in enumerate(sub):
                ids[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, :len(s)] = 1
            b_ar = torch.arange(B, device=dev)
            capA: Dict[Tuple[int, str], torch.Tensor] = {}
            capO: Dict[Tuple[int, str], torch.Tensor] = {}
            handles = []
            for l in grp:
                layer = model32.model.layers[l]
                for (b, _m, start) in blocks:
                    lin = layer.self_attn.o_proj if b == "attn" else layer.mlp.down_proj

                    def _hook(_mod, inp, outp, key=(l, b), start=start):
                        capA[key] = inp[0][..., start:].detach()
                        capO[key] = outp
                    handles.append(lin.register_forward_hook(_hook))
            try:
                with torch.enable_grad():
                    emb = model32.model.embed_tokens(ids).detach().requires_grad_(True)
                    lg_all = model32(inputs_embeds=emb, attention_mask=am, use_cache=False).logits
                    lg = lg_all[b_ar, last_idx, :].to(wdt)
                    pD = donor_probs[st:st + B].to(device=dev, dtype=wdt)
                    loss = -(pD * F.log_softmax(lg, dim=-1)).sum()      # grad == grad of sum_i KL(p_D,i || p_i)
                    keys = sorted(capO)
                    grads = torch.autograd.grad(loss, [capO[k] for k in keys])
            finally:
                for h in handles:
                    h.remove()
            mask_b = am.bool().unsqueeze(-1)
            for k, g in zip(keys, grads):
                # Use torch.where (not `* mask`) so padded positions are exact 0.0.
                U = torch.where(mask_b, g.to(wdt), torch.zeros((), dtype=wdt, device=dev))
                A = torch.where(mask_b, capA[k].to(wdt), torch.zeros((), dtype=wdt, device=dev))
                if mode == "exact":
                    bufs[k][st:st + B] = torch.einsum("btd,btm->bdm", U, A).reshape(B, -1)
                u_last[k].append(U[b_ar, last_idx, :].double().cpu())
                a_last[k].append(A[b_ar, last_idx, :].double().cpu())
            del capA, capO, grads, lg_all, lg, emb, loss, pD
        for k in list(bufs):
            K[k], SQ[k] = _gram_cols(bufs.pop(k), n_cols, acc64)
        for k in u_last:
            U1, A1 = torch.cat(u_last[k]), torch.cat(a_last[k])
            KD[k] = ((U1 @ U1[:n_cols].T) * (A1 @ A1[:n_cols].T)).numpy()
            SQD[k] = ((U1 * U1).sum(1) * (A1 * A1).sum(1)).numpy()
        _free(dev)
        log(f"  [gram] group {gi + 1}/{len(groups)} layers {grp[0]}..{grp[-1]} done ({time.time() - t0:.0f}s)")
    if mode != "exact":
        K, SQ = dict(KD), dict(SQD)
    return {"K": K, "SQ": SQ, "KD": KD, "SQD": SQD, "blocks": [(b, m) for b, m, _s in blocks],
            "dims": {(l, b): d * m for l in layers for (b, m, _s) in blocks}, "layers": layers, "groups": groups,
            "mode": mode, "n_rows": N, "n_cols": n_cols, "sec": round(time.time() - t0, 1), "acc_dtype":
            "float64" if acc64 else "float32", "layers_per_group": lpg}


def block_weights(G: Dict[str, Any], keys: Sequence[Tuple[int, str]], n_cols: int, mode: str) -> Dict[Tuple[int, str], float]:
    """raw: plain gradient inner product; fisher: blockwise-constant inverse empirical-Fisher metric dim_b / mean ||g_b||^2."""
    w: Dict[Tuple[int, str], float] = {}
    for k in keys:
        if mode == "fisher":
            msq = float(np.mean(G["SQ"][k][:n_cols]))
            w[k] = float(G["dims"][k]) / msq if msq > 0 else 0.0
        else:
            w[k] = 1.0
    return w


def combine_blocks(Kd: Dict, SQd: Dict, keys: Sequence, w: Dict) -> Tuple[np.ndarray, np.ndarray]:
    keys = [k for k in keys if k in Kd]
    if not keys:
        raise ValueError("no Gram blocks to combine")
    K = sum(w.get(k, 1.0) * Kd[k] for k in keys)
    SQ = sum(w.get(k, 1.0) * SQd[k] for k in keys)
    return np.asarray(K, np.float64), np.asarray(SQ, np.float64)


def cosine_from_gram(K: np.ndarray, sq_rows: np.ndarray, sq_cols: np.ndarray) -> np.ndarray:
    nr = np.sqrt(np.maximum(sq_rows, 1e-300))
    nc = np.sqrt(np.maximum(sq_cols, 1e-300))
    return K / np.outer(nr, nc)


def centered_cosine(C: np.ndarray) -> np.ndarray:
    n = C.shape[0]
    Hm = np.eye(n) - np.full((n, n), 1.0 / n)
    Cc = Hm @ C @ Hm
    dg = np.sqrt(np.maximum(np.diag(Cc), 1e-300))
    return Cc / np.outer(dg, dg)


def spectrum_stats(C: np.ndarray, top: int = 16) -> Dict[str, Any]:
    S = 0.5 * (C + C.T)
    ev = np.clip(np.linalg.eigvalsh(S)[::-1], 0.0, None)
    tot = float(ev.sum())
    if tot <= 0:
        return {"n": int(C.shape[0]), "eff_rank": 0.0, "top_eigs": []}
    p = ev / tot
    nz = p[p > 0]
    return {"n": int(C.shape[0]), "eff_rank": float(np.exp(-(nz * np.log(nz)).sum())),
            "top_eigs": [float(x) for x in ev[:top]], "top1_frac": float(ev[0] / tot), "top5_frac": float(ev[:5].sum() / tot)}


def neighbor_cos(C: np.ndarray, topk: int) -> np.ndarray:
    n = C.shape[0]
    if n < 2:
        return np.zeros(n)
    k = max(1, min(int(topk), n - 1))
    M = np.array(C, dtype=np.float64, copy=True)
    np.fill_diagonal(M, -np.inf)
    return (-np.sort(-M, axis=1)[:, :k]).mean(1)


def coherent_clusters(C: np.ndarray, sources: Sequence[str], gaps: Sequence[float], n_clusters: int, n_windows: int,
                      topk: int = 8, min_neighbor_cos: float = 0.15, min_cluster_cos: float = 0.15,
                      min_cluster_sources: int = 8, min_cluster_size: int = 16, per_source_cap: int = 6,
                      method: str = "greedy", allow_fallback: bool = False) -> Dict[str, Any]:
    """Deterministic coherent-cluster extraction on the positive cosine graph max(C, 0).

    Windows whose mean top-k neighbour cosine < min_neighbor_cos are ISOLATED (never clustered; OUTLIER-GAP pool).
    Seeds: highest top-k positive-cosine density ("greedy") or leading eigenvector of max(C, 0) ("spectral"). Expansion:
    repeatedly add the unassigned eligible window with the highest MEAN cosine to the current members (average
    linkage) under a per-source cap, while that mean >= min_cluster_cos and size < n_windows. A cluster is kept only if
    it has >= min_cluster_size members from >= min_cluster_sources distinct sources; otherwise its seed is retired."""
    C = np.asarray(C, dtype=np.float64)
    n = C.shape[0]
    src = list(sources)
    ntk = neighbor_cos(C, topk)
    eligible = ntk >= min_neighbor_cos
    W = np.maximum(C, 0.0)
    np.fill_diagonal(W, 0.0)
    k = max(1, min(int(topk), max(n - 1, 1)))
    density = (-np.sort(-W, axis=1)[:, :k]).sum(1) if n > 1 else np.zeros(n)
    assigned = np.zeros(n, dtype=bool)
    tried: set = set()
    clusters: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    def _seed_order() -> List[int]:
        idx = [i for i in range(n) if eligible[i] and not assigned[i] and i not in tried]
        if method == "spectral" and len(idx) > 1:
            _w, V = np.linalg.eigh(W[np.ix_(idx, idx)])
            v = V[:, -1] if V[:, -1].sum() >= 0 else -V[:, -1]
            return [idx[j] for j in sorted(range(len(idx)), key=lambda j: (-v[j], idx[j]))]
        return sorted(idx, key=lambda i: (-density[i], i))

    while len(clusters) < n_clusters:
        order = _seed_order()
        if not order:
            break
        s = order[0]
        tried.add(s)
        mem = [s]
        in_mem = np.zeros(n, dtype=bool)
        in_mem[s] = True
        cnt = Counter([src[s]])
        csum = C[:, s].copy()
        while len(mem) < n_windows:
            cap_ok = np.array([cnt[src[i]] < per_source_cap for i in range(n)], dtype=bool)
            cand = np.flatnonzero(eligible & ~assigned & ~in_mem & cap_ok)
            if cand.size == 0:
                break
            mean = csum / len(mem)
            j = int(cand[int(np.argmax(mean[cand]))])
            if mean[j] < min_cluster_cos:
                break
            mem.append(j)
            in_mem[j] = True
            cnt[src[j]] += 1
            csum += C[:, j]
        n_src = len(set(src[i] for i in mem))
        if len(mem) >= min_cluster_size and n_src >= min_cluster_sources:
            clusters.append({"members": mem, "seed": s, "fallback": False, "n_sources": n_src})
            assigned[mem] = True
        else:
            rejected.append({"seed": s, "size": len(mem), "n_sources": n_src})
    if not clusters and allow_fallback and n >= 2:
        s = int(np.argmax(density)) if n > 1 else 0
        order = [int(i) for i in np.argsort(-C[s], kind="stable") if int(i) != s]
        mem = [s] + order[:max(1, min(n_windows, n - 1) - 1)]
        clusters.append({"members": mem, "seed": s, "fallback": True, "n_sources": len(set(src[i] for i in mem))})
        assigned[mem] = True
    for cl in clusters:
        m = np.asarray(cl["members"])
        sub = C[np.ix_(m, m)]
        cl["size"] = int(len(m))
        cl["mean_intra_cos"] = float((sub.sum() - np.trace(sub)) / max(len(m) * (len(m) - 1), 1))
        cl["mean_gap"] = float(np.mean([gaps[i] for i in cl["members"]]))
    return {"clusters": clusters, "rejected": rejected, "neighbor_cos": ntk, "eligible": eligible, "assigned": assigned,
            "isolated": [i for i in range(n) if not eligible[i]]}


def select_outlier_gap(res: Dict[str, Any], gaps: Sequence[float], n_needed: int,
                       exclude: Sequence[int] = ()) -> Tuple[List[int], int]:
    """Highest-gap ISOLATED windows; if too few, fill with the least coherent unassigned windows. Returns (idx, n_isolated)."""
    ex = set(int(i) for i in exclude)
    iso = [i for i in res["isolated"] if not res["assigned"][i] and i not in ex]
    iso.sort(key=lambda i: (-gaps[i], i))
    chosen = iso[:n_needed]
    n_iso = len(chosen)
    if len(chosen) < n_needed:
        taken = set(chosen)
        rest = [i for i in range(len(gaps)) if not res["assigned"][i] and i not in ex and i not in taken]
        rest.sort(key=lambda i: (res["neighbor_cos"][i], -gaps[i], i))
        chosen += rest[:n_needed - len(chosen)]
    return chosen, n_iso


def layer_profile(G: Dict[str, Any], w: Dict, members: Sequence[int], layers: Sequence[int],
                  blocks: Sequence[str]) -> List[Dict[str, Any]]:
    """Per-layer share of the cluster's off-diagonal (weighted) inner-product mass + layer-local mean pair cosine."""
    mem = np.asarray(members)
    rows: List[Dict[str, Any]] = []
    m = len(mem)
    for l in layers:
        mb: Dict[str, float] = {}
        Kl, SQl = None, None
        for b in blocks:
            k = (l, b)
            if k not in G["K"]:
                continue
            sub = G["K"][k][np.ix_(mem, mem)]
            mb[b] = float(w.get(k, 1.0) * (sub.sum() - np.trace(sub)))
            Kl = sub if Kl is None else Kl + sub
            sq = G["SQ"][k][mem]
            SQl = sq if SQl is None else SQl + sq
        if Kl is None:
            continue
        nr = np.sqrt(np.maximum(SQl, 1e-300))
        Cl = Kl / np.outer(nr, nr)
        rows.append({"layer": int(l), "mass": float(sum(mb.values())), "mass_by_block": mb,
                     "mean_pair_cos": float((Cl.sum() - np.trace(Cl)) / max(m * (m - 1), 1))})
    tot = sum(r["mass"] for r in rows)
    for r in rows:
        r["share"] = float(r["mass"] / tot) if abs(tot) > 1e-300 else 0.0
    return rows


def best_band(shares: Dict[int, float], width: int, allowed: Sequence[int]) -> Tuple[int, ...]:
    """Contiguous band of `width` layers (all in `allowed`) with the largest summed coherence share."""
    al = sorted(set(int(l) for l in allowed))
    if not al:
        raise ValueError("no layers to choose a band from")
    if width >= len(al):
        return tuple(al)
    best: Optional[Tuple[float, Tuple[int, ...]]] = None
    alset = set(al)
    for s in al:
        band = tuple(range(s, s + width))
        if not all(l in alset for l in band):
            continue
        v = float(sum(shares.get(l, 0.0) for l in band))
        if best is None or v > best[0] + 1e-15:
            best = (v, band)
    return best[1] if best is not None else tuple(al[:width])


def centroid_cosines(K: np.ndarray, SQ: np.ndarray, members: Sequence[int]) -> np.ndarray:
    """cos(g_r, c) for every row r, c = mean of the members' unit gradients (members index the first columns)."""
    nrm = np.sqrt(np.maximum(SQ, 1e-300))
    mem = np.asarray(members)
    ip = (K[:, mem] / nrm[mem][None, :]).mean(1)
    cc = float((K[np.ix_(mem, mem)] / np.outer(nrm[mem], nrm[mem])).mean())
    return ip / (nrm * math.sqrt(max(cc, 1e-300)))


def select_held_matched(cos: np.ndarray, thr: float, n_max: int, n_min: int) -> Tuple[List[int], bool]:
    order = [int(i) for i in np.argsort(-cos, kind="stable")]
    above = [i for i in order if cos[i] >= thr][:n_max]
    if len(above) >= n_min:
        return above, False
    return order[:min(n_min, len(order))], True


def _offdiag_corr(A: np.ndarray, B: np.ndarray) -> Optional[float]:
    n = A.shape[0]
    if n < 3:
        return None
    m = ~np.eye(n, dtype=bool)
    a, b = A[m], B[m]
    if a.std() < 1e-15 or b.std() < 1e-15:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def analyze_stage3(G: Dict[str, Any], pool: Sequence[Dict[str, Any]], held: Sequence[Dict[str, Any]], args,
                   fixed_band: Optional[Tuple[int, ...]], tok=None, chunks_mine=None,
                   log: Callable[[str], None] = print) -> Dict[str, Any]:
    n = len(pool)
    layers = list(G["layers"])
    blocks = [b for b, _m in G["blocks"]]
    keys_all = [(l, b) for l in layers for b in blocks]
    w = block_weights(G, keys_all, n, args.gram_weighting)
    K, SQ = combine_blocks(G["K"], G["SQ"], keys_all, w)
    C = cosine_from_gram(K[:n], SQ[:n], SQ[:n])
    if args.center_gram:
        C = centered_cosine(C)
    w1 = {k: 1.0 for k in keys_all}
    Kr, SQr = combine_blocks(G["K"], G["SQ"], keys_all, w1)
    Kd, SQd = combine_blocks(G["KD"], G["SQD"], keys_all, w1)
    Cr, Cd = cosine_from_gram(Kr[:n], SQr[:n], SQr[:n]), cosine_from_gram(Kd[:n], SQd[:n], SQd[:n])
    tot_exact = {l: float(sum(np.abs(G["K"][(l, b)][:n]).sum() for b in blocks)) for l in layers}
    tot_dir = {l: float(sum(np.abs(G["KD"][(l, b)][:n]).sum() for b in blocks)) for l in layers}
    res = coherent_clusters(C, [c["source"] for c in pool], [c["gap"] for c in pool], args.n_clusters, args.n_windows,
                            args.topk_neighbors, args.min_neighbor_cos, args.min_cluster_cos, args.min_cluster_sources,
                            args.min_cluster_size, args.cluster_per_source_cap, args.cluster_method,
                            args.allow_fallback_cluster)
    clusters: List[Dict[str, Any]] = []
    used: set = set()
    for ci, cl in enumerate(res["clusters"]):
        mem = [int(i) for i in cl["members"]]
        used |= set(mem)
        prof = layer_profile(G, w, mem, layers, blocks)
        band = fixed_band if fixed_band is not None else best_band({r["layer"]: r["share"] for r in prof},
                                                                    args.band_width, layers)
        band_keys = [(l, b) for l in band for b in blocks if (l, b) in G["K"]] or keys_all
        Kb, SQb = combine_blocks(G["K"], G["SQ"], band_keys, w)
        cos_rows = centroid_cosines(Kb, SQb, mem)
        held_cos = cos_rows[n:]
        matched, filled = select_held_matched(held_cos, args.held_match_cos, args.n_held_match, args.min_held_match)
        sub = C[np.ix_(mem, mem)]
        rec = {"id": ci, "tag": f"PE2-CLUSTER-{ci}", "members": mem, "uids": [pool[i]["uid"] for i in mem],
               "size": len(mem), "seed_index": int(cl["seed"]), "fallback": bool(cl["fallback"]),
               "n_sources": int(cl["n_sources"]), "sources": dict(Counter(pool[i]["source"] for i in mem).most_common()),
               "type_counts": {t: sum(1 for i in mem if pool[i]["type"] == t) for t in SOURCE_TYPES},
               "mean_intra_cos": float(cl["mean_intra_cos"]), "spectrum": spectrum_stats(sub),
               "mean_gap": float(np.mean([pool[i]["gap"] for i in mem])), "mean_pR": float(np.mean([pool[i]["pR"] for i in mem])),
               "mean_pD": float(np.mean([pool[i]["pD"] for i in mem])),
               "member_centroid_cos": {"min": float(cos_rows[mem].min()), "median": float(np.median(cos_rows[mem])),
                                       "max": float(cos_rows[mem].max())},
               "layer_profile": prof, "band": [int(band[0]), int(band[-1])], "band_layers": [int(l) for l in band],
               "band_share": float(sum(r["share"] for r in prof if r["layer"] in set(band))),
               "held_matched": {"idx": matched, "n": len(matched), "filled_below_threshold": bool(filled),
                                "threshold": args.held_match_cos,
                                "cos_min": float(held_cos[matched].min()) if matched else None,
                                "cos_median": float(np.median(held_cos[matched])) if matched else None,
                                "cos_max": float(held_cos[matched].max()) if matched else None,
                                "n_above_threshold": int((held_cos >= args.held_match_cos).sum()),
                                "type_counts": {t: sum(1 for i in matched if held[i]["type"] == t) for t in SOURCE_TYPES}}}
        if tok is not None and chunks_mine is not None:
            rec["examples"] = [_cand_row(pool[i], chunks_mine, tok) for i in mem[:8]]
        clusters.append(rec)
    ntk = res["neighbor_cos"]
    out = {
        "gram": {k: G[k] for k in ("mode", "n_rows", "n_cols", "sec", "acc_dtype", "layers_per_group")},
        "weighting": args.gram_weighting, "centered": bool(args.center_gram), "layers": layers, "blocks": blocks,
        "spectrum": spectrum_stats(C), "spectrum_centered": spectrum_stats(centered_cosine(C)) if n > 2 else None,
        "neighbor_cos_quantiles": {q: float(np.quantile(ntk, q / 100)) for q in (5, 25, 50, 75, 95)} if n else {},
        "n_isolated": int(len(res["isolated"])), "n_eligible": int(np.sum(res["eligible"])),
        "rejected_seeds": res["rejected"],
        "direct_vs_exact": {"offdiag_cos_corr": _offdiag_corr(Cr, Cd),
                            "mean_abs_cos_diff": float(np.abs(Cr - Cd).mean()) if n else None,
                            "direct_over_exact_abs_mass_by_layer": {int(l): (tot_dir[l] / tot_exact[l] if tot_exact[l] > 0 else None)
                                                                     for l in layers}},
        "clusters": clusters,
        "_res": res, "_C": C,
    }
    log(f"[stage3] eff_rank={out['spectrum']['eff_rank']:.1f} isolated={out['n_isolated']}/{n} clusters="
        f"{[(c['size'], c['n_sources'], c['band']) for c in clusters]} direct~exact corr={out['direct_vs_exact']['offdiag_cos_corr']}")
    return out


# ================================================================================================ Stage 4: compile / match / eval
@torch.no_grad()
def restrict_lane_to_band(m_prof, band: Sequence[int], cfg0):
    """Copy of the profile model whose appended READ rows are zeroed outside `band`: identical to
    QGN.build_quiet_lane_model_v2(..., active_layers=band) with the same masked states (the init is per layer)."""
    hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
    q0, k0, f0 = cfg0.num_attention_heads * hd, cfg0.num_key_value_heads * hd, cfg0.intermediate_size
    m = copy.deepcopy(m_prof)
    keep = set(int(l) for l in band)
    for l, layer in enumerate(m.model.layers):
        at, mlp = layer.self_attn, layer.mlp
        for wcols in (at.o_proj.weight[:, q0:], mlp.down_proj.weight[:, f0:]):
            if wcols.numel() and float(wcols.abs().max()) != 0.0:
                raise ValueError(f"layer {l}: appended write columns are not exactly zero")
        if l in keep:
            continue
        at.q_proj.weight[q0:].zero_()
        at.k_proj.weight[k0:].zero_()
        at.v_proj.weight[k0:].zero_()
        mlp.gate_proj.weight[f0:].zero_()
        mlp.up_proj.weight[f0:].zero_()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def kl_match_per_domain(measure: Callable[[float], Dict[str, float]], targets: Dict[str, float], tol: float = 0.10,
                        alpha0: float = 1.0, alpha_max: float = 16.0, iters: int = 14) -> Dict[str, Any]:
    """Scale alpha so that EVERY domain's match-KL is within `tol` (relative) of its target when possible.
    Bisects the root of the mean relative error (KL is increasing in alpha, KL(0) = 0), where the domain errors are
    balanced, and returns the evaluated alpha with the smallest max |relative error|."""
    doms = [d for d in sorted(targets) if targets[d] > 0]
    trace: List[Dict[str, Any]] = []
    best: List[Optional[Dict[str, Any]]] = [None]
    if not doms:
        return {"alpha": float(alpha0), "matched": False, "reason": "no_positive_target", "trace": trace}

    def ev(a: float) -> float:
        v = measure(float(a))
        rel = {d: (float(v[d]) - targets[d]) / targets[d] for d in doms}
        rec = {"alpha": float(a), "kl": {d: float(v[d]) for d in doms}, "rel_err": rel,
               "mean_rel": float(np.mean(list(rel.values()))), "max_abs_rel": float(max(abs(x) for x in rel.values()))}
        trace.append(rec)
        if best[0] is None or rec["max_abs_rel"] < best[0]["max_abs_rel"]:
            best[0] = rec
        return rec["mean_rel"]

    def _res(reachable: bool, reason: str) -> Dict[str, Any]:
        b = best[0]
        within = {d: bool(abs(b["rel_err"][d]) <= tol) for d in doms}
        return {"alpha": b["alpha"], "kl": b["kl"], "targets": {d: targets[d] for d in doms}, "rel_err": b["rel_err"],
                "within_tol": within, "all_within_tol": bool(all(within.values())), "max_abs_rel": b["max_abs_rel"],
                "matched": bool(all(within.values())), "reachable": reachable, "reason": reason, "tol": tol, "trace": trace}

    s = ev(alpha0)
    if s > 0:
        lo, hi = 0.0, float(alpha0)
    else:
        lo, hi = float(alpha0), float(alpha0)
        while s < 0 and hi < alpha_max:
            lo, hi = hi, min(hi * 2.0, alpha_max)
            s = ev(hi)
        if s < 0:
            return _res(False, "target unreachable inside [0, alpha_max]")
    for _ in range(iters):
        if abs(best[0]["mean_rel"]) <= 0.01 or (hi - lo) <= 1e-4:
            break
        mid = 0.5 * (lo + hi)
        if ev(mid) < 0:
            lo = mid
        else:
            hi = mid
    return _res(True, "bisect_mean_rel")


def pert_hard_metrics(rows: Sequence[Dict[str, Any]], nll_arm: np.ndarray, amax_arm: np.ndarray) -> Dict[str, Any]:
    def _m(idx: List[int]) -> Dict[str, Any]:
        if not idx:
            return {"n": 0}
        y = [int(rows[i]["pert"]["target"]) for i in idx]
        acc = [int(amax_arm[i]) == t for i, t in zip(idx, y)]
        na = np.array([nll_arm[i] for i in idx])
        nr = np.array([rows[i]["pert"]["nll_R"] for i in idx])
        nd = np.array([rows[i]["pert"]["nll_D"] for i in idx])
        gap = float(nr.mean() - nd.mean())
        return {"n": len(idx), "top1_acc": float(np.mean(acc)), "nll_arm": float(na.mean()), "nll_stock": float(nr.mean()),
                "nll_donor": float(nd.mean()), "nll_gap_closure": float((nr.mean() - na.mean()) / gap) if gap > 1e-9 else 0.0}
    out = {"all": _m(list(range(len(rows))))}
    for t in SOURCE_TYPES:
        out[t] = _m([i for i, c in enumerate(rows) if c["type"] == t])
    return out


def build_crosscheck_items(n_eval: int) -> Dict[str, Any]:
    """HOP2 discovery cross-check (Phase D/E eval seeds 84001..84003, never sealed) + Caesar +3 discovery items."""
    s10, s9, s1 = (check_seed(s, f"hop2_xcheck_{i}") for i, s in enumerate(HOP2_XCHECK_SEEDS))
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(n_eval, 10, 2, s10)
    p9, t9, v9, _, _ = H.make_hop2_sealed(n_eval, 9, 5, s9)
    p1, t1, v1, _, _ = H.make_hop2_sealed(n_eval, 10, 2, s1, one_hop=True)
    hop = {"HOP2_10KV_SEALED": H._hop_items("PE2-10", p10, t10, v10), "HOP2_EDGE_FLIP_SEALED": H._hop_items("PE2-F", fp10, ft10, v10),
           "HOP2_9KV_5s_SEALED": H._hop_items("PE2-9", p9, t9, v9), "HOP1_RETENTION_SEALED": H._hop_items("PE2-1", p1, t1, v1)}
    cp3, ct3 = H.make_caesar_discovery(3)
    caesar = [{"id": f"PE2-C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp3, ct3))]
    return {"hop": hop, "caesar": caesar, "seeds": {"10KV+Flip": s10, "9KV5s": s9, "1Hop": s1}}


def make_crosscheck(tok, n_eval: int) -> Callable[[Any], Dict[str, Any]]:
    items = build_crosscheck_items(n_eval)
    splits = ["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"]

    def _run(mod) -> Dict[str, Any]:
        P = H.evaluate_arm(mod, tok, items["hop"], ref_mod=None, bs=32, splits=splits)
        cae = PD.eval_caesar_detailed(mod, tok, items["caesar"], bs=24)
        return {"10KV": float(P["HOP2_10KV_SEALED"]["correct"].mean()), "Flip": float(P["HOP2_EDGE_FLIP_SEALED"]["correct"].mean()),
                "Both": float(P["HOP2_PAIRED_BOTH"]["correct"].mean()), "9KV5s": float(P["HOP2_9KV_5s_SEALED"]["correct"].mean()),
                "1Hop": float(P["HOP1_RETENTION_SEALED"]["correct"].mean()),
                "caesar3": {k: v for k, v in cae.items() if k != "hits"}, "xcheck_seeds": items["seeds"]}
    return _run


def build_corpus_e2(args, out_dir: str) -> Dict[str, Any]:
    """PE.build_corpus (same source-disjoint splits as v1) + the full stdlib text of every code doc for parsing."""
    import sysconfig
    corpus = PE.build_corpus(args, out_dir)
    stdlib_dir = sysconfig.get_paths()["stdlib"]
    for d in corpus["mine"] + corpus["held"]:
        if d["type"] == "code":
            try:
                with open(os.path.join(stdlib_dir, d["source"].split("/", 1)[1]), "r", encoding="utf-8", errors="ignore") as f:
                    d["full_text"] = f.read()
            except OSError:
                d["full_text"] = d["text"]
    return corpus


# ================================================================================================ pipeline
def run_pipeline(args, tok, mR, mD, corpus: Dict[str, Any], dev: torch.device, sdev: torch.device,
                 xcheck: Optional[Callable[[Any], Dict[str, Any]]] = None,
                 log: Callable[[str], None] = print) -> Dict[str, Any]:
    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "phaseE2_results.json")
    cl_path = os.path.join(args.out_dir, "phaseE2_clusters.json")
    delta_dir = os.path.join(args.out_dir, "deltas")
    os.makedirs(delta_dir, exist_ok=True)
    pad_id = int(tok.pad_token_id)
    out: Dict[str, Any] = {
        "version": E2_VERSION, "config": {k: v for k, v in vars(args).items()}, "dev": str(dev), "solver_dev": str(sdev),
        "seed_firewall": seed_firewall(args),
        "objective": {"task": "donor_logit_kl@gap_position", "retention": "forward_kl", "lam_ret": args.lam_ret,
                      "use_prefix_cache": True},
        "torch": {"version": torch.__version__}, "results": {}, "timing": {}}
    cdoc: Dict[str, Any] = {"version": E2_VERSION, "stage3": None, "controls": {}, "arms": {}}

    def _dump() -> None:
        out["timing"]["total_sec"] = round(time.time() - t_all, 1)
        if torch.cuda.is_available():
            out["timing"]["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        _write_json(res_path, out)
        _write_json(cl_path, cdoc)

    # ------------------------------------------------------------------ corpus + Stage 1
    t0 = time.time()
    splits = corpus["splits"]
    docs_by_id = {d["id"]: d for d in corpus["mine"] + corpus["held"]}
    mine_chunks = PE.chunk_docs(tok, corpus["mine"], args.ctx, args.max_tok_per_doc)
    held_chunks = PE.chunk_docs(tok, corpus["held"], args.ctx, args.max_tok_per_doc)

    def _tok_mix(chunks):
        return {t: int(sum(len(c["ids"]) - 1 - c["j_lo"] for c in chunks if c["type"] == t)) for t in SOURCE_TYPES}
    out["corpus"] = {"n_mine_docs": len(corpus["mine"]), "n_held_docs": len(corpus["held"]), "n_mine_chunks": len(mine_chunks),
                     "n_held_chunks": len(held_chunks), "mine_scored_tokens_by_type": _tok_mix(mine_chunks),
                     "held_scored_tokens_by_type": _tok_mix(held_chunks)}
    log(f"[corpus] {out['corpus']}")
    sR_m = PE.chunk_token_stats(mR, mine_chunks, pad_id, args.bs)
    sD_m = PE.chunk_token_stats(mD, mine_chunks, pad_id, args.bs)
    sR_h = PE.chunk_token_stats(mR, held_chunks, pad_id, args.bs)
    sD_h = PE.chunk_token_stats(mD, held_chunks, pad_id, args.bs)
    rule = BandRule(args.gap_min, args.gap_max, args.p_donor_min, args.p_recip_min, args.require_argmax)
    band_m = band_candidates(mine_chunks, sR_m, sD_m, rule)
    band_h = band_candidates(held_chunks, sR_h, sD_h, rule)
    cand_m = select_balanced(band_m, mine_chunks, args.n_candidates, args.per_source_cap, args.min_sep, args.dedupe_tail,
                             args.cand_order, E2_SEEDS["cand_order"])
    cand_h = select_balanced(band_h, held_chunks, args.n_held_candidates, args.per_source_cap, args.min_sep,
                             args.dedupe_tail, args.cand_order, E2_SEEDS["held_order"])
    out["stage1"] = {
        "rule": vars(rule), "scoring_sec": round(time.time() - t0, 1),
        "band_candidates_by_type_mine": {t: sum(1 for c in band_m if c["type"] == t) for t in SOURCE_TYPES},
        "band_candidates_by_type_held": {t: sum(1 for c in band_h if c["type"] == t) for t in SOURCE_TYPES},
        "selected_mix_mine": PE.type_mix(cand_m), "selected_mix_held": PE.type_mix(cand_h),
        "v1_rule_on_this_corpus": v1_rule_summary(mine_chunks, sR_m, sD_m),
    }
    log(f"[stage1] band mine={out['stage1']['band_candidates_by_type_mine']} selected={out['stage1']['selected_mix_mine']}")
    _dump()
    if len(cand_m) < 2:
        raise RuntimeError(f"only {len(cand_m)} moderate-band candidates; widen --gap-min/--gap-max or enlarge the corpus")

    # ------------------------------------------------------------------ Stage 2
    t0 = time.time()
    srule = SurvivalRule(args.p_donor_min_pert, args.gap_pert_min, args.require_argmax)
    info_m = stage2_align(tok, docs_by_id, mine_chunks, cand_m, args.ctx, E2_SEEDS["perturb"])
    info_h = stage2_align(tok, docs_by_id, held_chunks, cand_h, args.ctx, E2_SEEDS["perturb"])
    stage2_survival(mR, mD, cand_m, pad_id, args.bs, srule)
    stage2_survival(mR, mD, cand_h, pad_id, args.bs, srule)
    apply_keep_policy(cand_m, args.prose_policy, args.inapplicable_policy)
    apply_keep_policy(cand_h, args.prose_policy, args.inapplicable_policy)
    pool = balanced_subset([c for c in cand_m if c["keep"]], args.n_cluster_pool)
    held_eval = balanced_subset([c for c in cand_h if c["keep"]], args.n_eval_hard)
    st_m, st_h = survival_stats(cand_m, mine_chunks, tok), survival_stats(cand_h, held_chunks, tok)
    def _doc_reasons(info: Dict[str, Any]) -> Dict[str, int]:
        return {f"{a}:{b}": n for (a, b), n in Counter((v["type"], v["reason"]) for v in info.values()).most_common()}
    out["stage2"] = {"rule": vars(srule), "prose_policy": args.prose_policy, "inapplicable_policy": args.inapplicable_policy,
                     "mine": {k: v for k, v in st_m.items() if k != "examples"},
                     "held": {k: v for k, v in st_h.items() if k != "examples"},
                     "doc_perturbation_mine": _doc_reasons(info_m), "doc_perturbation_held": _doc_reasons(info_h),
                     "pool_mix": PE.type_mix(pool), "held_eval_mix": PE.type_mix(held_eval), "sec": round(time.time() - t0, 1)}
    for t in SOURCE_TYPES:
        b = st_m["by_domain"][t]
        log(f"[stage2] {t:5s} before={b['n_before']} applicable={b['n_applicable']} after={b['n_after']} "
            f"survival={b['survival_rate']} kills={b['kill_reasons']}")
    _write_json(os.path.join(args.out_dir, "phaseE2_windows.json"),
                {"survival_examples_mine": st_m["examples"], "survival_examples_held": st_h["examples"],
                 "pool": [_cand_row(c, mine_chunks, tok) for c in pool],
                 "held_eval": [_cand_row(c, held_chunks, tok) for c in held_eval]})
    _dump()
    if len(pool) < 2:
        raise RuntimeError(f"only {len(pool)} windows survived Stage 2; nothing to cluster")

    # ------------------------------------------------------------------ retention / match / kl-test sets, profile lane
    tok.padding_side = "right"

    def _enc(docs):
        return GN.make_batches(tok([x["text"] for x in docs], return_tensors="pt", padding=True, truncation=True,
                                   max_length=args.ctx), args.bs)
    code_fit_b = _enc(splits["code_fit"][:args.n_ret_code])
    prose_fit_b = _enc(splits["prose_fit"][:args.n_ret_prose])
    ret = RO.prepare_retention_group_batches(
        mR, code_fit_b + prose_fit_b, group_names=["code"] * len(code_fit_b) + ["prose"] * len(prose_fit_b))
    ref_match: Dict[str, List] = {}
    with torch.no_grad():
        for g, docs in (("code", splits["code_match"][:args.n_match]), ("prose", splits["prose_match"][:args.n_match])):
            ref_match[g] = []
            for ids, am in _enc(docs):
                lp = F.log_softmax(mR(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float(), -1).cpu()
                ref_match[g].append((ids, am, lp))
    code_kltest, prose_kltest = splits["code_test"][:args.n_kltest], splits["prose_test"][:args.n_kltest]
    out["eval_sets"] = {"code_kltest_n": len(code_kltest), "prose_kltest_n": len(prose_kltest),
                        "code_match_n": len(splits["code_match"][:args.n_match]),
                        "prose_match_n": len(splits["prose_match"][:args.n_match]),
                        "held_eval_n": len(held_eval), "held_band_all_n": len(band_h)}
    n_layers = len(mR.model.layers)
    prof_layers = parse_layers(args.profile_layers, n_layers)
    fixed_band = parse_band(args.band)
    if fixed_band is not None and (fixed_band[0] < 0 or fixed_band[-1] >= n_layers):
        raise ValueError(f"--band {args.band} outside 0..{n_layers - 1}")
    z_layers = sorted(set(prof_layers) | set(fixed_band or ()))
    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=z_layers,
                                               max_tokens_per_source=1024)
    m_prof = QGN.build_quiet_lane_model_v2(mR, add_kv=args.add_kv, add_mlp=args.add_mlp, z_attn_by_layer=z_a,
                                           z_mlp_by_layer=z_m, active_layers=z_layers, init_mode="masked_svd",
                                           split_gate_up_subspace=True)
    del z_a, z_m
    geo = lane_geometry(m_prof.config, mR.config)

    # ------------------------------------------------------------------ Stage 3
    t0 = time.time()
    rows = list(pool) + list(held_eval)
    row_chunks = [mine_chunks] * len(pool) + [held_chunks] * len(held_eval)
    seqs = [tuple(ch[c["ci"]]["ids"][:c["j"] + 1]) for c, ch in zip(rows, row_chunks)]
    donor_probs = donor_last_probs(mD, seqs, pad_id, args.bs)
    m32 = QGN._copy_model_to_fp32_eager(m_prof)
    prec = getattr(QGN, "cuda_fp32_precision", None)          # true-FP32 (no TF32) GEMMs for the exact Gram on CUDA
    with (prec("ieee", dev) if prec is not None else contextlib.nullcontext({"requested": "ieee", "applied": False,
                                                                             "note": "QGN.cuda_fp32_precision absent"})) as gp:
        G = lane_gradient_grams(m32, seqs, donor_probs, len(pool), prof_layers, geo, pad_id, args.gram_bs,
                                args.gram_mem_gb, args.gram_mode, log=log)
        gram_precision = dict(gp)
    del m32, donor_probs
    _free(dev)
    S3 = analyze_stage3(G, pool, held_eval, args, fixed_band, tok=tok, chunks_mine=mine_chunks, log=log)
    res3, C3 = S3.pop("_res"), S3.pop("_C")
    S3["sec"] = round(time.time() - t0, 1)
    S3["gram_precision"] = gram_precision
    if args.save_gram:
        arrs = {f"K_L{l}_{b}": G["K"][(l, b)].astype(np.float32) for (l, b) in G["K"]}
        arrs.update({f"SQ_L{l}_{b}": G["SQ"][(l, b)] for (l, b) in G["SQ"]})
        arrs.update({f"KD_L{l}_{b}": G["KD"][(l, b)].astype(np.float32) for (l, b) in G["KD"]})
        np.savez_compressed(os.path.join(args.out_dir, "phaseE2_gram.npz"), C=C3.astype(np.float32),
                            neighbor_cos=res3["neighbor_cos"], pool_uids=np.array([c["uid"] for c in pool]),
                            held_uids=np.array([c["uid"] for c in held_eval]), **arrs)
    out["stage3"] = {k: v for k, v in S3.items() if k != "clusters"}
    out["stage3"]["clusters"] = [{k: v for k, v in c.items() if k not in ("members", "uids", "examples", "layer_profile")}
                                 for c in S3["clusters"]]
    cdoc["stage3"] = S3
    del G
    _dump()
    clusters = S3["clusters"]
    if not clusters:
        log("[stage3] no coherent cluster passed the thresholds (see stage3.rejected_seeds); nothing compiled")
        _dump()
        return out

    # ------------------------------------------------------------------ eval harness
    if xcheck is None:
        xcheck = make_crosscheck(tok, args.n_eval)
    held_pert_rows = [c for c in held_eval if c.get("pert", {}).get("status") == "aligned"]

    def _eval_arm(tag: str, mod, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        te = time.time()
        sA = PE.chunk_token_stats(mod, held_chunks, pad_id, args.bs, ref=mR)
        met: Dict[str, Any] = {
            "hard_surv": PE.hard_token_metrics(sA, sR_h, sD_h, held_chunks, held_eval),
            "hard_band_all": PE.hard_token_metrics(sA, sR_h, sD_h, held_chunks, band_h),
            "hard_cluster_matched": {c["tag"]: PE.hard_token_metrics(sA, sR_h, sD_h, held_chunks,
                                                                     [held_eval[i] for i in c["held_matched"]["idx"]])
                                     for c in clusters},
            "heldout_by_type": PE.heldout_type_retention(sA, sR_h, held_chunks)}
        del sA
        if held_pert_rows:
            na, aa = last_token_stats(mod, [c["pert"]["window"] for c in held_pert_rows],
                                      [c["pert"]["target"] for c in held_pert_rows], pad_id, args.bs)
            met["hard_surv_pert"] = pert_hard_metrics(held_pert_rows, na, aa)
            for c in clusters:
                sub = [held_eval[i] for i in c["held_matched"]["idx"] if held_eval[i].get("pert", {}).get("status") == "aligned"]
                if sub:
                    na2, aa2 = last_token_stats(mod, [x["pert"]["window"] for x in sub], [x["pert"]["target"] for x in sub],
                                                pad_id, args.bs)
                    met.setdefault("hard_cluster_matched_pert", {})[c["tag"]] = pert_hard_metrics(sub, na2, aa2)
        met.update(xcheck(mod))
        rc = H.eval_retention_pair(mod, mR, tok, code_kltest, bs=8)
        rp = H.eval_retention_pair(mod, mR, tok, prose_kltest, bs=8) if prose_kltest else None
        met.update(code_kl=rc["kl_mean"], code_p99=rc["kl_p99"], code_ppl=rc["ppl_ratio"],
                   prose_kl=rp["kl_mean"] if rp else None, prose_p99=rp["kl_p99"] if rp else None,
                   prose_ppl=rp["ppl_ratio"] if rp else None)
        met["match_kl"] = PE.km_kl(mod, ref_match)
        pk = met["prose_kl"] if met["prose_kl"] is not None else 0.0
        met["retention_budget"] = {"budget": args.ret_budget, "code_ok": bool(met["code_kl"] <= args.ret_budget),
                                   "prose_ok": bool(pk <= args.ret_budget),
                                   "pass": bool(met["code_kl"] <= args.ret_budget and pk <= args.ret_budget)}
        met["eval_sec"] = round(time.time() - te, 1)
        if extra:
            met.update(extra)
        hs, hp = met["hard_surv"]["all"], met.get("hard_surv_pert", {}).get("all", {})
        hc, hpr = met["heldout_by_type"].get("code", {}), met["heldout_by_type"].get("prose", {})
        log(f"  [{tag:26s}] SURV={hs.get('top1_acc', 0):.3f} (clos={hs.get('nll_gap_closure', 0):+.3f}) "
            f"SURVpert={hp.get('top1_acc', 0):.3f} BAND={met['hard_band_all']['all'].get('top1_acc', 0):.3f} | "
            f"heldNLLx code={hc.get('nll_ratio', float('nan')):.4f} prose={hpr.get('nll_ratio', float('nan')):.4f} | "
            f"10KV={met.get('10KV', float('nan')):.3f} Both={met.get('Both', float('nan')):.3f} "
            f"Caes3={met.get('caesar3', {}).get('exact_acc', float('nan')):.3f} | CodeKL={met['code_kl']:.4f} "
            f"ProseKL={pk:.4f} budget={'PASS' if met['retention_budget']['pass'] else 'FAIL'}")
        out["results"][tag] = met
        cdoc["arms"][tag] = {"hard_surv": hs, "hard_surv_pert": hp,
                             "hard_cluster_matched": {k: v["all"] for k, v in met["hard_cluster_matched"].items()},
                             "code_kl": met["code_kl"], "prose_kl": met["prose_kl"],
                             "retention_budget": met["retention_budget"], **{k: met[k] for k in ("km", "band") if k in met}}
        _dump()
        return met

    _eval_arm("STOCK", mR)
    out["results"]["DONOR_hard_ref"] = {
        "hard_surv_donor_top1": float(np.mean([int(sD_h[c["ci"]]["argmax"][c["j"]]) == int(held_chunks[c["ci"]]["ids"][c["j"] + 1])
                                               for c in held_eval])) if held_eval else None,
        "hard_surv_pert_donor_top1": float(np.mean([int(c["pert"]["amax_D"]) == int(c["pert"]["target"])
                                                    for c in held_pert_rows])) if held_pert_rows else None}
    _dump()

    # ------------------------------------------------------------------ Stage 4
    deploy_dtype = next(m_prof.parameters()).dtype

    def _cfg(band: Sequence[int]) -> QGN.QuietLaneGNConfig:
        return QGN.QuietLaneGNConfig(
            active_layers=tuple(int(l) for l in band), edit_head_lane=True, edit_mlp_lane=True, objective="donor_logit_kl",
            retention_mode="forward_kl", schedule="alternating", gn_steps=args.gn_steps, max_cg_iters=args.cg_iters,
            gamma_ridge=0.05, tau_init=0.10, lam_ret=args.lam_ret, max_lm_trials=args.max_lm_trials,
            n_diag_probes=args.diag_probes, use_prefix_cache=True, bf16_dtype=deploy_dtype)

    def _seqs(sel: Sequence[Dict[str, Any]], chunks) -> List[Tuple[int, ...]]:
        s_orig = [tuple(chunks[c["ci"]]["ids"][:c["j"] + 1]) for c in sel]
        s_pert = [tuple(c["pert"]["window"]) for c in sel if c.get("pert", {}).get("status") == "aligned"]
        if args.compile_on == "pert" and s_pert:
            return s_pert
        if args.compile_on == "both":
            return list(dict.fromkeys(s_orig + s_pert))
        return s_orig

    def _batches(seqs_: Sequence[Tuple[int, ...]]):
        return [PE._pad_left(list(seqs_[st:st + args.bs]), pad_id) for st in range(0, len(seqs_), args.bs)]

    def _hist(res) -> Dict[str, Any]:
        return {"total_sec": res.total_sec, "total_matvecs": res.total_matvecs,
                "accepted_steps": sum(1 for h in res.history if h["accepted"]),
                "task_trace": [round(h["task0"], 5) for h in res.history], "ret_trace": [round(h["ret0"], 6) for h in res.history],
                "prefix_cache": res.config.get("prefix_cache"), "jvp_mode": res.config.get("jvp_mode")}

    def _save(tag: str, res, band, alpha: float, extra: Optional[Dict[str, Any]] = None) -> Optional[str]:
        if not args.save_deltas:
            return None
        p = os.path.join(delta_dir, f"{tag}.pt")
        torch.save({"tag": tag, "band": [int(l) for l in band], "alpha": float(alpha), "fp32_deltas": res.fp32_deltas,
                    "compile_config": res.config, **(extra or {})}, p)
        return p

    def _compile(m_init, band, seqs_, teacher_seed: Optional[int]):
        b = _batches(seqs_)
        teacher = (mD if (teacher_seed is None and sdev == dev)
                   else PE.TableLastTokenTeacher(mD, b, seqs_, seed=teacher_seed))
        res = QGN.compile_quiet_lane_gn_v2(m_init, mR, teacher, [], ret, BRIDGE7, _cfg(band), logit_batches=b, log=log)
        del teacher
        return res

    def _measure_fn(m_init, deltas):
        def _m(a: float) -> Dict[str, float]:
            m = QGN.fold_scaled_deltas(m_init, deltas, a).to(dev)
            v = PE.km_kl(m, ref_match)
            del m
            _free(dev)
            return v
        return _m

    ctrl_ids = {"first": [0], "all": list(range(len(clusters))), "none": []}[args.control_clusters]
    pool_gaps = [c["gap"] for c in pool]
    for k, cl in enumerate(clusters):
        band = tuple(cl["band_layers"])
        tag = cl["tag"]
        log(f"\n=== {tag}: {cl['size']} windows, {cl['n_sources']} sources, band {band_tag(band)} ===")
        m_init = restrict_lane_to_band(m_prof, band, mR.config)
        if sdev != dev:
            m_init = m_init.to(sdev)
        sel = [pool[i] for i in cl["members"]]
        seqs_k = _seqs(sel, mine_chunks)
        res = _compile(m_init, band, seqs_k, None)
        hist = _hist(res)
        model = res.model.to(dev)
        met = _eval_arm(tag, model, {"compile": hist, "band": [band[0], band[-1]], "n_compile_windows": len(seqs_k)})
        ck = os.path.join(args.out_dir, f"ckpt_{tag.lower()}")
        met["verify"] = PD.verify_quiet_lane_deployment(model, mR, tok, ck)
        log(f"  [verify] {met['verify']}")
        if not args.keep_ckpt and os.path.isdir(ck):
            shutil.rmtree(ck)
        met["history"] = res.history
        met["delta_path"] = _save(tag, res, band, 1.0)
        cdoc["arms"].setdefault(tag, {})["verify_all_pass"] = bool(met["verify"].get("all_pass"))
        _dump()
        target = {d: float(met["match_kl"][d]) for d in ("code", "prose") if d in met["match_kl"]}
        deltas = res.fp32_deltas
        del res, model
        _free(dev)

        if args.budget_arm and not met["retention_budget"]["pass"]:
            btag = f"{tag}-BUDGET"
            try:
                mf = _measure_fn(m_init, deltas)
                bt = 0.9 * args.ret_budget
                km = QGN.kl_match_alpha(lambda a: max(mf(a).get(d, 0.0) for d in ("code", "prose")), bt, tol=0.05,
                                        alpha_lo=0.0, alpha_hi=1.0, alpha0=1.0, max_iter=12)
                if km["alpha"] >= 1.0:
                    out["results"][btag] = {"skipped": "match-KL already <= 0.9 * budget at alpha = 1 (kltest KL still over)",
                                            "budget_km": km}
                elif km["matched"] or km["kl"] <= bt:
                    mb = QGN.fold_scaled_deltas(m_init, deltas, km["alpha"]).to(dev)
                    _eval_arm(btag, mb, {"budget_alpha": km["alpha"], "budget_match_kl_max": km["kl"],
                                         "budget_target": bt, "budget_km": km, "band": [band[0], band[-1]]})
                    del mb
                else:
                    out["results"][btag] = {"skipped": km["reason"], "budget_km": km}
            except Exception as e:  # pragma: no cover - an optional arm must not kill the run
                out["results"][btag] = {"error": repr(e), "traceback": traceback.format_exc()}
            _free(dev)
            _dump()

        if k in ctrl_ids:
            suffix = "" if k == 0 else f"-C{k}"
            n_need = len(sel)
            excl = [i for c2 in clusters for i in c2["members"]]
            o_idx, n_iso = select_outlier_gap(res3, pool_gaps, n_need, excl)
            outl = [pool[i] for i in o_idx]
            rnd = PE.select_random_windows(mine_chunks, sR_m, sD_m, n_need, seed=E2_SEEDS["rand_windows"] + k)
            cdoc["controls"][f"C{k}"] = {
                "outlier_gap": {"n": len(outl), "n_truly_isolated": n_iso, "uids": [c["uid"] for c in outl],
                                "mean_gap": float(np.mean([c["gap"] for c in outl])) if outl else None,
                                "neighbor_cos": [float(res3["neighbor_cos"][i]) for i in o_idx],
                                "type_counts": {t: sum(1 for c in outl if c["type"] == t) for t in SOURCE_TYPES}},
                "rand_windows": PE.type_mix(rnd)}
            for ctag, seqs_c, tseed in ((f"PE2-OUTLIER-GAP{suffix}", _seqs(outl, mine_chunks), None),
                                        (f"PE2-SHUF-TEACHER{suffix}", seqs_k, E2_SEEDS["shuf_teacher"] + k),
                                        (f"PE2-RAND-WINDOWS{suffix}", [tuple(mine_chunks[c["ci"]]["ids"][:c["j"] + 1]) for c in rnd],
                                         None)):
                log(f"\n--- {ctag} (n={len(seqs_c)}, KL-matched per domain to {tag} match_kl={target}) ---")
                try:
                    if len(seqs_c) < 2:
                        raise RuntimeError(f"only {len(seqs_c)} control windows")
                    r = _compile(m_init, band, seqs_c, tseed)
                    h2 = _hist(r)
                    unm = PE.km_kl(r.model.to(dev), ref_match)
                    km = kl_match_per_domain(_measure_fn(m_init, r.fp32_deltas), target, tol=args.km_tol)
                    log(f"  [km] alpha={km['alpha']:.4f} kl={km.get('kl')} rel={km.get('rel_err')} matched={km['matched']}")
                    mk = QGN.fold_scaled_deltas(m_init, r.fp32_deltas, km["alpha"]).to(dev)
                    path = _save(ctag, r, band, km["alpha"], {"km": km})
                    del r
                    _free(dev)
                    _eval_arm(ctag, mk, {"compile": h2, "km": km, "km_alpha": km["alpha"], "km_target": target,
                                         "unmatched_match_kl": unm, "band": [band[0], band[-1]], "n_compile_windows": len(seqs_c),
                                         "delta_path": path, "control_of": tag})
                    del mk
                except Exception as e:  # pragma: no cover - keep the remaining arms running
                    out["results"][ctag] = {"error": repr(e), "traceback": traceback.format_exc()}
                    log(f"  [error] {ctag}: {e!r}")
                _free(dev)
                _dump()
        del m_init, deltas
        _free(dev)
    _dump()
    log(f"\nPHASE E2 DONE in {time.time() - t_all:.0f}s -> {res_path}")
    return out


# ================================================================================================ CLI
def apply_smoke(args) -> None:
    args.n_candidates = min(args.n_candidates, 32)
    args.n_held_candidates = min(args.n_held_candidates, 32)
    args.n_cluster_pool = min(args.n_cluster_pool, 24)
    args.n_eval_hard = min(args.n_eval_hard, 16)
    args.n_clusters = min(args.n_clusters, 1)
    args.n_windows = min(args.n_windows, 8)
    args.gn_steps = min(args.gn_steps, 2)
    args.cg_iters = min(args.cg_iters, 3)
    args.band_width = min(args.band_width, 6)
    args.n_eval = min(args.n_eval, 8)
    args.max_tok_per_doc = min(args.max_tok_per_doc, 400)
    args.max_tok_per_prose_doc = min(args.max_tok_per_prose_doc, 400)
    args.n_gen_seeds, args.n_gen_seeds_held = 3, 2
    args.n_mine_code_files = args.n_mine_code_files or 5
    args.n_held_code_files = args.n_held_code_files or 3
    args.n_prose_topics = args.n_prose_topics or 2
    args.n_ret_code, args.n_ret_prose, args.n_match, args.n_kltest = 4, 4, 4, 8
    args.max_lm_trials = min(args.max_lm_trials, 2)
    args.diag_probes = min(args.diag_probes, 1)
    args.bs = min(args.bs, 4)
    args.gram_bs = min(args.gram_bs, 4)
    args.gram_mem_gb = min(args.gram_mem_gb, 2.0)
    args.topk_neighbors = min(args.topk_neighbors, 3)
    args.min_cluster_sources = min(args.min_cluster_sources, 2)
    args.min_cluster_size = min(args.min_cluster_size, 3)
    args.cluster_per_source_cap = max(args.cluster_per_source_cap, 4)
    args.n_held_match = min(args.n_held_match, 8)
    args.min_held_match = min(args.min_held_match, 4)
    args.allow_fallback_cluster = True


def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out-dir", default="phaseE2_out")
    ap.add_argument("--extra-prose-jsonl", default="")
    ap.add_argument("--n-windows", type=int, default=64, help="max windows per coherent cluster (= compile set size)")
    ap.add_argument("--n-clusters", type=int, default=2)
    ap.add_argument("--gap-min", type=float, default=1.0)
    ap.add_argument("--gap-max", type=float, default=5.0)
    ap.add_argument("--gn-steps", type=int, default=6)
    ap.add_argument("--cg-iters", type=int, default=16)
    ap.add_argument("--band", default="auto", help="'auto' = each cluster's most coherent contiguous --band-width layers, or e.g. 8-19")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    # Stage 1
    ap.add_argument("--p-donor-min", type=float, default=0.5)
    ap.add_argument("--p-recip-min", type=float, default=0.01)
    ap.add_argument("--n-candidates", type=int, default=1000)
    ap.add_argument("--n-held-candidates", type=int, default=768)
    ap.add_argument("--cand-order", default="random", choices=["random", "gap"])
    ap.add_argument("--per-source-cap", type=int, default=8)
    ap.add_argument("--min-sep", type=int, default=24)
    ap.add_argument("--dedupe-tail", type=int, default=48)
    ap.add_argument("--no-require-argmax", dest="require_argmax", action="store_false",
                    help="DEBUG / unit tests only: drop the argmax_D == y and argmax_R != y conditions")
    # Stage 2
    ap.add_argument("--p-donor-min-pert", type=float, default=0.5)
    ap.add_argument("--gap-pert-min", type=float, default=0.75)
    ap.add_argument("--prose-policy", default="keep", choices=["keep", "drop"])
    ap.add_argument("--inapplicable-policy", default="drop", choices=["drop", "keep"])
    # Stage 3
    ap.add_argument("--n-cluster-pool", type=int, default=512)
    ap.add_argument("--n-eval-hard", type=int, default=384)
    ap.add_argument("--profile-layers", default="all")
    ap.add_argument("--gram-mode", default="exact", choices=["exact", "direct"])
    ap.add_argument("--gram-weighting", default="raw", choices=["raw", "fisher"])
    ap.add_argument("--center-gram", action="store_true")
    ap.add_argument("--gram-mem-gb", type=float, default=12.0)
    ap.add_argument("--gram-bs", type=int, default=8)
    ap.add_argument("--save-gram", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--topk-neighbors", type=int, default=8)
    ap.add_argument("--min-neighbor-cos", type=float, default=0.15)
    ap.add_argument("--min-cluster-cos", type=float, default=0.15)
    ap.add_argument("--min-cluster-sources", type=int, default=8)
    ap.add_argument("--min-cluster-size", type=int, default=16)
    ap.add_argument("--cluster-per-source-cap", type=int, default=6)
    ap.add_argument("--cluster-method", default="greedy", choices=["greedy", "spectral"])
    ap.add_argument("--allow-fallback-cluster", action="store_true")
    ap.add_argument("--band-width", type=int, default=12)
    ap.add_argument("--held-match-cos", type=float, default=0.15)
    ap.add_argument("--n-held-match", type=int, default=96)
    ap.add_argument("--min-held-match", type=int, default=24)
    # Stage 4
    ap.add_argument("--control-clusters", default="first", choices=["first", "all", "none"])
    ap.add_argument("--compile-on", default="orig", choices=["orig", "pert", "both"])
    ap.add_argument("--km-tol", type=float, default=0.10)
    ap.add_argument("--ret-budget", type=float, default=0.02)
    ap.add_argument("--budget-arm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save-deltas", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--solver-device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--lam-ret", type=float, default=2.0)
    ap.add_argument("--max-lm-trials", type=int, default=5)
    ap.add_argument("--diag-probes", type=int, default=4)
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--n-eval", type=int, default=128, help="HOP2 discovery items per split")
    # corpus (same names / meaning as phaseE_outcome_gap.py)
    ap.add_argument("--ctx", type=int, default=160)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-doc-chars", type=int, default=12000)
    ap.add_argument("--max-tok-per-doc", type=int, default=2400)
    ap.add_argument("--max-prose-chars", type=int, default=40000)
    ap.add_argument("--max-tok-per-prose-doc", type=int, default=6000)
    ap.add_argument("--n-gen-seeds", type=int, default=48)
    ap.add_argument("--n-gen-seeds-held", type=int, default=24)
    ap.add_argument("--n-mine-code-files", type=int, default=0)
    ap.add_argument("--n-held-code-files", type=int, default=0)
    ap.add_argument("--n-prose-topics", type=int, default=0)
    ap.add_argument("--prose-ret-frac", type=float, default=0.4)
    ap.add_argument("--n-ret-code", type=int, default=16)
    ap.add_argument("--n-ret-prose", type=int, default=16)
    ap.add_argument("--n-match", type=int, default=8)
    ap.add_argument("--n-kltest", type=int, default=32)
    args = ap.parse_args(argv)
    if args.smoke:
        apply_smoke(args)
    return args


def resolve_devices(args) -> Tuple[torch.device, torch.device]:
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)
    if args.solver_device == "auto":
        sdev = torch.device("cpu") if dev.type == "mps" else dev
    else:
        sdev = torch.device(args.solver_device)
    return dev, sdev


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    fw = seed_firewall(args)
    dev, sdev = resolve_devices(args)
    print(f"=== PHASE E2 COHERENT-CLUSTER MINER (dev={dev}, solver_dev={sdev}, smoke={args.smoke}, "
          f"sealed_suite_v1={fw['sealed_suite_v1']}) ===", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)
    os.makedirs(args.out_dir, exist_ok=True)
    corpus = build_corpus_e2(args, args.out_dir)
    _write_json(os.path.join(args.out_dir, "phaseE2_corpus_manifest.json"), corpus["manifest"])
    run_pipeline(args, tok, mR, mD, corpus, dev, sdev, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
