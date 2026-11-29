#!/usr/bin/env python3
"""phaseE_outcome_gap.py — Phase E / Path 2: real-data OUTCOME-GAP mining -> frozen-base quiet-lane organ (GN v2).

STRICTLY DISCOVERY-ONLY. Never touches `sealed_suite_v1` (seeds 90001..90006) or its handwritten
PROSE_SEALED texts, never modifies any locked v1.0 artifact, and never edits the shared solver modules.

Pipeline
--------
1. Corpus (real, local, file-clustered, no network): four source types, each split by SOURCE ID into
   disjoint retention / match / mine / heldout partitions.
     code  : CPython stdlib `*.py` files (sysconfig stdlib dir). The retention-fit / KL-match / KL-test
             code splits come from `phaseD_solver_discovery.load_source_tracked_qt0_splits` (same files
             as the Phase D rows); MINE = the remaining `code_fit` files, HELDOUT = the `code_test` files.
     prose : CPython `pydoc_data.topics` (the Python reference-manual topic texts shipped with every
             CPython). One topic = one source. A disjoint topic pool feeds retention prose (written to a
             JSONL and passed to `load_source_tracked_qt0_splits`, so the sealed handwritten prose fallback
             is NEVER used); the rest is split mine / heldout. `--extra-prose-jsonl` replaces the retention
             prose pool (e.g. WikiText) and frees all topics for mine / heldout.
     trace : deterministic doctest-style execution traces. Small Python snippets (ints, strings, lists,
             single-level dicts, loops, conversions) are EXECUTED and the reprs recorded (`>>> expr` / value).
             One generator seed = one source. No `->` arrows and no chained lookups (keeps HOP2 / Caesar
             surface formats out of the training text so those stay clean cross-checks).
     math  : deterministic arithmetic word problems with worked derivations (one generator seed = one source).
2. Outcome-gap score: every doc is cut into <=`ctx`-token chunks (stride ctx/2; each doc token is scored
   exactly once with >= ctx/2-1 tokens of left context). gap = NLL_0.6B(y) - NLL_1.7B(y), kept only where
   p_1.7B(y) >= 0.5 (donor confidently right) AND argmax_0.6B != y. The top-K gap tokens are taken greedily
   under a per-source cap, a per-doc minimum separation and near-duplicate suppression. Each selected token
   defines a window = the chunk prefix ending at the token's context position (<= ctx tokens). Because the
   model is causal, the right context of a "centred" window cannot affect the supervised prediction, so the
   window is the exact prefix that was scored at mining time.
3. Objective (choice + justification): DONOR LOGIT KL at the outcome-gap position, KL(p_1.7B || p_theta) on
   the window's last position (`objective="donor_logit_kl"`, the GN v2 objective that passed Phase D Stage 1
   on Caesar). Chosen over teacher-forced true-token NLL because (i) the selection rule guarantees the donor
   argmax IS y_true with p >= 0.5, so the KL target is dominated by the correct token anyway; (ii) the soft
   donor target is a bounded, well-posed target whose curvature is the exact PSD softmax Fisher already used
   by the solver, whereas one-hot NLL on 64 positions has no finite optimum (it pushes margins to infinity
   and spends the retention budget on over-confidence); (iii) it makes SHUF-TEACHER exactly defined
   (permute donor distributions across positions, keep inputs fixed). Retention: forward KL to stock on
   fit-disjoint generic code + prose (`retention_mode="forward_kl"`, lam=2). Solver: GN v2 on the
   head+MLP quiet lane (+2KV / +256 SwiGLU, 100 % frozen base), per layer band.
4. Controls (per control band), each KL-matched to its band's main arm on a fit-disjoint MATCH split by
   scaling the appended-slice delta by alpha and bisecting until mean(CodeKL, ProseKL) is within 5 %:
     SHUF-TEACHER : same windows, donor distributions permuted across positions (derangement).
     GENERIC-KD   : random NON-gap positions from the SAME source files (same per-file counts), same objective.
     RAND-WINDOWS : random positions from the whole mine pool (no gap filter), same objective.
5. Eval per arm: held-out hard-token top-1 accuracy (same rule, held-out sources; stock = 0 and donor = 1 by
   construction) + NLL gap closure, easy-token retention, per-type file-clustered NLL ratio / KL vs stock
   (cluster bootstrap), Phase-D-comparable CodeKL/ProseKL, HOP2 discovery (seeds 84001..84003) and Caesar +3.
   `verify_quiet_lane_deployment` runs on every main arm. Results JSON is rewritten after every arm.

Usage
-----
  python experiments/phaseE_outcome_gap.py --out-dir phaseE_out --local-only            # full run
  python experiments/phaseE_outcome_gap.py --out-dir phaseE_smoke --local-only --smoke  # tiny smoke
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import random
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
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

BRIDGE7 = PD.BRIDGE7
SOURCE_TYPES = ("code", "prose", "trace", "math")
SPLIT_SEED = 20261129


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _free(dev: torch.device) -> None:
    gc.collect()
    GN.free_cache(dev)


# ================================================================================================ corpus generators
_WORDS = [
    "lantern", "harbor", "pencil", "orchard", "copper", "meadow", "violet", "summit", "button", "candle",
    "garden", "marble", "rocket", "silver", "tunnel", "window", "basket", "castle", "dragon", "falcon",
    "ginger", "hammer", "island", "jacket", "kettle", "ladder", "magnet", "needle", "oyster", "pepper",
    "quartz", "ribbon", "saddle", "timber", "velvet", "walnut", "yellow", "zipper", "anchor", "bridge",
]
_NAMES = ["Ava", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hugo", "Iris", "Jonas", "Keiko", "Liam",
          "Maya", "Noah", "Olga", "Priya", "Quinn", "Rosa", "Sami", "Tara"]
_ITEMS = [("crate", "bottles"), ("box", "pencils"), ("bag", "apples"), ("tray", "eggs"), ("shelf", "books"),
          ("carton", "cups"), ("pack", "cards"), ("bin", "bolts"), ("roll", "stickers"), ("jar", "marbles")]


def _trace_block(rng: random.Random) -> List[str]:
    """One snippet as a list of statements; compound statements use embedded newlines."""
    kind = rng.randrange(10)
    a, b = rng.randint(12, 999), rng.randint(3, 97)
    w = rng.choice(_WORDS)
    xs = rng.sample(range(2, 100), 6)
    if kind == 0:
        c = rng.randint(2, 30)
        return [f"a = {a}", f"b = {b}", f"a * b + {c}", "a // b", "a % b", "divmod(a, b)"]
    if kind == 1:
        return [f"s = {w!r}", "s.upper()", "s[::-1]", f"s[{rng.randint(0, 2)}:{rng.randint(3, 6)}]",
                f"s.count({rng.choice(w)!r})", "'-'.join(s)", "len(s * 3)"]
    if kind == 2:
        k = rng.randint(2, 9)
        return [f"xs = {xs}", "sorted(xs)", "sum(xs)", "max(xs) - min(xs)", "xs[1::2]", f"[x % {k} for x in xs]"]
    if kind == 3:
        n = rng.randint(20, 4000)
        return [f"n = {n}", "hex(n)", "bin(n)", "n.bit_length()", f"pow(n, {rng.randint(2, 5)}, {rng.choice([7, 11, 13, 97, 101])})"]
    if kind == 4:
        keys = rng.sample(_WORDS, 4)
        d = {k: rng.randint(1, 60) for k in keys}
        q = rng.choice(keys)
        return [f"d = {d!r}", f"d[{q!r}] * {rng.randint(2, 9)}", "sorted(d)", "sum(d.values())", "max(d, key=d.get)"]
    if kind == 5:
        k = rng.randint(4, 12)
        op = rng.choice(["i * i", "2 * i + 1", "i * (i + 1)", "i ** 3"])
        return [f"total = 0\nfor i in range(1, {k}):\n    total += {op}", "total"]
    if kind == 6:
        return [f"a = {a}", f"b = {b}", "f'{a:06d}'", "round(a / b, 3)", "str(a * b)[::-1]"]
    if kind == 7:
        t = rng.randint(10, 80)
        return [f"xs = {xs}", f"[x for x in xs if x > {t}]", f"any(x > {t} for x in xs)", "list(enumerate(xs[:3]))",
                "sorted(xs, reverse=True)[:3]"]
    if kind == 8:
        w2 = rng.choice(_WORDS)
        return [f"u = {w!r}", f"v = {w2!r}", "u + v", "list(zip(u[:3], v[:3]))", "u.replace(u[0], v[0])", "len(set(u + v))"]
    m = rng.randint(3, 9)
    return [f"xs = {xs}", f"ys = [x * {m} for x in xs]", "ys", "sum(ys) - sum(xs)", "ys.index(max(ys))"]


def make_trace_doc(seed: int, n_blocks: int = 14) -> str:
    """Deterministic doctest-style execution trace; every printed value comes from actually executing the code."""
    rng = random.Random(seed)
    out: List[str] = []
    for _ in range(n_blocks):
        ns: Dict[str, Any] = {}
        for stmt in _trace_block(rng):
            try:
                code = compile(stmt, "<trace>", "eval")
                val = eval(code, {"__builtins__": __builtins__}, ns)  # noqa: S307 (deterministic generator)
                out.append(f">>> {stmt}")
                if val is not None:
                    out.append(repr(val))
            except SyntaxError:
                exec(compile(stmt, "<trace>", "exec"), {"__builtins__": __builtins__}, ns)  # noqa: S102
                lines = stmt.split("\n")
                out.append(f">>> {lines[0]}")
                out.extend(f"... {ln}" for ln in lines[1:])
                if len(lines) > 1:
                    out.append("...")
        out.append("")
    return "\n".join(out)


def _math_problem(rng: random.Random, idx: int) -> str:
    kind = rng.randrange(7)
    nm = rng.choice(_NAMES)
    if kind == 0:
        a, b = rng.randint(13, 99), rng.randint(13, 99)
        bt, bo = (b // 10) * 10, b % 10
        return (f"Problem {idx}. Compute {a} × {b}.\nSolution. {a} × {b} = {a} × {bt} + {a} × {bo} = "
                f"{a * bt} + {a * bo} = {a * b}.\nAnswer: {a * b}")
    if kind == 1:
        cont, thing = rng.choice(_ITEMS)
        per, n, extra = rng.randint(6, 48), rng.randint(3, 25), rng.randint(1, 40)
        return (f"Problem {idx}. Each {cont} holds {per} {thing}. {nm} buys {n} {cont}s and already has {extra} {thing}. "
                f"How many {thing} does {nm} have now?\nSolution. {n} × {per} = {n * per}. {n * per} + {extra} = "
                f"{n * per + extra}.\nAnswer: {n * per + extra}")
    if kind == 2:
        xs = [rng.randint(100, 2999) for _ in range(3)]
        s1 = xs[0] + xs[1]
        return (f"Problem {idx}. Add {xs[0]}, {xs[1]} and {xs[2]}.\nSolution. {xs[0]} + {xs[1]} = {s1}. "
                f"{s1} + {xs[2]} = {s1 + xs[2]}.\nAnswer: {s1 + xs[2]}")
    if kind == 3:
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 75])
        base = rng.randint(2, 60) * 20
        return (f"Problem {idx}. What is {p}% of {base}?\nSolution. {base} × {p} = {base * p}. "
                f"{base * p} / 100 = {base * p // 100}.\nAnswer: {base * p // 100}")
    if kind == 4:
        d = rng.randint(3, 19)
        n = rng.randint(100, 2000)
        q, r = divmod(n, d)
        return (f"Problem {idx}. {nm} shares {n} stickers equally among {d} friends. How many does each friend get, "
                f"and how many are left over?\nSolution. {d} × {q} = {d * q}. {n} - {d * q} = {r}.\n"
                f"Answer: {q} each, {r} left over")
    if kind == 5:
        k, x, c = rng.randint(2, 12), rng.randint(2, 30), rng.randint(1, 99)
        return (f"Problem {idx}. Solve {k}x + {c} = {k * x + c}.\nSolution. {k}x = {k * x + c} - {c} = {k * x}. "
                f"x = {k * x} / {k} = {x}.\nAnswer: x = {x}")
    sp, hrs, mins = rng.randint(30, 95), rng.randint(1, 6), rng.choice([0, 15, 30, 45])
    dist = sp * hrs + sp * mins // 60
    return (f"Problem {idx}. A train travels at {sp} km per hour for {hrs} hours and {mins} minutes. How far does it go?\n"
            f"Solution. {sp} × {hrs} = {sp * hrs}. {mins} minutes is {mins}/60 of an hour, so {sp} × {mins} / 60 = "
            f"{sp * mins // 60}. {sp * hrs} + {sp * mins // 60} = {dist}.\nAnswer: {dist} km")


def make_math_doc(seed: int, n_problems: int = 12) -> str:
    rng = random.Random(seed)
    return "\n\n".join(_math_problem(rng, i + 1) for i in range(n_problems)) + "\n"


def load_pydoc_topics() -> List[Tuple[str, str]]:
    try:
        import pydoc_data.topics as T
    except Exception:  # pragma: no cover - CPython always ships it
        return []
    return [(k, T.topics[k]) for k in sorted(T.topics) if len(T.topics[k].strip()) >= 400]


# ================================================================================================ corpus assembly
def build_corpus(args, out_dir: str) -> Dict[str, Any]:
    """Return retention/match/test splits (Phase D loader) + mine/heldout docs, all split by source ID."""
    rng = random.Random(SPLIT_SEED + 7)
    topics = load_pydoc_topics()
    rng.shuffle(topics)
    ext = args.extra_prose_jsonl if (args.extra_prose_jsonl and os.path.isfile(args.extra_prose_jsonl)) else ""
    if ext:
        ret_topics, rest = [], topics
    else:
        n_ret = max(24, int(round(args.prose_ret_frac * len(topics))))
        ret_topics, rest = topics[:n_ret], topics[n_ret:]
        ext = os.path.join(out_dir, "_pydoc_retention_prose.jsonl")
        with open(ext, "w", encoding="utf-8") as f:
            for k, txt in ret_topics:
                f.write(json.dumps({"text": txt, "source": f"pydoc/{k}"}) + "\n")
    half = len(rest) // 2
    prose_mine, prose_held = rest[:half], rest[half:]

    splits = PD.load_source_tracked_qt0_splits(ext, seed=SPLIT_SEED)
    for k in ("prose_fit", "prose_match", "prose_test"):
        assert not any(d["source"].startswith("fallback_prose") for d in splits[k]), "sealed prose fallback used"

    def _uniq(seq):
        seen, out = set(), []
        for s in seq:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    ret_code_docs = splits["code_fit"][:args.n_ret_code]
    ret_files = set(d["source"] for d in ret_code_docs)
    mine_files = [s for s in _uniq(d["source"] for d in splits["code_fit"]) if s not in ret_files]
    held_files = _uniq(d["source"] for d in splits["code_test"])
    if args.n_mine_code_files > 0:
        mine_files = mine_files[:args.n_mine_code_files]
    if args.n_held_code_files > 0:
        held_files = held_files[:args.n_held_code_files]
    if args.n_prose_topics > 0:
        prose_mine, prose_held = prose_mine[:args.n_prose_topics], prose_held[:args.n_prose_topics]

    import sysconfig
    stdlib_dir = sysconfig.get_paths()["stdlib"]

    def _code_doc(src: str) -> Dict[str, str]:
        fn = src.split("/", 1)[1]
        txt = open(os.path.join(stdlib_dir, fn), "r", encoding="utf-8", errors="ignore").read()
        return {"id": src, "source": src, "type": "code", "text": txt[:args.max_doc_chars]}

    mine: List[Dict[str, str]] = [_code_doc(s) for s in mine_files]
    held: List[Dict[str, str]] = [_code_doc(s) for s in held_files]
    # pydoc topics are heavy-tailed (0.2k..65k chars): give prose docs a larger cap so prose is not under-represented
    mine += [{"id": f"pydoc/{k}", "source": f"pydoc/{k}", "type": "prose", "text": t[:args.max_prose_chars],
              "max_tok": args.max_tok_per_prose_doc} for k, t in prose_mine]
    held += [{"id": f"pydoc/{k}", "source": f"pydoc/{k}", "type": "prose", "text": t[:args.max_prose_chars],
              "max_tok": args.max_tok_per_prose_doc} for k, t in prose_held]
    # Generator seeds: disjoint ranges for mine vs heldout
    for i in range(args.n_gen_seeds):
        mine.append({"id": f"trace/s{510000 + i}", "source": f"trace/s{510000 + i}", "type": "trace", "text": make_trace_doc(510000 + i)})
        mine.append({"id": f"math/s{610000 + i}", "source": f"math/s{610000 + i}", "type": "math", "text": make_math_doc(610000 + i)})
    for i in range(args.n_gen_seeds_held):
        held.append({"id": f"trace/s{520000 + i}", "source": f"trace/s{520000 + i}", "type": "trace", "text": make_trace_doc(520000 + i)})
        held.append({"id": f"math/s{620000 + i}", "source": f"math/s{620000 + i}", "type": "math", "text": make_math_doc(620000 + i)})

    # ---------------- disjointness checks (source level)
    ret_sources = set(d["source"] for k in ("code_fit", "prose_fit") for d in splits[k])
    match_sources = set(d["source"] for k in ("code_match", "prose_match") for d in splits[k])
    test_sources = set(d["source"] for k in ("code_test", "prose_test") for d in splits[k])
    ms, hs = set(d["source"] for d in mine), set(d["source"] for d in held)
    assert not (ms & hs), "mine/heldout overlap"
    assert not (ms & (ret_files | match_sources | test_sources)), "mine overlaps retention/match/test"
    assert not (hs & (ret_sources | match_sources)), "heldout overlaps retention/match"

    manifest = {
        "python": sys.version.split()[0], "stdlib_dir": stdlib_dir,
        "retention_prose_source": "extra_prose_jsonl" if args.extra_prose_jsonl and os.path.isfile(args.extra_prose_jsonl) else "pydoc_topics",
        "retention_code_sources": sorted(ret_files),
        "retention_prose_sources": sorted(set(d["source"] for d in splits["prose_fit"][:args.n_ret_prose])),
        "match_sources": sorted(match_sources), "kltest_sources": sorted(test_sources),
        "mine_sources": [{"source": d["source"], "type": d["type"], "sha256": _sha(d["text"])} for d in mine],
        "heldout_sources": [{"source": d["source"], "type": d["type"], "sha256": _sha(d["text"])} for d in held],
    }
    return {"splits": splits, "mine": mine, "held": held, "manifest": manifest}


# ================================================================================================ chunking + scoring
def chunk_docs(tok, docs: Sequence[Dict[str, str]], ctx: int, max_tok_per_doc: int, min_ctx: int = 16) -> List[Dict[str, Any]]:
    """Cut docs into <=ctx-token chunks with stride ctx//2. Valid predicting positions j in [j_lo, len-2] are disjoint
    across a doc's chunks (each doc token scored once) and have >= ctx//2 - 1 tokens of left context (except doc start)."""
    stride = ctx // 2
    chunks: List[Dict[str, Any]] = []
    for d in docs:
        ids = tok(d["text"], add_special_tokens=False)["input_ids"][:int(d.get("max_tok", max_tok_per_doc))]
        if len(ids) < min_ctx + 2:
            continue
        k = 0
        while True:
            st = k * stride
            sub = ids[st:st + ctx]
            if len(sub) < 2:
                break
            j_lo = (min_ctx - 1) if k == 0 else (ctx - stride - 1)
            if j_lo <= len(sub) - 2:
                chunks.append({"ids": sub, "source": d["source"], "type": d["type"], "doc_id": d["id"],
                               "doc_off": st, "j_lo": j_lo})
            if st + ctx >= len(ids):
                break
            k += 1
    return chunks


def _pad_right(chunk_ids: Sequence[Sequence[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    L = max(len(x) for x in chunk_ids)
    ids = torch.full((len(chunk_ids), L), pad_id, dtype=torch.long)
    am = torch.zeros((len(chunk_ids), L), dtype=torch.long)
    for i, x in enumerate(chunk_ids):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        am[i, :len(x)] = 1
    return ids, am


def _pad_left(seqs: Sequence[Sequence[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    L = max(len(x) for x in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, x in enumerate(seqs):
        ids[i, L - len(x):] = torch.tensor(x, dtype=torch.long)
        am[i, L - len(x):] = 1
    return ids, am


@torch.no_grad()
def chunk_token_stats(mod, chunks: Sequence[Dict[str, Any]], pad_id: int, bs: int = 8, ref=None) -> List[Dict[str, np.ndarray]]:
    """Per chunk: next-token NLL (len-1), argmax (len-1) and, if ref is given, KL(ref || mod) per position."""
    dev = next(mod.parameters()).device
    out: List[Dict[str, np.ndarray]] = []
    for st in range(0, len(chunks), bs):
        sub = chunks[st:st + bs]
        ids, am = _pad_right([c["ids"] for c in sub], pad_id)
        ids, am = ids.to(dev), am.to(dev)
        lp = F.log_softmax(mod(ids, attention_mask=am, use_cache=False).logits[:, :-1, :].float(), dim=-1)
        tgt = ids[:, 1:]
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        amax = lp.argmax(-1)
        kl = None
        if ref is not None:
            rlp = F.log_softmax(ref(ids, attention_mask=am, use_cache=False).logits[:, :-1, :].float(), dim=-1)
            kl = (rlp.exp() * (rlp - lp)).sum(-1)
            del rlp
        for i, c in enumerate(sub):
            n = len(c["ids"]) - 1
            rec = {"nll": nll[i, :n].cpu().numpy().astype(np.float64), "argmax": amax[i, :n].cpu().numpy()}
            if kl is not None:
                rec["kl"] = kl[i, :n].cpu().numpy().astype(np.float64)
            out.append(rec)
        del lp, nll, amax, kl
    return out


def gap_candidates(chunks, sR, sD, p_min: float) -> List[Dict[str, Any]]:
    cands = []
    for ci, c in enumerate(chunks):
        tgt = np.asarray(c["ids"][1:])
        for j in range(c["j_lo"], len(c["ids"]) - 1):
            pD = float(np.exp(-sD[ci]["nll"][j]))
            if pD >= p_min and int(sR[ci]["argmax"][j]) != int(tgt[j]):
                cands.append({"ci": ci, "j": j, "gap": float(sR[ci]["nll"][j] - sD[ci]["nll"][j]), "pD": pD,
                              "pR": float(np.exp(-sR[ci]["nll"][j])), "type": c["type"], "source": c["source"],
                              "doc_pos": c["doc_off"] + j})
    return cands


def _greedy_select(cands, chunks, K: int, per_source_cap: int, min_sep: int, dedupe_tail: int) -> List[Dict[str, Any]]:
    """Greedy pick under per-source cap, per-doc min separation, and near-duplicate (last-`dedupe_tail` tokens + target)."""
    per_src: Dict[str, int] = {}
    taken_pos: Dict[str, List[int]] = {}
    seen_tails = set()
    sel = []
    for c in cands:
        if len(sel) >= K:
            break
        src = c["source"]
        if per_src.get(src, 0) >= per_source_cap:
            continue
        doc = chunks[c["ci"]]["doc_id"]
        if any(abs(c["doc_pos"] - p) < min_sep for p in taken_pos.get(doc, [])):
            continue
        ids = chunks[c["ci"]]["ids"]
        tail = tuple(ids[max(0, c["j"] + 1 - dedupe_tail):c["j"] + 2])
        if tail in seen_tails:
            continue
        seen_tails.add(tail)
        per_src[src] = per_src.get(src, 0) + 1
        taken_pos.setdefault(doc, []).append(c["doc_pos"])
        sel.append(c)
    return sel


def select_gap_windows(cands, chunks, K, per_source_cap, min_sep, dedupe_tail=48) -> List[Dict[str, Any]]:
    ordered = sorted(cands, key=lambda c: (-c["gap"], c["source"], c["doc_pos"]))
    return _greedy_select(ordered, chunks, K, per_source_cap, min_sep, dedupe_tail)


def select_generic_windows(chunks, sR, sD, gap_sel, seed: int, min_sep: int, p_min: float = 0.5) -> List[Dict[str, Any]]:
    """GENERIC-KD: random NON-gap positions from the SAME source files, matching per-file counts of the gap windows."""
    rng = random.Random(seed)
    gap_keys = set((c["ci"], c["j"]) for c in gap_sel)
    by_src: Dict[str, List[Tuple[int, int]]] = {}
    for ci, c in enumerate(chunks):
        tgt = c["ids"][1:]
        for j in range(c["j_lo"], len(c["ids"]) - 1):
            is_gap = (np.exp(-sD[ci]["nll"][j]) >= p_min) and int(sR[ci]["argmax"][j]) != int(tgt[j])
            if not is_gap and (ci, j) not in gap_keys:
                by_src.setdefault(c["source"], []).append((ci, j))
    need: Dict[str, int] = {}
    for c in gap_sel:
        need[c["source"]] = need.get(c["source"], 0) + 1
    out = []
    for src in sorted(need):
        pool = by_src.get(src, [])
        rng.shuffle(pool)
        picked: List[int] = []
        for ci, j in pool:
            if len(picked) >= need[src]:
                break
            pos = chunks[ci]["doc_off"] + j
            if any(abs(pos - p) < min_sep for p in picked):
                continue
            picked.append(pos)
            out.append({"ci": ci, "j": j, "gap": float(sR[ci]["nll"][j] - sD[ci]["nll"][j]),
                        "pD": float(np.exp(-sD[ci]["nll"][j])), "pR": float(np.exp(-sR[ci]["nll"][j])),
                        "type": chunks[ci]["type"], "source": src, "doc_pos": pos})
    return out


def select_random_windows(chunks, sR, sD, K: int, seed: int) -> List[Dict[str, Any]]:
    """RAND-WINDOWS: uniform random valid positions from the whole mine pool (no gap filter)."""
    rng = random.Random(seed)
    allpos = [(ci, j) for ci, c in enumerate(chunks) for j in range(c["j_lo"], len(c["ids"]) - 1)]
    pick = rng.sample(allpos, min(K, len(allpos)))
    return [{"ci": ci, "j": j, "gap": float(sR[ci]["nll"][j] - sD[ci]["nll"][j]), "pD": float(np.exp(-sD[ci]["nll"][j])),
             "pR": float(np.exp(-sR[ci]["nll"][j])), "type": chunks[ci]["type"], "source": chunks[ci]["source"],
             "doc_pos": chunks[ci]["doc_off"] + j} for ci, j in pick]


def windows_to_batches(sel, chunks, pad_id: int, bs: int) -> Tuple[List[GN.Batch], List[Tuple[int, ...]]]:
    """Window = chunk prefix ids[0..j] (last position predicts ids[j+1]); left-padded batches for the last-token objective."""
    seqs = [tuple(chunks[c["ci"]]["ids"][:c["j"] + 1]) for c in sel]
    batches = []
    for st in range(0, len(seqs), bs):
        ids, am = _pad_left(seqs[st:st + bs], pad_id)
        batches.append((ids, am))
    return batches, seqs


def type_mix(sel) -> Dict[str, Any]:
    n = max(len(sel), 1)
    cnt = {t: sum(1 for c in sel if c["type"] == t) for t in SOURCE_TYPES}
    return {"n": len(sel), "counts": cnt, "fractions": {t: round(cnt[t] / n, 4) for t in SOURCE_TYPES},
            "n_sources": len(set(c["source"] for c in sel)),
            "mean_gap": float(np.mean([c["gap"] for c in sel])) if sel else 0.0,
            "mean_pD": float(np.mean([c["pD"] for c in sel])) if sel else 0.0,
            "mean_pR": float(np.mean([c["pR"] for c in sel])) if sel else 0.0}


# ================================================================================================ shuffled teacher
class TableLastTokenTeacher(torch.nn.Module):
    """Stand-in donor returning precomputed donor last-position logits per window (looked up by unpadded ids).
    seed=None -> identity (exact real teacher, used when the solver runs on another device than the donor);
    seed=int  -> SHUF-TEACHER: each window gets the donor logits of a DIFFERENT window (seeded derangement).
    Only `.logits[:, -1, :]` is read by the GN v2 donor_logit_kl objective."""

    def __init__(self, mD, batches: Sequence[GN.Batch], seqs: Sequence[Tuple[int, ...]], seed: Optional[int]):
        super().__init__()
        dev = next(mD.parameters()).device
        lg_all = []
        with torch.no_grad():
            for ids, am in batches:
                lg_all.append(mD(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, -1, :].float().cpu())
        lg = torch.cat(lg_all, 0)
        n = lg.shape[0]
        if seed is None:
            perm = list(range(n))
        else:
            order = list(range(n))
            random.Random(seed).shuffle(order)
            perm = [0] * n
            for a in range(n):  # cyclic shift inside a shuffled order = derangement (n >= 2)
                perm[order[a]] = order[(a + 1) % n]
            if len(set(seqs)) != len(seqs):
                raise ValueError("duplicate windows; cannot key the shuffled teacher")
        self.perm = perm
        self.table = {s: lg[perm[i]] for i, s in enumerate(seqs)}
        self.out_dev = torch.device("cpu")

    def forward(self, input_ids, attention_mask=None, use_cache=False, **_kw):
        rows = []
        input_ids = input_ids.cpu()
        attention_mask = attention_mask.cpu() if attention_mask is not None else None
        for b in range(input_ids.shape[0]):
            m = attention_mask[b].bool() if attention_mask is not None else torch.ones_like(input_ids[b], dtype=torch.bool)
            rows.append(self.table[tuple(int(x) for x in input_ids[b][m].tolist())])
        return SimpleNamespace(logits=torch.stack(rows, 0).to(self.out_dev)[:, None, :])


# ================================================================================================ alpha materialize / KL match
_ATTR = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj", "gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


@torch.no_grad()
def materialize_alpha(m_init: Qwen3ForCausalLM, mR_cfg, deltas: Dict[str, torch.Tensor], alpha: float) -> Qwen3ForCausalLM:
    """m_init + alpha * (appended-slice FP32 delta), folded at m_init's dtype. alpha=1 reproduces the GN fold exactly."""
    hd = getattr(mR_cfg, "head_dim", None) or (mR_cfg.hidden_size // mR_cfg.num_attention_heads)
    q0, k0, f0 = mR_cfg.num_attention_heads * hd, mR_cfg.num_key_value_heads * hd, mR_cfg.intermediate_size
    m = copy.deepcopy(m_init)
    for name, d in deltas.items():
        ltag, part, proj = name.split(".")
        layer = m.model.layers[int(ltag[1:])]
        lin = getattr(layer.self_attn if part == "attn" else layer.mlp, _ATTR[proj])
        w = lin.weight.float()
        dd = d.to(w.device).float() * float(alpha)
        if proj in ("q",):
            w[q0:].add_(dd)
        elif proj in ("k", "v"):
            w[k0:].add_(dd)
        elif proj in ("gate", "up"):
            w[f0:].add_(dd)
        elif proj == "o":
            w[:, q0:].add_(dd)
        elif proj == "down":
            w[:, f0:].add_(dd)
        lin.weight.copy_(w.to(lin.weight.dtype))
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


@torch.no_grad()
def km_kl(mod, ref_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]) -> Dict[str, float]:
    """Mean per-token KL(stock || mod) on the fit-disjoint MATCH split, per group, plus mean(code, prose)."""
    dev = next(mod.parameters()).device
    res = {}
    for g, cache in ref_cache.items():
        num, den = 0.0, 0
        for ids, am, lr in cache:
            ids_d, am_d = ids.to(dev), am.to(dev)
            lp = F.log_softmax(mod(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
            lrd = lr.to(dev)
            vm = am_d[:, :-1].bool() & am_d[:, 1:].bool()
            kl = (lrd.exp() * (lrd - lp)).sum(-1)[vm]
            num += float(kl.sum().item())
            den += int(kl.numel())
        res[g] = num / max(den, 1)
    res["mean"] = float(np.mean([res[g] for g in ref_cache]))
    return res


def kl_match_alpha(m_init, mR_cfg, deltas, ref_cache, target: float, rtol: float = 0.05,
                   alpha_max: float = 8.0, iters: int = 12, eval_dev: Optional[torch.device] = None) -> Dict[str, Any]:
    trace: List[Tuple[float, float]] = []

    def f(a):
        m = materialize_alpha(m_init, mR_cfg, deltas, a)
        if eval_dev is not None:
            m = m.to(eval_dev)
        v = km_kl(m, ref_cache)["mean"]
        trace.append((round(a, 6), v))
        return m, v

    hi = 1.0
    m_hi, k_hi = f(hi)
    while k_hi < target and hi < alpha_max:
        del m_hi
        hi = min(hi * 2.0, alpha_max)
        m_hi, k_hi = f(hi)
    if k_hi < target:
        return {"alpha": hi, "kl": k_hi, "model": m_hi, "reachable": False,
                "within_tol": abs(k_hi - target) <= rtol * target, "rel_err": abs(k_hi - target) / max(target, 1e-12), "trace": trace}
    lo, best = 0.0, (hi, k_hi, m_hi)
    for _ in range(iters):
        if abs(best[1] - target) <= rtol * target:
            break
        mid = 0.5 * (lo + hi)
        m_mid, k_mid = f(mid)
        if abs(k_mid - target) < abs(best[1] - target):
            old = best[2]
            best = (mid, k_mid, m_mid)
            del old
        else:
            del m_mid
        if k_mid < target:
            lo = mid
        else:
            hi = mid
    rel = abs(best[1] - target) / max(target, 1e-12)
    return {"alpha": best[0], "kl": best[1], "model": best[2], "reachable": True, "within_tol": bool(rel <= rtol),
            "rel_err": rel, "trace": trace}


# ================================================================================================ held-out eval
def hard_token_metrics(sA, sR, sD, chunks, sel) -> Dict[str, Any]:
    def _m(sub):
        if not sub:
            return {"n": 0}
        tg = [chunks[c["ci"]]["ids"][c["j"] + 1] for c in sub]
        acc = [int(sA[c["ci"]]["argmax"][c["j"]]) == int(t) for c, t in zip(sub, tg)]
        na = np.array([sA[c["ci"]]["nll"][c["j"]] for c in sub])
        nr = np.array([sR[c["ci"]]["nll"][c["j"]] for c in sub])
        nd = np.array([sD[c["ci"]]["nll"][c["j"]] for c in sub])
        gap = float(nr.mean() - nd.mean())
        return {"n": len(sub), "top1_acc": float(np.mean(acc)), "nll_arm": float(na.mean()), "nll_stock": float(nr.mean()),
                "nll_donor": float(nd.mean()), "nll_gap_closure": float((nr.mean() - na.mean()) / gap) if gap > 1e-9 else 0.0}
    out = {"all": _m(sel)}
    for t in SOURCE_TYPES:
        out[t] = _m([c for c in sel if c["type"] == t])
    return out


def heldout_type_retention(sA, sR, chunks) -> Dict[str, Any]:
    """Per source type: token-weighted KL / NLL ratio vs stock with source-file cluster bootstrap, and easy-token kept rate."""
    out = {}
    for t in SOURCE_TYPES:
        idx = [i for i, c in enumerate(chunks) if c["type"] == t]
        if not idx:
            continue
        doc_kl, nm, nr, nt, srcs, kept, n_easy = [], [], [], [], [], 0, 0
        for i in idx:
            c = chunks[i]
            j0, j1 = c["j_lo"], len(c["ids"]) - 1
            tgt = np.asarray(c["ids"][1:])[j0:j1]
            doc_kl.append(float(sA[i]["kl"][j0:j1].mean()))
            nm.append(float(sA[i]["nll"][j0:j1].sum()))
            nr.append(float(sR[i]["nll"][j0:j1].sum()))
            nt.append(j1 - j0)
            srcs.append(c["source"])
            easy = sR[i]["argmax"][j0:j1] == tgt
            n_easy += int(easy.sum())
            kept += int(((sA[i]["argmax"][j0:j1] == tgt) & easy).sum())
        ntv = np.array(nt, float)
        ret = {"doc_kl": np.array(doc_kl), "doc_nll_mod": np.array(nm), "doc_nll_ref": np.array(nr), "doc_ntok": ntv,
               "doc_sources": srcs}
        boot = H.retention_bootstrap(ret, n_boot=2000, seed=0)
        out[t] = {"kl_mean": float((np.array(doc_kl) * ntv).sum() / ntv.sum()),
                  "nll_ratio": float(np.exp((np.sum(nm) - np.sum(nr)) / ntv.sum())),
                  "kl_ci": boot["kl_mean_ci"], "nll_ratio_ci": boot["ppl_ratio_ci"], "n_clusters": boot["n_clusters"],
                  "cluster_mode": boot["cluster_mode"], "n_tokens": int(ntv.sum()),
                  "easy_kept": float(kept / max(n_easy, 1)), "n_easy": n_easy}
    return out


# ================================================================================================ main
def parse_bands(s: str) -> List[Tuple[int, ...]]:
    out = []
    for part in s.split(","):
        a, b = part.strip().split("-")
        out.append(tuple(range(int(a), int(b) + 1)))
    return out


def band_tag(band: Sequence[int]) -> str:
    return f"L{band[0]}-{band[-1]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="phaseE_out")
    ap.add_argument("--n-windows", type=int, default=64)
    ap.add_argument("--gn-steps", type=int, default=6)
    ap.add_argument("--cg-iters", type=int, default=16)
    ap.add_argument("--bands", default="8-19,14-27")
    ap.add_argument("--control-bands", default="first", choices=["first", "all", "none"])
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--extra-prose-jsonl", default="")
    ap.add_argument("--ctx", type=int, default=160)
    ap.add_argument("--p-donor-min", type=float, default=0.5)
    ap.add_argument("--per-source-cap", type=int, default=3)
    ap.add_argument("--min-sep", type=int, default=24)
    ap.add_argument("--n-eval-hard", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=128, help="HOP2 discovery items per split")
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--lam-ret", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-doc-chars", type=int, default=12000)
    ap.add_argument("--max-tok-per-doc", type=int, default=2400)
    ap.add_argument("--max-prose-chars", type=int, default=40000)
    ap.add_argument("--max-tok-per-prose-doc", type=int, default=6000)
    ap.add_argument("--n-gen-seeds", type=int, default=48)
    ap.add_argument("--n-gen-seeds-held", type=int, default=24)
    ap.add_argument("--n-mine-code-files", type=int, default=0, help="0 = all remaining code_fit files")
    ap.add_argument("--n-held-code-files", type=int, default=0, help="0 = all code_test files")
    ap.add_argument("--n-prose-topics", type=int, default=0, help="0 = all mine/heldout pydoc topics")
    ap.add_argument("--prose-ret-frac", type=float, default=0.4)
    ap.add_argument("--n-ret-code", type=int, default=16)
    ap.add_argument("--n-ret-prose", type=int, default=16)
    ap.add_argument("--n-match", type=int, default=8)
    ap.add_argument("--n-kltest", type=int, default=32)
    ap.add_argument("--max-lm-trials", type=int, default=5)
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--diag-probes", type=int, default=4, help="block-Jacobi Hutchinson probes per GN step")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="device for mining / eval / KL-match")
    ap.add_argument("--solver-device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="device for GN v2 compile; auto = --device, except MPS -> cpu (MPS lacks forward-AD for F.linear)")
    args = ap.parse_args()

    if args.smoke:
        args.n_windows = min(args.n_windows, 8)
        args.gn_steps = min(args.gn_steps, 3)
        args.cg_iters = min(args.cg_iters, 3)
        if args.bands == "8-19,14-27":
            args.bands = "22-27"
        args.n_eval_hard = min(args.n_eval_hard, 24)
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

    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "phaseE_results.json")
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)
    if args.solver_device == "auto":
        sdev = torch.device("cpu") if dev.type == "mps" else dev
    else:
        sdev = torch.device(args.solver_device)
    if sdev.type == "mps":
        print("WARNING: GN v2 forward-mode AD (F.linear JVP) is not implemented on MPS in torch 2.15; compile will fail.",
              flush=True)
    t_all = time.time()
    print(f"=== PHASE E OUTCOME-GAP (dev={dev}, solver_dev={sdev}, smoke={args.smoke}, sealed_suite_v1=CLOSED) ===", flush=True)
    bands = parse_bands(args.bands)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)

    out: Dict[str, Any] = {"config": vars(args), "dev": str(dev), "bands": [band_tag(b) for b in bands],
                           "objective": {"task": "donor_logit_kl@gap_position", "retention": "forward_kl",
                                         "justification": "donor argmax == y_true (p>=0.5) by selection; bounded soft target "
                                                          "with exact PSD Fisher curvature (same objective that passed Phase D "
                                                          "Stage 1 Caesar); one-hot NLL has no finite optimum on 64 positions; "
                                                          "SHUF-TEACHER is exactly defined by permuting donor distributions."},
                           "results": {}, "timing": {}}

    def _dump():
        out["timing"]["total_sec"] = round(time.time() - t_all, 1)
        if torch.cuda.is_available():
            out["timing"]["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        with open(res_path, "w") as f:
            json.dump(out, f, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))

    # ------------------------------------------------------------------ corpus
    t0 = time.time()
    corpus = build_corpus(args, args.out_dir)
    splits = corpus["splits"]
    with open(os.path.join(args.out_dir, "phaseE_corpus_manifest.json"), "w") as f:
        json.dump(corpus["manifest"], f, indent=2)
    mine_chunks = chunk_docs(tok, corpus["mine"], args.ctx, args.max_tok_per_doc)
    held_chunks = chunk_docs(tok, corpus["held"], args.ctx, args.max_tok_per_doc)

    def _tok_mix(chunks):
        return {t: int(sum(len(c["ids"]) - 1 - c["j_lo"] for c in chunks if c["type"] == t)) for t in SOURCE_TYPES}
    out["corpus"] = {"n_mine_docs": len(corpus["mine"]), "n_held_docs": len(corpus["held"]),
                     "n_mine_chunks": len(mine_chunks), "n_held_chunks": len(held_chunks),
                     "mine_scored_tokens_by_type": _tok_mix(mine_chunks), "held_scored_tokens_by_type": _tok_mix(held_chunks)}
    print(f"[corpus] mine docs={len(corpus['mine'])} chunks={len(mine_chunks)} tokens={out['corpus']['mine_scored_tokens_by_type']} | "
          f"held docs={len(corpus['held'])} chunks={len(held_chunks)}", flush=True)

    # ------------------------------------------------------------------ outcome-gap scoring
    sR_m = chunk_token_stats(mR, mine_chunks, pad_id, args.bs)
    sD_m = chunk_token_stats(mD, mine_chunks, pad_id, args.bs)
    sR_h = chunk_token_stats(mR, held_chunks, pad_id, args.bs)
    sD_h = chunk_token_stats(mD, held_chunks, pad_id, args.bs)
    cand_m = gap_candidates(mine_chunks, sR_m, sD_m, args.p_donor_min)
    cand_h = gap_candidates(held_chunks, sR_h, sD_h, args.p_donor_min)
    gap_sel = select_gap_windows(cand_m, mine_chunks, args.n_windows, args.per_source_cap, args.min_sep)
    held_top = select_gap_windows(cand_h, held_chunks, args.n_eval_hard, args.per_source_cap, args.min_sep)
    gen_sel = select_generic_windows(mine_chunks, sR_m, sD_m, gap_sel, seed=SPLIT_SEED + 11, min_sep=args.min_sep,
                                     p_min=args.p_donor_min)
    rnd_sel = select_random_windows(mine_chunks, sR_m, sD_m, len(gap_sel), seed=SPLIT_SEED + 13)
    out["mining"] = {
        "scoring_sec": round(time.time() - t0, 1),
        "candidates_by_type_mine": {t: sum(1 for c in cand_m if c["type"] == t) for t in SOURCE_TYPES},
        "candidates_by_type_held": {t: sum(1 for c in cand_h if c["type"] == t) for t in SOURCE_TYPES},
        "gap_windows_mix": type_mix(gap_sel), "generic_windows_mix": type_mix(gen_sel),
        "rand_windows_mix": type_mix(rnd_sel), "held_hard_top_mix": type_mix(held_top),
        "held_hard_all_mix": type_mix(cand_h),
    }
    print(f"[mining] candidates mine={out['mining']['candidates_by_type_mine']} held={out['mining']['candidates_by_type_held']}", flush=True)
    print(f"[mining] GAP windows mix={out['mining']['gap_windows_mix']}", flush=True)

    def _win_dump(sel, chunks):
        rows = []
        for c in sel:
            ids = chunks[c["ci"]]["ids"]
            rows.append({"source": c["source"], "type": c["type"], "doc_pos": c["doc_pos"], "gap": round(c["gap"], 4),
                         "pD": round(c["pD"], 4), "pR": round(c["pR"], 4), "ctx_len": c["j"] + 1,
                         "ctx_tail": tok.decode(ids[max(0, c["j"] - 40):c["j"] + 1]), "target": tok.decode([ids[c["j"] + 1]])})
        return rows
    with open(os.path.join(args.out_dir, "phaseE_windows.json"), "w") as f:
        json.dump({"gap": _win_dump(gap_sel, mine_chunks), "generic": _win_dump(gen_sel, mine_chunks),
                   "rand": _win_dump(rnd_sel, mine_chunks), "held_top": _win_dump(held_top, held_chunks)}, f, indent=1)
    if len(gap_sel) < 2:
        raise RuntimeError(f"only {len(gap_sel)} outcome-gap windows found; enlarge the corpus")
    _dump()

    # ------------------------------------------------------------------ retention / match / kl-test / eval sets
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
                        "code_match_n": len(splits["code_match"][:args.n_match]), "prose_match_n": len(splits["prose_match"][:args.n_match])}

    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(args.n_eval, 10, 2, 84001)
    p9, t9, v9, _, _ = H.make_hop2_sealed(args.n_eval, 9, 5, 84002)
    p1, t1, v1, _, _ = H.make_hop2_sealed(args.n_eval, 10, 2, 84003, one_hop=True)
    disc_hop = {
        "HOP2_10KV_SEALED": H._hop_items("PE10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items("PEF", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items("PE9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items("PE1", p1, t1, v1),
    }
    cp3, ct3 = H.make_caesar_discovery(3)
    caesar_items = [{"id": f"PE-C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp3, ct3))]

    def _eval_arm(tag: str, mod, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        te = time.time()
        sA = chunk_token_stats(mod, held_chunks, pad_id, args.bs, ref=mR)
        hard_all = hard_token_metrics(sA, sR_h, sD_h, held_chunks, cand_h)
        hard_top = hard_token_metrics(sA, sR_h, sD_h, held_chunks, held_top)
        hret = heldout_type_retention(sA, sR_h, held_chunks)
        del sA
        P = H.evaluate_arm(mod, tok, disc_hop, ref_mod=None, bs=32,
                           splits=["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"])
        cae = PD.eval_caesar_detailed(mod, tok, caesar_items, bs=24)
        rc = H.eval_retention_pair(mod, mR, tok, code_kltest, bs=8)
        rp = H.eval_retention_pair(mod, mR, tok, prose_kltest, bs=8)
        kmv = km_kl(mod, ref_match)
        met = {
            "hard_top": hard_top, "hard_all": hard_all, "heldout_by_type": hret,
            "10KV": float(P["HOP2_10KV_SEALED"]["correct"].mean()), "Flip": float(P["HOP2_EDGE_FLIP_SEALED"]["correct"].mean()),
            "Both": float(P["HOP2_PAIRED_BOTH"]["correct"].mean()), "9KV5s": float(P["HOP2_9KV_5s_SEALED"]["correct"].mean()),
            "1Hop": float(P["HOP1_RETENTION_SEALED"]["correct"].mean()),
            "caesar3": {k: v for k, v in cae.items() if k != "hits"},
            "code_kl": rc["kl_mean"], "code_p99": rc["kl_p99"], "code_ppl": rc["ppl_ratio"],
            "prose_kl": rp["kl_mean"], "prose_p99": rp["kl_p99"], "prose_ppl": rp["ppl_ratio"],
            "match_kl": kmv, "eval_sec": round(time.time() - te, 1),
        }
        if extra:
            met.update(extra)
        hc, hp = hret.get("code", {}), hret.get("prose", {})
        print(f"  [{tag:22s}] HARDtop={hard_top['all'].get('top1_acc', 0):.3f} (clos={hard_top['all'].get('nll_gap_closure', 0):+.3f}) "
              f"HARDall={hard_all['all'].get('top1_acc', 0):.3f} | heldNLLx code={hc.get('nll_ratio', float('nan')):.4f} "
              f"prose={hp.get('nll_ratio', float('nan')):.4f} | 10KV={met['10KV']:.3f} Both={met['Both']:.3f} 1Hop={met['1Hop']:.3f} "
              f"Caes3={cae['exact_acc']:.3f} | CodeKL={met['code_kl']:.4f} ProseKL={met['prose_kl']:.4f} kmKL={kmv['mean']:.5f}",
              flush=True)
        out["results"][tag] = met
        _dump()
        return met

    _eval_arm("STOCK", mR)
    out["results"]["DONOR_hard_ref"] = {
        "hard_top_donor_top1": float(np.mean([int(sD_h[c["ci"]]["argmax"][c["j"]]) == held_chunks[c["ci"]]["ids"][c["j"] + 1] for c in held_top])) if held_top else 0.0,
        "hard_all_donor_top1": float(np.mean([int(sD_h[c["ci"]]["argmax"][c["j"]]) == held_chunks[c["ci"]]["ids"][c["j"] + 1] for c in cand_h])) if cand_h else 0.0,
    }
    _dump()

    # ------------------------------------------------------------------ quiet-lane init (shared by all arms)
    lay_all = sorted(set(l for b in bands for l in b))
    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=lay_all,
                                               max_tokens_per_source=1024)
    m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=args.add_kv, add_mlp=args.add_mlp, z_attn_by_layer=z_a,
                                           z_mlp_by_layer=z_m, active_layers=lay_all, init_mode="masked_svd",
                                           split_gate_up_subspace=True)
    del z_a, z_m
    if sdev != dev:
        m_init = m_init.to(sdev)
    _free(dev)

    gap_b, gap_seqs = windows_to_batches(gap_sel, mine_chunks, pad_id, args.bs)
    gen_b, gen_seqs = windows_to_batches(gen_sel, mine_chunks, pad_id, args.bs)
    rnd_b, rnd_seqs = windows_to_batches(rnd_sel, mine_chunks, pad_id, args.bs)

    def _cfg(band):
        return QGN.QuietLaneGNConfig(
            active_layers=tuple(band), edit_head_lane=True, edit_mlp_lane=True, objective="donor_logit_kl",
            retention_mode="forward_kl", schedule="alternating", gn_steps=args.gn_steps, max_cg_iters=args.cg_iters,
            gamma_ridge=0.05, tau_init=0.10, lam_ret=args.lam_ret, max_lm_trials=args.max_lm_trials,
            n_diag_probes=args.diag_probes)

    def _hist_summary(res):
        return {"total_sec": res.total_sec, "total_matvecs": res.total_matvecs,
                "accepted_steps": sum(1 for h in res.history if h["accepted"]),
                "task_trace": [round(h["task0"], 5) for h in res.history], "ret_trace": [round(h["ret0"], 6) for h in res.history]}

    ctrl_band_idx = {"first": [0], "all": list(range(len(bands))), "none": []}[args.control_bands]
    for bi, band in enumerate(bands):
        bt = band_tag(band)
        print(f"\n=== BAND {bt}: PE-GAP (n_windows={len(gap_sel)}) ===", flush=True)
        teacher_main = mD if sdev == dev else TableLastTokenTeacher(mD, gap_b, gap_seqs, seed=None)
        res = QGN.compile_quiet_lane_gn_v2(m_init, mR, teacher_main, [], ret, BRIDGE7, _cfg(band), logit_batches=gap_b)
        del teacher_main
        res.model = res.model.to(dev)
        main_tag = f"PE-GAP-{bt}"
        hist = _hist_summary(res)
        print(f"  [compile] {hist}", flush=True)
        met = _eval_arm(main_tag, res.model, {"compile": hist})
        ck = os.path.join(args.out_dir, f"ckpt_{main_tag.lower()}")
        out["results"][main_tag]["verify"] = PD.verify_quiet_lane_deployment(res.model, mR, tok, ck)
        print(f"  [verify] {out['results'][main_tag]['verify']}", flush=True)
        if not args.keep_ckpt and os.path.isdir(ck):
            import shutil
            shutil.rmtree(ck)
        out["results"][main_tag]["history"] = res.history
        _dump()
        target = met["match_kl"]["mean"]
        del res
        _free(dev)

        if bi not in ctrl_band_idx:
            continue
        for ctag, batches, seqs, tseed in (("PE-SHUF-TEACHER", gap_b, gap_seqs, SPLIT_SEED + 17),
                                           ("PE-GENERIC-KD", gen_b, gen_seqs, None),
                                           ("PE-RAND-WINDOWS", rnd_b, rnd_seqs, None)):
            tag = f"{ctag}-{bt}"
            teacher = TableLastTokenTeacher(mD, batches, seqs, seed=tseed) if (tseed is not None or sdev != dev) else mD
            print(f"\n--- {tag} (KL-matched to {main_tag} match_kl={target:.6f}) ---", flush=True)
            r = QGN.compile_quiet_lane_gn_v2(m_init, mR, teacher, [], ret, BRIDGE7, _cfg(band), logit_batches=batches)
            del teacher
            hist = _hist_summary(r)
            print(f"  [compile] {hist}", flush=True)
            unm = km_kl(r.model.to(dev), ref_match)["mean"]
            km = kl_match_alpha(m_init, mR.config, r.fp32_deltas, ref_match, target, rtol=0.05, eval_dev=dev)
            print(f"  [km] alpha={km['alpha']:.4f} kl={km['kl']:.6f} (unmatched {unm:.6f}) within_tol={km['within_tol']}", flush=True)
            del r
            _free(dev)
            _eval_arm(tag, km["model"], {"compile": hist, "km_alpha": km["alpha"], "km_kl": km["kl"], "km_target": target,
                                         "km_within_tol": km["within_tol"], "km_rel_err": km["rel_err"], "km_trace": km["trace"],
                                         "unmatched_match_kl": unm})
            del km
            _free(dev)
        _free(dev)

    _dump()
    print(f"\nPHASE E DONE in {time.time() - t_all:.0f}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
