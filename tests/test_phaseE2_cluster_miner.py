#!/usr/bin/env python3
"""CPU unit tests for experiments/phaseE2_grokking_cluster_miner.py — toy Qwen3 models, synthetic data, ZERO network.

1. Stage 2 perturbation: scope-exact Python alpha-renaming (re-parses, executed semantics identical, builtins / keywords /
   attributes / self / keyword-passed parameters / f-string names / globals / dynamic-scope functions untouched, module
   helper renamed, renamed-target tracking incl. the " name" static-prefix case and a full char-level alignment);
   trace re-execution (identity round trip, every perturbed value equals an independent re-execution, literals shifted,
   variables renamed); math replay (identity == PE.make_math_doc, every perturbed answer arithmetically exact).
2. Exact gradient Gram: factored identity sum_l sum_{t,s} (u_it.u_js)(a_it.a_js) and the per-layer materialised path ==
   explicit flattened gradient dot products (< 1e-5); rank-1 identity sum_l (u_il.u_jl)(a_il.a_jl) for single positions;
   hook-captured lane gradients on a toy float64 Qwen3 quiet lane == per-example autograd w.r.t. the appended o_proj /
   down_proj columns (unpadded < 1e-5, mixed-length right-padded batch < 1e-4), and the single-position Gram is exact
   ONLY in the last layer.
3. Clustering: two planted multi-source clusters recovered with F1 == 1.0 (greedy and spectral seeding), orthogonal
   high-gap outliers isolated and returned as the OUTLIER-GAP pool, single-source clusters rejected, per-layer
   coherence profile -> band selection, spectrum effective rank.
4. Pipeline: seed firewall (sealed_suite_v1 = 90001..90006 rejected, cross-check uses exactly 84001..84003), CLI flags +
   smoke overrides, Stage-1 moderate-band filter + balanced round robin, per-domain KL matching, lane restriction ==
   band-only build, and an end-to-end toy run of run_pipeline with every sealed builder patched to fail.
"""
from __future__ import annotations

import copy
import json
import os
import random
import re
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from experiments import phaseE2_grokking_cluster_miner as E2  # noqa: E402

PE = E2.PE
V = 100


def _toy(hidden=32, inter=64, layers=3, n_h=4, n_kv=2, hd=8, vocab=V, seed=101, dtype=torch.float32,
         eager=False) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=n_h, num_key_value_heads=n_kv, head_dim=hd, max_position_embeddings=512)
    if eager:
        cfg._attn_implementation = "eager"
    m = Qwen3ForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


class _Enc(dict):
    def to(self, dev):
        return _Enc({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in self.items()})


class _CharTok:
    """Char-level tokenizer (one token per character) with offsets / padding / decode; ids fit the toy vocab."""
    pad_token_id, eos_token_id, unk_token_id = 0, 1, 2
    pad_token, eos_token = "<pad>", "<eos>"

    def __init__(self):
        self.padding_side = "right"

    @staticmethod
    def cid(ch: str) -> int:
        if ch == "\n":
            return 3
        o = ord(ch)
        return o - 28 if 32 <= o <= 126 else 2

    def _ids(self, text):
        return [self.cid(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, return_tensors=None, padding=False,
                 truncation=False, max_length=None, **_kw):
        if isinstance(text, (list, tuple)):
            seqs = [self._ids(t) for t in text]
            if truncation and max_length:
                seqs = [s[:max_length] for s in seqs]
            if return_tensors == "pt":
                L = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), L), self.pad_token_id, dtype=torch.long)
                am = torch.zeros((len(seqs), L), dtype=torch.long)
                for i, s in enumerate(seqs):
                    if self.padding_side == "left":
                        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
                        am[i, L - len(s):] = 1
                    else:
                        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
                        am[i, :len(s)] = 1
                return _Enc(input_ids=ids, attention_mask=am)
            return _Enc(input_ids=seqs, attention_mask=[[1] * len(s) for s in seqs])
        ids = self._ids(text)
        if truncation and max_length:
            ids = ids[:max_length]
        out = _Enc(input_ids=ids)
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(ids))]
        if return_tensors == "pt":
            out["input_ids"] = torch.tensor([ids], dtype=torch.long)
            out["attention_mask"] = torch.ones((1, len(ids)), dtype=torch.long)
        return out

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for t in ids:
            t = int(t)
            if t == 3:
                out.append("\n")
            elif 4 <= t <= 98:
                out.append(chr(t + 28))
            elif t in (0, 1) and skip_special_tokens:
                continue
            else:
                out.append("?")
        return "".join(out)

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


SNIPPET = '''import math
from collections import Counter as _Counter

SCALE = 3


def _helper(value):
    return value * SCALE


def accumulate(values, factor, *extra, key=None, **opts):
    total = 0
    for item in values:
        total += _helper(item) * factor
    squares = [x * x for x in values if x > 0]
    best = max(squares) if squares else 0

    def inner(offset):
        return total + offset + len(extra)
    label = f"{total}"
    return inner(best) + len(opts) + len(label)


def keyword_user(alpha, beta=2):
    return alpha - beta


def calls_with_keywords(n):
    return keyword_user(alpha=n, beta=n + 1) + keyword_user(n)


class Box:
    size = 4

    def __init__(self, width):
        self.width = width
        self.area = width * self.size

    def grow(self, amount):
        result = self.width + amount
        self.width = result
        return result


def uses_global(n):
    global SCALE
    SCALE = n
    return SCALE


def dynamic(n):
    local_value = n + 1
    return locals()["local_value"]


def walrus(values):
    if (count := len(values)) > 2:
        return count
    return -count


def stats(numbers):
    mean = sum(numbers) / len(numbers)
    spread = max(numbers) - min(numbers)
    return math.floor(mean * 100) + spread
'''


def _run_snippet(src: str):
    ns: dict = {}
    exec(compile(src, "<snippet>", "exec"), ns)  # noqa: S102 - test fixture
    return (ns["accumulate"]([1, -2, 3], 2, 9, 8), ns["calls_with_keywords"](5), ns["Box"](3).grow(2), ns["Box"](3).area,
            ns["dynamic"](4), ns["walrus"]([1, 2, 3]), ns["walrus"]([1]), ns["stats"]([1.0, 2.0, 4.5]),
            ns["uses_global"](7), ns["accumulate"]([1, 2], 1))


def _replay(stmts):
    """Independent re-implementation of PE.make_trace_doc's eval/exec loop."""
    ns, out = {}, []
    g = {"__builtins__": __builtins__}
    for s in stmts:
        try:
            code = compile(s, "<t>", "eval")
        except SyntaxError:
            exec(compile(s, "<t>", "exec"), g, ns)  # noqa: S102
            out.append(None)
            continue
        v = eval(code, g, ns)  # noqa: S307
        out.append(None if v is None else repr(v))
    return out


# ================================================================================================ 1. perturbation
class TestPerturbation(unittest.TestCase):
    def test_python_alpha_renaming_preserves_syntax_and_semantics(self):
        pd = E2.perturb_python_source(SNIPPET)
        self.assertTrue(pd.applicable, pd.reason)
        self.assertEqual(pd.orig, SNIPPET)
        pert = pd.pert
        compile(pert, "<renamed>", "exec")
        self.assertEqual(_run_snippet(SNIPPET), _run_snippet(pert))
        for gone in ("squares", "item", "best", "label", "result", "amount", "spread", "count", "_helper"):
            self.assertIsNone(re.search(rf"\b{gone}\b", pert), f"{gone} should have been renamed")
        for kept in ("import math", "math.floor(", "from collections import Counter as _Counter", "len(", "max(",
                     "def keyword_user(alpha, beta=2):", "keyword_user(alpha=", "beta=", "self.width = ", "self.area = ",
                     "size = 4", "global SCALE", "def dynamic(n):", 'locals()["local_value"]', "local_value = n + 1",
                     'f"{total}"', "total = 0", "def __init__(self, ", "    def inner("):
            self.assertIn(kept, pert)
        self.assertIn("_h0", pert)
        self.assertIsNotNone(re.search(r"\b_v\d+\b", pert))
        for e in pd.edits:
            self.assertEqual(e[4], "id")
            self.assertTrue(pd.orig[e[0]:e[1]].isidentifier() and pd.pert[e[2]:e[3]].isidentifier())
            self.assertRegex(pd.pert[e[2]:e[3]], r"^_[vh]\d+$")
        self.assertGreaterEqual(pd.info.get("n_units_dynamic_skipped", 0), 1)
        self.assertGreaterEqual(pd.info.get("n_helpers_renamed", 0), 1)
        # unparsable source is reported, not crashed on
        bad = E2.perturb_python_source("def broken(:\n    pass\n")
        self.assertFalse(bad.applicable)
        self.assertTrue(bad.reason.startswith("parse_error"))

    def test_python_target_tracking(self):
        pd = E2.perturb_python_source(SNIPPET)
        orig, pert = pd.orig, pd.pert
        c0 = orig.index("        return result") + len("        return ")
        cp, role, ep0 = E2.map_target(pd, c0, c0 + len("result"))
        self.assertEqual(role, "id_start")
        self.assertEqual(ep0, cp)
        new = re.match(r"_v\d+", pert[cp:]).group(0)
        self.assertIn(f"        {new} = self.width + ", pert)
        self.assertIn(f"        self.width = {new}\n", pert)
        # a target inside a renamed identifier cannot be tracked
        self.assertEqual(E2.map_target(pd, c0 + 2, c0 + 4)[:2], (None, "inside_renamed_id"))
        # static target maps to the identical text
        cs = orig.index("self.area")
        cps, rs, _ = E2.map_target(pd, cs, cs + 4)
        self.assertEqual(rs, "static")
        self.assertEqual(pert[cps:cps + len("self.area")], "self.area")
        # BPE-style token " result" = static space + renamed identifier start
        cpp, rp, epp = E2.map_target(pd, c0 - 1, c0 + len("result"))
        self.assertEqual(rp, "id_start")
        self.assertEqual(pert[cpp], " ")
        self.assertEqual(epp, cpp + 1)
        # full alignment through a char-level tokenizer
        tok = _CharTok()
        oi, oo = E2.encode_with_offsets(tok, orig)
        pi, po = E2.encode_with_offsets(tok, pert)
        self.assertEqual(len(oi), len(orig))
        r = E2.align_candidate(pd, oi, oo, pi, po, [o[0] for o in po], c0 - 30, c0, 160)
        self.assertEqual(r["status"], "aligned", r)
        self.assertEqual(r["role"], "id_start")
        self.assertEqual(r["target"], _CharTok.cid("_"))
        self.assertTrue(r["target_changed"])
        self.assertEqual(tok.decode(r["window"]), pert[pd.map_lenient(c0 - 30):cp])
        # a window whose span holds no edit is "not applicable" (perturbation would be a no-op)
        top = orig.index("SCALE = 3")
        r2 = E2.align_candidate(pd, oi, oo, pi, po, [o[0] for o in po], top - 20, top + 2, 160)
        self.assertEqual(r2["status"], "not_applicable")
        self.assertEqual(r2["reason"], "no_edit_in_window")

    def test_trace_perturbation_recomputes_exact_targets(self):
        n_renamed = n_lits = 0
        for seed in (510000, 510001, 510002, 520003):
            text = PE.make_trace_doc(seed)
            blocks = E2.parse_trace_doc(text)
            self.assertIsNotNone(blocks)
            self.assertEqual("\n".join(E2.render_trace_lines(blocks)), text)
            for blk in blocks:
                self.assertEqual(_replay([st["stmt"] for st in blk]), [st["value"] for st in blk])
            pd = E2.perturb_trace_document(text, random.Random(seed))
            self.assertTrue(pd.applicable, pd.reason)
            self.assertEqual(pd.orig, text)
            pb = E2.parse_trace_doc(pd.pert)
            self.assertEqual(len(pb), len(blocks))
            for b_o, b_p in zip(blocks, pb):
                self.assertEqual([st["value"] is None for st in b_o], [st["value"] is None for st in b_p])
                self.assertEqual(_replay([st["stmt"] for st in b_p]), [st["value"] for st in b_p])
            n_renamed += pd.info.get("n_vars_renamed", 0)
            n_lits += pd.info.get("n_literals_shifted", 0)
            kinds = {e[4] for e in pd.edits}
            self.assertIn("val", kinds)
            for e in pd.edits:
                if e[4] == "id":
                    self.assertTrue(pd.orig[e[0]:e[1]].isidentifier() and pd.pert[e[2]:e[3]].isidentifier())
                if e[4] == "num":
                    self.assertTrue(pd.orig[e[0]:e[1]].isdigit() and pd.pert[e[2]:e[3]].isdigit())
            ve = next(e for e in pd.edits if e[4] == "val")
            self.assertEqual(E2.map_target(pd, ve[0], ve[0] + 1)[:2], (ve[2], "val_start"))
        self.assertGreater(n_renamed, 0)
        self.assertGreater(n_lits, 0)

    def test_math_replay_identity_and_exact_recomputed_answers(self):
        pats = [
            (re.compile(r"Compute (\d+) × (\d+)\."), lambda g: int(g[0]) * int(g[1])),
            (re.compile(r"Each \w+ holds (\d+) \w+\. \w+ buys (\d+) \w+ and already has (\d+) \w+\."),
             lambda g: int(g[1]) * int(g[0]) + int(g[2])),
            (re.compile(r"Add (\d+), (\d+) and (\d+)\."), lambda g: int(g[0]) + int(g[1]) + int(g[2])),
            (re.compile(r"What is (\d+)% of (\d+)\?"), lambda g: int(g[1]) * int(g[0]) // 100),
            (re.compile(r"travels at (\d+) km per hour for (\d+) hours and (\d+) minutes"),
             lambda g: int(g[0]) * int(g[1]) + int(g[0]) * int(g[2]) // 60),
        ]
        found_equal_len_digit = False
        for seed in (610000, 610001, 610002, 620005):
            text = PE.make_math_doc(seed)
            pd = E2.math_doc_perturbation(seed, random.Random(seed + 7))
            self.assertEqual(pd.orig, text)
            problems = pd.pert.strip("\n").split("\n\n")
            self.assertEqual(len(problems), 12)
            for pr in problems:
                ans = re.search(r"Answer: (.+)$", pr).group(1)
                m4 = re.search(r"shares (\d+) stickers equally among (\d+) friends", pr)
                m5 = re.search(r"Solve (\d+)([a-z]) \+ (\d+) = (\d+)\.", pr)
                if m4:
                    q, r = divmod(int(m4.group(1)), int(m4.group(2)))
                    self.assertEqual(ans, f"{q} each, {r} left over")
                elif m5:
                    k, var, c, rhs = int(m5.group(1)), m5.group(2), int(m5.group(3)), int(m5.group(4))
                    xa = re.fullmatch(rf"{var} = (\d+)", ans)
                    self.assertIsNotNone(xa, pr)
                    self.assertEqual(k * int(xa.group(1)) + c, rhs)
                else:
                    hits = [(p, f) for p, f in pats if p.search(pr)]
                    self.assertEqual(len(hits), 1, pr)
                    p, f = hits[0]
                    self.assertEqual(int(ans.replace(" km", "")), f(p.search(pr).groups()), pr)
            for e in pd.edits:
                if e[4] == "num" and e[1] - e[0] >= 2 and e[1] - e[0] == e[3] - e[2]:
                    cp, role, _ = E2.map_target(pd, e[0] + 1, e[0] + 2)
                    self.assertEqual((cp, role), (e[2] + 1, "num_digit"))
                    found_equal_len_digit = True
        self.assertTrue(found_equal_len_digit)
        doc = {"id": "math/s610000", "source": "math/s610000", "type": "math", "text": PE.make_math_doc(610000)}
        self.assertTrue(E2.perturb_document(doc, 123).applicable)
        bad = dict(doc, text=doc["text"] + "tampered")
        self.assertEqual(E2.perturb_document(bad, 123).reason, "math_replica_mismatch")
        prose = {"id": "pydoc/x", "source": "pydoc/x", "type": "prose", "text": "Plain prose."}
        self.assertEqual(E2.perturb_document(prose, 1).reason, "prose_not_perturbed")


# ================================================================================================ 2. exact Gram
class TestExactGram(unittest.TestCase):
    def test_factored_gram_matches_explicit_flattened_gradients(self):
        rng = np.random.default_rng(0)
        L, d, m = 3, 6, 4
        Ts = [3, 1, 4, 2, 5]
        U = [[rng.standard_normal((T, d)) for _ in range(L)] for T in Ts]
        A = [[rng.standard_normal((T, m)) for _ in range(L)] for T in Ts]
        g = []
        for i, T in enumerate(Ts):
            parts = []
            for l in range(L):
                Gil = np.zeros((d, m))
                for t in range(T):
                    Gil += np.outer(U[i][l][t], A[i][l][t])
                parts.append(Gil.reshape(-1))
            g.append(np.concatenate(parts))
        Gx = np.stack(g)
        Kx = Gx @ Gx.T
        self.assertLess(_rel(E2.factor_gram_pairwise(U, A), Kx), 1e-5)
        self.assertLess(_rel(E2.factor_gram_materialized(U, A), Kx), 1e-5)
        self.assertLess(_rel(E2.factor_gram_materialized(U, A, n_cols=2), Kx[:, :2]), 1e-5)
        # rank-1 identity for single positions: <g_i, g_j> = sum_l (u_il . u_jl)(a_il . a_jl)
        u, a = rng.standard_normal((5, L, d)), rng.standard_normal((5, L, m))
        g1 = np.stack([np.concatenate([np.outer(u[i, l], a[i, l]).reshape(-1) for l in range(L)]) for i in range(5)])
        self.assertLess(_rel(E2.rank1_gram(u, a), g1 @ g1.T), 1e-5)
        # ... which is NOT the Gram of multi-position gradients (last position only)
        u_last = np.stack([np.stack([U[i][l][-1] for l in range(L)]) for i in range(5)])
        a_last = np.stack([np.stack([A[i][l][-1] for l in range(L)]) for i in range(5)])
        self.assertGreater(_rel(E2.rank1_gram(u_last, a_last), Kx), 1e-2)

    def _explicit_lane_grads(self, m_prof, seqs, pD, geo, layers):
        out = {}
        for i, s in enumerate(seqs):
            mm = copy.deepcopy(m_prof)
            for l in layers:
                mm.model.layers[l].self_attn.o_proj.weight.requires_grad_(True)
                mm.model.layers[l].mlp.down_proj.weight.requires_grad_(True)
            ids = torch.tensor([list(s)], dtype=torch.long)
            lg = mm(ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -1, :]
            loss = -(pD[i:i + 1] * F.log_softmax(lg, dim=-1)).sum()
            loss.backward()
            for l in layers:
                out[(i, l, "attn")] = mm.model.layers[l].self_attn.o_proj.weight.grad[:, geo["q0"]:].reshape(-1).clone()
                out[(i, l, "mlp")] = mm.model.layers[l].mlp.down_proj.weight.grad[:, geo["f0"]:].reshape(-1).clone()
        return out

    def test_lane_gradient_grams_match_autograd_on_toy_quiet_lane(self):
        mR = _toy(dtype=torch.float64, eager=True, seed=7)
        layers = [0, 1, 2]
        m_prof = QGN.build_quiet_lane_model_v2(mR, add_kv=1, add_mlp=8, active_layers=layers,
                                               init_mode="spectrum_matched_random")
        QGN._set_eager_attention(m_prof)
        geo = E2.lane_geometry(m_prof.config, mR.config)
        self.assertEqual((geo["q1"] - geo["q0"], geo["f1"] - geo["f0"]), (16, 8))
        g = torch.Generator().manual_seed(5)
        quiet = lambda *_: None  # noqa: E731
        for lengths, n_cols, tol in (((7, 7, 7, 7), 4, 1e-5), ((5, 7, 6, 7), 3, 1e-4)):
            seqs = [tuple(int(x) for x in torch.randint(4, V, (T,), generator=g)) for T in lengths]
            pD = torch.softmax(torch.randn(len(seqs), V, generator=g, dtype=torch.float64), dim=-1)
            G = E2.lane_gradient_grams(m_prof, seqs, pD, n_cols, layers, geo, pad_id=0, bs=3, mem_gb=1.0, mode="exact",
                                       log=quiet)
            ex = self._explicit_lane_grads(m_prof, seqs, pD, geo, layers)
            for l in layers:
                for b in ("attn", "mlp"):
                    Ge = torch.stack([ex[(i, l, b)] for i in range(len(seqs))]).double()
                    Kx = (Ge @ Ge.T).numpy()
                    self.assertLess(_rel(G["K"][(l, b)], Kx[:, :n_cols]), tol, f"L{l} {b} {lengths}")
                    self.assertLess(_rel(G["SQ"][(l, b)], np.diag(Kx)), tol)
            # single-position (rank-1) Gram: exact only in the LAST layer (nothing after it reads other positions)
            for b in ("attn", "mlp"):
                self.assertLess(_rel(G["KD"][(2, b)], G["K"][(2, b)]), max(tol, 1e-6))
            self.assertGreater(max(_rel(G["KD"][(l, b)], G["K"][(l, b)]) for l in (0, 1) for b in ("attn", "mlp")), 1e-3)
        # layer grouping (memory budget) does not change the result
        G1 = E2.lane_gradient_grams(m_prof, seqs, pD, 3, layers, geo, 0, bs=2, mem_gb=1e-9, mode="exact", log=quiet)
        self.assertEqual(len(G1["groups"]), 3)
        for k in G["K"]:
            self.assertLess(_rel(G1["K"][k], G["K"][k]), 1e-10)
        Gd = E2.lane_gradient_grams(m_prof, seqs, pD, 3, layers, geo, 0, bs=4, mode="direct", log=quiet)
        for k in G["KD"]:
            self.assertLess(_rel(Gd["K"][k], G["KD"][k]), 1e-10)


# ================================================================================================ 3. clustering
def _planted(single_source_a: bool = False):
    rng = np.random.default_rng(0)
    D = 48
    vecs, srcs, gaps, label = [], [], [], []
    for ci, axis in enumerate((0, 1)):
        for k in range(8):
            v = np.zeros(D)
            v[axis] = 1.0
            n = np.zeros(D)
            n[2:22] = rng.standard_normal(20)
            v += 0.3 * n / np.linalg.norm(n)
            vecs.append(v)
            srcs.append("same" if (single_source_a and ci == 0) else f"{'ab'[ci]}{k // 2}")
            gaps.append(2.0)
            label.append(ci)
    for k in range(6):
        v = np.zeros(D)
        v[22 + k] = 1.0
        vecs.append(v)
        srcs.append(f"o{k}")
        gaps.append(4.0 + 0.1 * k)
        label.append(-1)
    X = np.stack(vecs)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return Xn @ Xn.T, srcs, gaps, np.array(label)


def _f1(found: set, truth: set) -> float:
    tp = len(found & truth)
    if tp == 0:
        return 0.0
    p, r = tp / len(found), tp / len(truth)
    return 2 * p * r / (p + r)


class TestClustering(unittest.TestCase):
    KW = dict(n_clusters=2, n_windows=64, topk=3, min_neighbor_cos=0.15, min_cluster_cos=0.15, min_cluster_sources=3,
              min_cluster_size=4, per_source_cap=4)

    def test_planted_clusters_recovered_and_outliers_rejected(self):
        C, srcs, gaps, label = _planted()
        outl = set(np.flatnonzero(label == -1).tolist())
        for method in ("greedy", "spectral"):
            res = E2.coherent_clusters(C, srcs, gaps, method=method, **self.KW)
            self.assertEqual(len(res["clusters"]), 2, method)
            for planted in (0, 1):
                truth = set(np.flatnonzero(label == planted).tolist())
                self.assertEqual(max(_f1(set(c["members"]), truth) for c in res["clusters"]), 1.0, method)
            self.assertEqual(set(res["isolated"]), outl)
            for c in res["clusters"]:
                self.assertFalse(set(c["members"]) & outl)
                self.assertGreaterEqual(c["n_sources"], 3)
                self.assertGreater(c["mean_intra_cos"], 0.7)
            excl = [i for c in res["clusters"] for i in c["members"]]
            chosen, n_iso = E2.select_outlier_gap(res, gaps, 6, excl)
            self.assertEqual(set(chosen), outl)
            self.assertEqual(n_iso, 6)
            self.assertEqual(chosen[0], 21)                  # highest-gap isolated window first
        st = E2.spectrum_stats(C[:16, :16])
        self.assertLess(st["eff_rank"], 4.0)

    def test_single_source_cluster_is_rejected(self):
        C, srcs, gaps, label = _planted(single_source_a=True)
        res = E2.coherent_clusters(C, srcs, gaps, **self.KW)
        self.assertEqual(len(res["clusters"]), 1)
        self.assertEqual(set(res["clusters"][0]["members"]), set(range(8, 16)))
        self.assertTrue(any(r["n_sources"] == 1 for r in res["rejected"]))
        none = E2.coherent_clusters(C, srcs, gaps, **dict(self.KW, min_cluster_sources=99))
        self.assertEqual(none["clusters"], [])
        fb = E2.coherent_clusters(C, srcs, gaps, allow_fallback=True, **dict(self.KW, min_cluster_sources=99, n_windows=5))
        self.assertEqual(len(fb["clusters"]), 1)
        self.assertTrue(fb["clusters"][0]["fallback"])
        self.assertEqual(fb["clusters"][0]["size"], 5)

    def test_layer_profile_band_selection_and_spectrum(self):
        rng = np.random.default_rng(1)
        n, layers = 6, list(range(5))
        G = {"K": {}, "SQ": {}}
        for l in layers:
            if l in (2, 3):
                X = 0.05 * rng.standard_normal((n, 10))
                X[:4, 0] += 1.0
                X[4:, 0] = 0.0                       # non-members orthogonal to the shared direction
            else:
                X = np.eye(n, 10)
            G["K"][(l, "mlp")] = X @ X.T
            G["SQ"][(l, "mlp")] = np.diag(X @ X.T).copy()
        w = {(l, "mlp"): 1.0 for l in layers}
        prof = E2.layer_profile(G, w, [0, 1, 2, 3], layers, ["mlp"])
        shares = {r["layer"]: r["share"] for r in prof}
        self.assertGreater(shares[2] + shares[3], 0.95)
        self.assertEqual(E2.best_band(shares, 2, layers), (2, 3))
        self.assertGreater(prof[2]["mean_pair_cos"], 0.9)
        self.assertLess(abs(prof[0]["mean_pair_cos"]), 1e-12)
        sh = {l: 0.01 for l in range(28)}
        sh.update({l: 0.06 for l in range(9, 21)})
        self.assertEqual(E2.best_band(sh, 12, range(28)), tuple(range(9, 21)))
        self.assertEqual(E2.best_band(sh, 40, range(4)), (0, 1, 2, 3))
        self.assertAlmostEqual(E2.spectrum_stats(np.eye(5))["eff_rank"], 5.0, places=6)
        self.assertAlmostEqual(E2.spectrum_stats(np.ones((5, 5)))["eff_rank"], 1.0, places=6)
        cc = E2.centroid_cosines(G["K"][(2, "mlp")], G["SQ"][(2, "mlp")], [0, 1, 2, 3])
        self.assertTrue((cc[:4] > 0.9).all() and (np.abs(cc[4:]) < 0.5).all())


# ================================================================================================ 4. pipeline
CODE_A = '''def accumulate(values, scale):
    total = 0
    for item in values:
        total += item * scale
    return total


def pick_max(items):
    best = None
    for candidate in items:
        if best is None or candidate > best:
            best = candidate
    return best


def mean_of(numbers):
    count = len(numbers)
    running = 0
    for value in numbers:
        running += value
    return running / count
'''
CODE_B = '''def clamp(value, low, high):
    result = value
    if result < low:
        result = low
    if result > high:
        result = high
    return result


def window_sums(series, size):
    sums = []
    for start in range(len(series) - size + 1):
        chunk = series[start:start + size]
        sums.append(sum(chunk))
    return sums
'''
PROSE_A = ("The library keeps a small catalogue of maps, letters and field notes. Each visitor signs the register, "
           "chooses a reading table near the windows, and returns every volume to the trolley before leaving. On rainy "
           "afternoons the archivist explains how the old harbour was surveyed and why the tide tables were copied by "
           "hand. ") * 2
PROSE_B = ("A careful gardener rotates the beds every spring, keeps notes on which seeds sprouted early, and trades "
           "cuttings with the neighbours across the lane. The orchard needs pruning before the first warm week, and "
           "the old pear tree still gives more fruit than anyone can carry home. ") * 2


def _docs(entries):
    out = []
    for src, typ, text in entries:
        d = {"id": src, "source": src, "type": typ, "text": text}
        if typ == "code":
            d["full_text"] = text
        out.append(d)
    return out


def _split(prefix, texts):
    return [{"id": f"{prefix}#{i}", "source": f"{prefix}_{i}", "text": t} for i, t in enumerate(texts)]


class TestPipelineAndFirewall(unittest.TestCase):
    def test_seed_firewall_and_crosscheck_seeds(self):
        for s in range(90001, 90007):
            with self.assertRaises(E2.SealedSeedError):
                E2.check_seed(s, "sealed")
        for s in (74001, 74002, 70001, 3002, 86101, 87001, 89203):
            with self.assertRaises(E2.SealedSeedError):
                E2.check_seed(s, "other phase")
        for s in E2.HOP2_XCHECK_SEEDS:
            self.assertEqual(E2.check_seed(s), s)
        args = E2.parse_args(["--smoke"])
        fw = E2.seed_firewall(args)
        self.assertTrue(fw["ok"])
        self.assertEqual(fw["sealed_suite_v1"], "CLOSED")
        self.assertTrue(set(fw["seeds_used"].values()).isdisjoint(E2.SEALED_SEEDS))
        with mock.patch.dict(E2.GEN_SEED_BASES, {"trace_mine": 90000}):
            with self.assertRaises(E2.SealedSeedError):
                E2.seed_firewall(args)
        calls = []
        orig = E2.H.make_hop2_sealed

        def rec(n_items, n_pairs=10, n_shot=2, seed=90001, one_hop=False):
            calls.append(seed)
            if seed in E2.SEALED_SEEDS:
                raise AssertionError("sealed seed touched")
            return orig(n_items, n_pairs, n_shot, seed, one_hop)
        with mock.patch.object(E2.H, "make_hop2_sealed", rec):
            items = E2.build_crosscheck_items(4)
        self.assertEqual(calls, [84001, 84002, 84003])
        self.assertEqual(len(items["hop"]["HOP2_10KV_SEALED"]), 4)
        self.assertEqual(len(items["caesar"]), 24)
        with mock.patch.object(E2, "HOP2_XCHECK_SEEDS", (90001, 84002, 84003)):
            with self.assertRaises(E2.SealedSeedError):
                E2.build_crosscheck_items(2)

    def test_cli_flags_and_smoke_overrides(self):
        a = E2.parse_args([])
        for name in ("out_dir", "extra_prose_jsonl", "n_windows", "n_clusters", "gap_min", "gap_max", "gn_steps",
                     "cg_iters", "band", "device", "local_only", "smoke"):
            self.assertTrue(hasattr(a, name), name)
        self.assertEqual((a.gap_min, a.gap_max, a.p_donor_min, a.p_recip_min, a.gap_pert_min), (1.0, 5.0, 0.5, 0.01, 0.75))
        self.assertEqual((a.n_windows, a.n_clusters, a.n_cluster_pool, a.min_neighbor_cos), (64, 2, 512, 0.15))
        self.assertEqual((a.band, a.band_width, a.gram_mode, a.control_clusters), ("auto", 12, "exact", "first"))
        self.assertTrue(a.require_argmax and a.budget_arm and a.save_deltas)
        s = E2.parse_args(["--smoke", "--band", "8-19", "--gap-min", "0.5", "--device", "cpu", "--local-only",
                           "--extra-prose-jsonl", "x.jsonl", "--n-windows", "32", "--no-budget-arm"])
        self.assertEqual((s.n_candidates, s.n_cluster_pool, s.n_clusters, s.n_windows, s.gn_steps), (32, 24, 1, 8, 2))
        self.assertTrue(s.allow_fallback_cluster and s.local_only and not s.budget_arm)
        self.assertEqual((s.gap_min, s.device, s.extra_prose_jsonl), (0.5, "cpu", "x.jsonl"))
        self.assertEqual(E2.parse_band(s.band), tuple(range(8, 20)))
        self.assertIsNone(E2.parse_band("auto"))
        self.assertEqual(E2.parse_layers("all", 28), list(range(28)))
        self.assertEqual(E2.parse_layers("4-6,9,40", 28), [4, 5, 6, 9])

    def test_stage1_band_filter_and_balanced_selection(self):
        ids = list(range(10, 40))
        chunks, sR, sD = [], [], []
        for t, src in (("code", "stdlib/a.py"), ("prose", "pydoc/x"), ("trace", "trace/s1"), ("math", "math/s2")):
            chunks.append({"ids": ids, "source": src, "type": t, "doc_id": src, "doc_off": 0, "j_lo": 15})
            nR, nD = np.full(29, 0.1), np.full(29, 0.1)
            aR, aD = np.array(ids[1:]), np.array(ids[1:])
            nR[15], aR[15] = 2.1, 0                       # valid: gap 2.0, pD .905, pR .122, recipient wrong
            nR[16], aR[16] = 12.0, 0                      # v1-style extreme tail (gap 11.9, pR 6e-6)
            nD[17], nR[17], aR[17] = 1.0, 3.0, 0          # donor not confident (pD .37)
            nR[18] = 2.1                                  # recipient already right
            nR[19], aR[19] = 0.6, 0                       # gap 0.5 < gap_min
            nD[20], nR[20], aR[20] = 0.05, 5.0, 0         # pR = .0067 < .01
            nR[21], aR[21] = 4.6, 0                       # valid edge: gap 4.5, pR .01005
            nD[22], nR[22], aR[22], aD[22] = 0.51, 2.6, 0, 1   # donor argmax wrong
            sR.append({"nll": nR, "argmax": aR})
            sD.append({"nll": nD, "argmax": aD})
        cands = E2.band_candidates(chunks, sR, sD, E2.BandRule())
        self.assertEqual(sorted({c["j"] for c in cands}), [15, 21])
        self.assertEqual(len(cands), 8)
        c = next(x for x in cands if x["j"] == 15)
        self.assertAlmostEqual(c["gap"], 2.0)
        self.assertEqual(c["y"], ids[16])
        self.assertEqual(c["uid"], f"{c['doc_id']}@15")
        relaxed = E2.band_candidates(chunks, sR, sD, E2.BandRule(-1e9, 1e9, 0.0, 0.0, False))
        self.assertEqual(len(relaxed), 4 * 14)
        sel = E2.select_balanced(relaxed, chunks, 8, per_source_cap=2, min_sep=0, dedupe_tail=48, seed=3)
        self.assertEqual(len(sel), 8)
        self.assertEqual({t: sum(1 for x in sel if x["type"] == t) for t in E2.SOURCE_TYPES},
                         {"code": 2, "prose": 2, "trace": 2, "math": 2})
        self.assertEqual(E2.round_robin({"code": list(range(10)), "trace": ["t0", "t1", "t2"], "math": ["m0", "m1"]}, 8),
                         [0, "t0", "m0", 1, "t1", "m1", 2, "t2"])

    def test_kl_match_per_domain(self):
        km = E2.kl_match_per_domain(lambda a: {"code": 0.02 * a * a, "prose": 0.009 * a * a},
                                    {"code": 0.02, "prose": 0.01}, tol=0.10)
        self.assertTrue(km["matched"] and km["reachable"])
        self.assertTrue(all(km["within_tol"].values()))
        self.assertLess(abs(km["alpha"] - 1.026), 0.01)
        self.assertLess(km["max_abs_rel"], 0.06)
        far = E2.kl_match_per_domain(lambda a: {"code": 0.001 * a, "prose": 0.001 * a}, {"code": 0.5, "prose": 0.5})
        self.assertFalse(far["matched"] or far["reachable"])
        self.assertEqual(far["alpha"], 16.0)
        zero = E2.kl_match_per_domain(lambda a: {"code": a}, {"code": 0.0})
        self.assertEqual(zero["reason"], "no_positive_target")

    def test_restrict_lane_to_band_equals_band_only_build(self):
        mR = _toy(seed=21)
        g = torch.Generator().manual_seed(3)
        ret_b = [(torch.randint(4, V, (2, 10), generator=g), torch.ones((2, 10), dtype=torch.long)) for _ in range(2)]
        z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"c": ret_b[:1], "p": ret_b[1:]}, layers=[0, 1, 2],
                                                   max_tokens_per_source=64)
        m_all = QGN.build_quiet_lane_model_v2(mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a, z_mlp_by_layer=z_m,
                                              active_layers=[0, 1, 2])
        m_band = QGN.build_quiet_lane_model_v2(mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a, z_mlp_by_layer=z_m,
                                               active_layers=[1])
        m_r = E2.restrict_lane_to_band(m_all, (1,), mR.config)
        sd_b, sd_r = m_band.state_dict(), m_r.state_dict()
        self.assertEqual(list(sd_b), list(sd_r))
        for k in sd_b:
            self.assertTrue(torch.equal(sd_b[k], sd_r[k]), k)
        ids, am = ret_b[0]
        self.assertLess(float((m_r(ids, attention_mask=am).logits - mR(ids, attention_mask=am).logits).abs().max()), 1e-5)

    def test_end_to_end_toy_pipeline_never_touches_sealed_suite(self):
        tok = _CharTok()
        mR = _toy(seed=11)
        mD = _toy(hidden=48, inter=96, seed=12)
        corpus = {
            "splits": {"code_fit": _split("stdlib/fit", [CODE_A[:260], CODE_B[:260]]),
                       "code_match": _split("stdlib/match", [CODE_A[120:380], CODE_B[120:380]]),
                       "code_test": _split("stdlib/test", [CODE_A[200:460], CODE_B[200:460]]),
                       "prose_fit": _split("prose/fit", [PROSE_A[:240], PROSE_B[:240]]),
                       "prose_match": _split("prose/match", [PROSE_A[100:340], PROSE_B[100:340]]),
                       "prose_test": _split("prose/test", [PROSE_A[200:440], PROSE_B[200:440]])},
            "mine": _docs([("stdlib/toy_a.py", "code", CODE_A), ("pydoc/toy_a", "prose", PROSE_A),
                           ("trace/s510000", "trace", PE.make_trace_doc(510000)),
                           ("math/s610000", "math", PE.make_math_doc(610000))]),
            "held": _docs([("stdlib/toy_b.py", "code", CODE_B), ("pydoc/toy_b", "prose", PROSE_B),
                           ("trace/s520000", "trace", PE.make_trace_doc(520000)),
                           ("math/s620000", "math", PE.make_math_doc(620000))]),
            "manifest": {}}
        stub = lambda mod: {"10KV": 0.0, "Flip": 0.0, "Both": 0.0, "9KV5s": 0.0, "1Hop": 0.0,  # noqa: E731
                            "caesar3": {"exact_acc": 0.0}}

        def _boom(*_a, **_k):
            raise AssertionError("a sealed_suite_v1 builder was called")
        with tempfile.TemporaryDirectory() as d:
            a = E2.parse_args(["--out-dir", d, "--smoke", "--device", "cpu"])
            a.ctx, a.max_tok_per_doc, a.bs, a.gram_bs = 48, 400, 4, 4
            a.gap_min, a.gap_max, a.p_donor_min, a.p_recip_min, a.require_argmax = -1e9, 1e9, 0.0, 0.0, False
            a.p_donor_min_pert, a.gap_pert_min = 0.0, -1e9
            a.n_candidates, a.n_held_candidates, a.n_cluster_pool, a.n_eval_hard = 24, 16, 16, 8
            a.per_source_cap, a.min_sep = 8, 4
            a.n_windows, a.n_clusters, a.min_cluster_size, a.min_cluster_sources, a.topk_neighbors = 4, 1, 2, 1, 2
            a.min_neighbor_cos, a.min_cluster_cos = -1.0, -1.0
            a.add_kv, a.add_mlp, a.band_width = 1, 8, 2
            a.gn_steps, a.cg_iters, a.max_lm_trials, a.diag_probes = 2, 2, 1, 1
            a.n_ret_code = a.n_ret_prose = a.n_match = a.n_kltest = 2
            a.n_held_match, a.min_held_match, a.gram_mem_gb, a.km_tol = 4, 2, 0.5, 0.5
            sealed = {n: _boom for n in ("build_sealed_suite", "build_hop_splits", "build_caesar_split", "build_code_split",
                                         "build_prose_split", "write_sealed_suite", "load_sealed_suite", "open_seal",
                                         "make_hop2_sealed")}
            with mock.patch.multiple(E2.H, **sealed):
                out = E2.run_pipeline(a, tok, mR, mD, corpus, torch.device("cpu"), torch.device("cpu"), xcheck=stub,
                                      log=lambda *_: None)
            self.assertTrue(out["seed_firewall"]["ok"])
            for tag in ("STOCK", "PE2-CLUSTER-0", "PE2-OUTLIER-GAP", "PE2-SHUF-TEACHER", "PE2-RAND-WINDOWS"):
                self.assertIn(tag, out["results"])
                self.assertNotIn("error", out["results"][tag], out["results"][tag].get("traceback"))
                self.assertIn("hard_surv", out["results"][tag])
                self.assertIn("retention_budget", out["results"][tag])
            self.assertTrue(out["results"]["PE2-CLUSTER-0"]["verify"]["all_pass"], out["results"]["PE2-CLUSTER-0"]["verify"])
            for tag in ("PE2-OUTLIER-GAP", "PE2-SHUF-TEACHER", "PE2-RAND-WINDOWS"):
                self.assertIn("km", out["results"][tag])
                self.assertEqual(out["results"][tag]["control_of"], "PE2-CLUSTER-0")
            s2 = out["stage2"]["mine"]["by_domain"]
            self.assertFalse(s2["prose"]["perturbation_applicable"])
            self.assertEqual(s2["prose"]["n_applicable"], 0)
            for t in ("code", "trace", "math"):
                self.assertTrue(s2[t]["perturbation_applicable"])
                self.assertGreater(s2[t]["n_applicable"], 0, t)
                self.assertEqual(s2[t]["survival_rate"], 1.0)        # relaxed survival rule in this wiring test
            self.assertEqual(out["stage3"]["gram"]["mode"], "exact")
            for f in ("phaseE2_results.json", "phaseE2_clusters.json", "phaseE2_windows.json", "phaseE2_gram.npz"):
                self.assertTrue(os.path.isfile(os.path.join(d, f)), f)
            with open(os.path.join(d, "phaseE2_clusters.json")) as fh:
                cj = json.load(fh)
            cl = cj["stage3"]["clusters"][0]
            self.assertEqual(len(cl["band_layers"]), 2)
            self.assertEqual(len(cl["layer_profile"]), 3)
            self.assertIn("PE2-CLUSTER-0", cj["arms"])
            self.assertIn("outlier_gap", cj["controls"]["C0"])
            with open(os.path.join(d, "phaseE2_results.json")) as fh:
                self.assertIn("PE2-RAND-WINDOWS", json.load(fh)["results"])
            blob = torch.load(os.path.join(d, "deltas", "PE2-CLUSTER-0.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(blob["alpha"], 1.0)
            self.assertTrue(all(k.startswith("L") for k in blob["fp32_deltas"]))
            self.assertTrue(os.path.isfile(os.path.join(d, "deltas", "PE2-SHUF-TEACHER.pt")))


if __name__ == "__main__":
    unittest.main()
