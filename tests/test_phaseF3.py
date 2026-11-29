#!/usr/bin/env python3
"""CPU unit tests for experiments/phaseF3_nontwin_4b.py — toy Qwen3 models, synthetic data, ZERO network.

Covers:
  1. Seed policy (sealed 90001..90006 and earlier discovery seeds rejected) and the tokenizer-compat assertion.
  2. Answer-span batching (left padding, last-|S_n| positions, weights 1/(N|S_n|)) and teacher-forced span targets
     (dense, renormalised top-k, recipient-smoothed LABEL-ONLY) against a plain full forward.
  3. AnswerSpanKLProblem: loss / exact gradient and exact J^T F J products against a full-logit autograd reference,
     GGN symmetry + PSD + JVP/VJP adjoint (with retention), position chunking invariance, top-k == dense-renormalised,
     and exact parity with the native QuietLaneProblem `donor_logit_kl` objective on single last-token spans.
  4. run_gn_v2 is a faithful mirror of QGN.compile_quiet_lane_gn_v2 (identical history / deltas) and fits the span
     objective (>= 2 accepted steps, lower task KL, exact alpha=1 fold, torch.save round trip).
  5. Recipient-only band scoring, per-domain KL matching, stats, JSON persistence, derangement / calibration filter,
     the in-repo variable-tracking generator, GSM8K / SVAMP parsing + answer extraction, greedy-generation cutting,
     CLI defaults, and verify_promoted_model on a toy deployment (stock class, bit-exact base, 0-bit rollback).
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from experiments import phaseF3_nontwin_4b as F3  # noqa: E402

V = 96


def _toy(hidden=32, inter=64, layers=4, n_h=4, n_kv=2, hd=8, vocab=V, seed=101) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=n_h, num_key_value_heads=n_kv, head_dim=hd, max_position_embeddings=128)
    m = Qwen3ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _rand_batches(B=2, T=8, n=2, seed=303, left_pad=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ids = torch.randint(4, V, (B, T), generator=g)
        am = torch.ones((B, T), dtype=torch.long)
        if left_pad:
            am[0, :2] = 0
            ids[0, :2] = 0
        else:
            am[1, -2:] = 0
            ids[1, -2:] = 0
        out.append((ids, am))
    return out


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max()) / max(float(a.abs().max()), float(b.abs().max()), 1e-12)


def _perturb(prob, seed=5, scale=0.15):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in prob.params:
            p.copy_(torch.randn(p.shape, generator=gen) * scale)


class _FakeTok:
    """Duck-typed tokenizer for the compatibility assertion."""

    def __init__(self, vocab, specials, eos=1, pad=0, bos=None, unk=None):
        self._vocab = dict(vocab)
        self.eos_token_id, self.pad_token_id, self.bos_token_id, self.unk_token_id = eos, pad, bos, unk
        self.all_special_tokens = list(specials)
        self.all_special_ids = [self._vocab[t] for t in specials]

    def __len__(self):
        return len(self._vocab)

    def get_vocab(self):
        return dict(self._vocab)


class _CallTok:
    """Minimal tokenizer for verify_quiet_lane_deployment (ids inside the toy vocab; save_pretrained is a no-op)."""

    def __init__(self, vocab=V):
        self.vocab = vocab

    def __call__(self, text, return_tensors=None, **_kw):
        ids = [4 + (ord(c) % (self.vocab - 4)) for c in text][:24]
        return {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


class _GenTok:
    """Tokenizer stub for greedy_generate: even ids decode to a newline."""
    pad_token_id, eos_token_id, unk_token_id = 0, 1, None

    def decode(self, ids, skip_special_tokens=False):
        return "".join("\n" if int(t) % 2 == 0 else "a" for t in ids)


# ================================================================================================ policy / compat
class TestSeedPolicyAndTokenizerCompat(unittest.TestCase):
    def test_sealed_and_prior_seeds_rejected(self):
        for s in range(90001, 90007):
            with self.assertRaises(F3.SealedSeedError):
                F3.check_seed(s)
        for s in (74001, 74002, 84001, 86101, 88001, 89101, 89203):
            with self.assertRaises(F3.SealedSeedError):
                F3.check_seed(s)
        fresh = list(F3.F3A_SEEDS.values()) + [F3.F3B_CAL_SEED, F3.F3B_DEV_SEED, F3.F3C_SPLIT_SEED, F3.SHUF_SEED]
        self.assertEqual(len(set(fresh)), len(fresh))
        for s in fresh:
            self.assertEqual(F3.check_seed(s), s)
        ev = [F3.f3b_eval_seed(L) for L in (512, 768, 1024, 2048, 4096)]
        self.assertEqual(len(set(ev)), len(ev))
        self.assertTrue(set(ev).isdisjoint(fresh))
        with self.assertRaises(F3.SealedSeedError):
            F3.make_vartrack_items(1, 90003, 400)

    def test_tokenizer_compat_assertion(self):
        vocab = {f"t{i}": i for i in range(10)}
        specials = ["t0", "t1"]
        rep = F3.assert_tokenizer_compat(_FakeTok(vocab, specials), _FakeTok(vocab, specials),
                                         SimpleNamespace(vocab_size=16), SimpleNamespace(vocab_size=16), name="d")
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["vocab_identical"])
        with self.assertRaises(F3.TokenizerMismatch):          # different eos id
            F3.assert_tokenizer_compat(_FakeTok(vocab, specials), _FakeTok(vocab, specials, eos=2))
        bigger = dict(vocab, t10=10)
        with self.assertRaises(F3.TokenizerMismatch):          # different len
            F3.assert_tokenizer_compat(_FakeTok(vocab, specials), _FakeTok(bigger, specials))
        swapped = dict(vocab, t5=6, t6=5)
        with self.assertRaises(F3.TokenizerMismatch):          # same size, different token -> id semantics
            F3.assert_tokenizer_compat(_FakeTok(vocab, specials), _FakeTok(swapped, specials))
        with self.assertRaises(F3.TokenizerMismatch):          # different special tokens
            F3.assert_tokenizer_compat(_FakeTok(vocab, specials), _FakeTok(vocab, ["t0", "t2"]))
        with self.assertRaises(F3.TokenizerMismatch):          # model vocab_size differs
            F3.assert_tokenizer_compat(_FakeTok(vocab, specials), _FakeTok(vocab, specials),
                                       SimpleNamespace(vocab_size=16), SimpleNamespace(vocab_size=32))


# ================================================================================================ span data
class TestSpanData(unittest.TestCase):
    def test_left_padding_positions_and_weights(self):
        prompts = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]
        answers = [[20], [21, 22, 23], [24, 25]]
        targets = [F3.SpanTargets(p=torch.full((len(a), V), 1.0 / V)) for a in answers]
        sbs = F3.build_span_batches(prompts, answers, targets, pad_id=0, bs=2, sort_by_len=False)
        self.assertEqual(len(sbs), 2)
        sb = sbs[0]
        self.assertEqual(sb.input_ids.tolist(), [[0, 5, 6, 7], [8, 9, 21, 22]])
        self.assertEqual(sb.attention_mask.tolist(), [[0, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(sb.pos_b.tolist(), [0, 1, 1, 1])
        self.assertEqual(sb.pos_t.tolist(), [3, 1, 2, 3])
        self.assertEqual(sb.item_index, [0, 1])
        self.assertAlmostEqual(float(sb.weight[0]), 1.0 / 3, places=6)
        self.assertAlmostEqual(float(sb.weight[1]), 1.0 / 9, places=6)
        self.assertAlmostEqual(sum(float(b.weight.sum()) for b in sbs), 1.0, places=6)
        self.assertEqual(tuple(sb.tgt_p.shape), (4, V))
        with self.assertRaises(ValueError):                    # mixed dense / top-k
            F3.build_span_batches(prompts, answers, targets[:2] + [F3.SpanTargets(
                p=torch.ones(2, 4) / 4, idx=torch.zeros(2, 4, dtype=torch.long))], 0, 2)
        with self.assertRaises(ValueError):                    # wrong number of target rows
            F3.build_span_batches(prompts, [[20], [21], [24, 25]], targets, 0, 2)

    def test_span_distributions_match_full_forward(self):
        donor = _toy(hidden=48, inter=96, layers=3, n_h=6, n_kv=2, seed=202)   # non-twin geometry, same vocab
        prompts = [[5, 6, 7, 8], [9, 10], [11, 12, 13]]
        answers = [[20, 21], [22], [23, 24, 25]]
        T, st = F3.span_distributions(donor, prompts, answers, pad_id=0, bs=2, chunk_elems=2 * V)
        self.assertEqual(st["n_positions"], 6)
        for i, (p, a) in enumerate(zip(prompts, answers)):
            with torch.no_grad():
                lg = donor(torch.tensor([p + a[:-1]])).logits[0].float()
            ref = torch.softmax(lg[len(p) - 1:len(p) - 1 + len(a)], -1)
            self.assertLess(float((T[i].p - ref).abs().max()), 1e-5)
            self.assertIsNone(T[i].idx)
        Tk, stk = F3.span_distributions(donor, prompts, answers, pad_id=0, bs=3, topk=8)
        for i in range(3):
            self.assertEqual(tuple(Tk[i].idx.shape), (len(answers[i]), 8))
            self.assertTrue(torch.allclose(Tk[i].p.sum(-1), torch.ones(len(answers[i])), atol=1e-5))
            top = torch.topk(T[i].p, 8, dim=-1)
            self.assertTrue(torch.allclose(Tk[i].p, top.values / top.values.sum(-1, keepdim=True), atol=1e-5))
        self.assertLessEqual(stk["captured_mass_mean"], 1.0 + 1e-6)
        self.assertGreater(stk["captured_mass_min"], 0.0)
        eps = 0.1
        TL, stl = F3.span_distributions(donor, prompts, answers, pad_id=0, bs=2, label_eps=eps)
        for i, a in enumerate(answers):
            self.assertTrue(torch.allclose(TL[i].p.sum(-1), torch.ones(len(a)), atol=1e-5))
            expect = eps * T[i].p
            expect[torch.arange(len(a)), torch.tensor(a)] += 1.0 - eps
            self.assertLess(float((TL[i].p - expect).abs().max()), 1e-5)
            self.assertTrue(bool((TL[i].p[torch.arange(len(a)), torch.tensor(a)] >= 1.0 - eps).all()))

    def test_derangement_and_calibration_filter(self):
        for n in (2, 3, 10, 64):
            perm = F3.derangement(n, 79001)
            self.assertEqual(sorted(perm), list(range(n)))
            self.assertTrue(all(perm[i] != i for i in range(n)))
            self.assertEqual(perm, F3.derangement(n, 79001))
        with self.assertRaises(ValueError):
            F3.derangement(1, 0)
        d, s = [1, 1, 0, 1, 1, 0], [0, 1, 0, 0, 1, 1]
        self.assertEqual(F3.filter_mask("donor_right_stock_wrong", d, s).tolist(), [1, 0, 0, 1, 0, 0])
        self.assertEqual(F3.filter_mask("donor_right", d, s).tolist(), [1, 1, 0, 1, 1, 0])
        self.assertEqual(F3.filter_mask("none", d, s).tolist(), [1] * 6)
        args = SimpleNamespace(cal_filter="donor_right_stock_wrong", min_cal=2, smoke=False)
        sel, info = F3.select_cal(args, d, s, 2)
        self.assertEqual(sel, [0, 3])
        sel, info = F3.select_cal(args, d, s, 5)
        self.assertEqual(sel, [0, 3])
        self.assertEqual(info["shortfall"], 3)
        sel, info = F3.select_cal(SimpleNamespace(cal_filter="donor_right_stock_wrong", min_cal=3, smoke=False), d, s, 5)
        self.assertIsNone(sel)
        self.assertIn("reason", info)
        sel, info = F3.select_cal(SimpleNamespace(cal_filter="donor_right_stock_wrong", min_cal=3, smoke=True), d, s, 5)
        self.assertEqual(sel, [0, 1, 2, 3, 4])
        self.assertTrue(info["filter_relaxed_for_smoke"])


# ================================================================================================ the span objective
class TestAnswerSpanProblem(unittest.TestCase):
    def setUp(self):
        self.mR = _toy(seed=101)
        self.mD = _toy(hidden=48, inter=96, layers=5, n_h=6, n_kv=2, seed=202)
        self.ret_b = _rand_batches(seed=303)
        z_a, z_m = QGN.collect_masked_layer_inputs(self.mR, {"code": self.ret_b[:1], "prose": self.ret_b[1:]},
                                                   layers=[0, 1, 2, 3], max_tokens_per_source=64)
        self.m_exp = QGN.build_quiet_lane_model_v2(self.mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a,
                                                   z_mlp_by_layer=z_m, active_layers=[0, 1, 2, 3],
                                                   init_mode="masked_svd", split_gate_up_subspace=True)
        g = random.Random(7)
        self.prompts = [[g.randrange(4, V) for _ in range(g.randint(3, 6))] for _ in range(5)]
        self.answers = [[g.randrange(4, V) for _ in range(g.randint(1, 3))] for _ in range(5)]
        self.T, _ = F3.span_distributions(self.mD, self.prompts, self.answers, pad_id=0, bs=2)
        self.sbs = F3.build_span_batches(self.prompts, self.answers, self.T, pad_id=0, bs=2)
        self.gbs = RO.prepare_retention_group_batches(self.mR, self.ret_b, group_names=["code", "prose"])

    def _cfg(self, **kw):
        base = dict(active_layers=(0, 1, 2), edit_head_lane=True, edit_mlp_lane=True, objective="none",
                    retention_mode="forward_kl", lam_ret=2.0, gamma_ridge=0.0)
        base.update(kw)
        return QGN.QuietLaneGNConfig(**base)

    @staticmethod
    def _ref_task_and_grad(prob):
        tot = torch.zeros(())
        for sb in prob.span_batches:
            lg = prob.mc(sb.input_ids, attention_mask=sb.attention_mask, use_cache=False).logits[sb.pos_b, sb.pos_t]
            lp = F.log_softmax(lg.float(), -1)
            q = sb.tgt_p
            tot = tot + (sb.weight * (torch.special.xlogy(q, q) - q * lp).sum(-1)).sum()
        grads = torch.autograd.grad(tot, prob.params, allow_unused=True)
        return float(tot), [torch.zeros_like(p) if gr is None else gr for p, gr in zip(prob.params, grads)]

    @staticmethod
    def _ref_ggn(prob, idxs, v):
        for p in prob.params:
            p.grad = None
        for sb in prob.span_batches:
            prim, tang = prob.exact_jvp_logits(sb.input_ids, sb.attention_mask, idxs, v, slice_mode="full")
            z, dz = prim[sb.pos_b, sb.pos_t], tang[sb.pos_b, sb.pos_t]
            with torch.no_grad():
                c = RO.softmax_fisher_vp(torch.softmax(z, -1), dz) * sb.weight[:, None]
            lg = prob.mc(sb.input_ids, attention_mask=sb.attention_mask, use_cache=False).logits[sb.pos_b, sb.pos_t]
            (c * lg.float()).sum().backward()
        return [prob.params[i].grad.detach().clone() if prob.params[i].grad is not None
                else torch.zeros_like(prob.params[i]) for i in idxs]

    def test_loss_gradient_and_ggn_match_full_logit_reference(self):
        prob = F3.AnswerSpanKLProblem(self.m_exp, self.mR, self.sbs, [], self._cfg())
        _perturb(prob)
        self.assertAlmostEqual(prob.span_weight_sum, 1.0, places=5)
        total, task, ret, reg, g_list, diag = prob.eval_loss_and_grad(need_grad=True)
        ref_val, ref_g = self._ref_task_and_grad(prob)
        self.assertGreater(task, 0.0)
        self.assertAlmostEqual(task, ref_val, delta=1e-5 * max(1.0, abs(ref_val)))
        self.assertAlmostEqual(total, task, delta=1e-6)
        self.assertIn("span_task", diag)
        for name, a, b in zip(prob.block_names, g_list, ref_g):
            self.assertLess(_rel(a, b), 1e-4, name)
        self.assertGreater(sum(float(g.abs().sum()) for g in g_list), 0.0)
        idxs = prob.active_indices("all")
        gen = torch.Generator().manual_seed(11)
        v = [torch.randn(prob.params[i].shape, generator=gen) for i in idxs]
        hv = prob.exact_ggn_vp(idxs, v, include_ridge=False)
        hv_ref = self._ref_ggn(prob, idxs, v)
        for name, a, b in zip(prob.block_names, hv, hv_ref):
            self.assertLess(_rel(a, b), 1e-4, name)
        u = [torch.randn(prob.params[i].shape, generator=gen) for i in idxs]
        hu = prob.exact_ggn_vp(idxs, u, include_ridge=False)
        uhv, vhu = QGN._dot_list(u, hv), QGN._dot_list(v, hu)
        self.assertLess(abs(uhv - vhu) / max(abs(uhv), abs(vhu), 1e-12), 1e-4)
        self.assertGreater(QGN._dot_list(v, hv), 0.0)
        # folded (FP32) loss == solver loss at the same deltas
        folded = prob.materialize_folded_model(dtype=torch.float32)
        fl, ft, fr = prob.eval_folded_loss(folded)
        self.assertAlmostEqual(ft, task, delta=1e-4 * max(1.0, abs(task)))

    def test_symmetry_adjoint_with_retention_and_chunk_invariance(self):
        cfg = self._cfg(gamma_ridge=0.05, lam_ret=3.0)
        prob = F3.AnswerSpanKLProblem(self.m_exp, self.mR, self.sbs, self.gbs, cfg)
        _perturb(prob, seed=9)
        rep = QGN.verify_jvp_vjp_and_symmetry(prob, seed=777)
        self.assertLess(rep["ggn_symmetry_rel_err"], 1e-4, rep)
        self.assertLess(rep["jvp_vjp_adjoint_rel_err"], 1e-4, rep)
        self.assertGreater(rep["vHv"], 0.0, rep)
        outs = []
        for chunk in (V, 3 * V, 1 << 24):
            p2 = F3.AnswerSpanKLProblem(self.m_exp, self.mR, self.sbs, self.gbs, cfg, chunk_elems=chunk)
            _perturb(p2, seed=9)
            tot, task, _, _, g_list, _ = p2.eval_loss_and_grad(need_grad=True)
            idxs = p2.active_indices("all")
            gen = torch.Generator().manual_seed(3)
            v = [torch.randn(p2.params[i].shape, generator=gen) for i in idxs]
            outs.append((tot, g_list, p2.exact_ggn_vp(idxs, v)))
        for tot, g_list, hv in outs[:-1]:
            self.assertAlmostEqual(tot, outs[-1][0], delta=1e-6 * max(1.0, abs(tot)))
            for a, b in zip(g_list + hv, outs[-1][1] + outs[-1][2]):
                self.assertLess(_rel(a, b), 1e-5)

    def test_topk_targets_equal_dense_renormalised_targets(self):
        k = 6
        Tk = []
        Td = []
        for t in self.T:
            top = torch.topk(t.p, k, dim=-1)
            vals = top.values / top.values.sum(-1, keepdim=True)
            Tk.append(F3.SpanTargets(p=vals, idx=top.indices))
            Td.append(F3.SpanTargets(p=torch.zeros_like(t.p).scatter(-1, top.indices, vals)))
        res = []
        for T in (Tk, Td):
            sbs = F3.build_span_batches(self.prompts, self.answers, T, pad_id=0, bs=2)
            prob = F3.AnswerSpanKLProblem(self.m_exp, self.mR, sbs, [], self._cfg())
            _perturb(prob, seed=13)
            _, task, _, _, g_list, _ = prob.eval_loss_and_grad(need_grad=True)
            res.append((task, g_list))
        self.assertAlmostEqual(res[0][0], res[1][0], delta=1e-5 * max(1.0, abs(res[1][0])))
        for a, b in zip(res[0][1], res[1][1]):
            self.assertLess(_rel(a, b), 1e-4)

    def test_parity_with_native_donor_logit_kl_on_last_token_spans(self):
        att_b = _rand_batches(seed=404, left_pad=True)
        N = sum(int(ids.shape[0]) for ids, _ in att_b)
        sbs = []
        for ids, am in att_b:
            with torch.no_grad():
                pD = torch.softmax(self.mD(ids, attention_mask=am, use_cache=False).logits[:, -1, :].float(), -1)
            B, T = ids.shape
            sbs.append(F3.SpanBatch(input_ids=ids, attention_mask=am, pos_b=torch.arange(B),
                                    pos_t=torch.full((B,), T - 1, dtype=torch.long),
                                    weight=torch.full((B,), 1.0 / N), tgt_p=pD))
        cfg = QGN.QuietLaneGNConfig(active_layers=(0, 1), objective="donor_logit_kl", retention_mode="forward_kl",
                                    lam_ret=2.0, gamma_ridge=0.05)
        native = QGN.QuietLaneProblem(self.m_exp, self.mR, self.mD, [], self.gbs, [(1, 0)], cfg, logit_batches=att_b)
        mine = F3.AnswerSpanKLProblem(self.m_exp, self.mR, sbs, self.gbs, cfg)
        self.assertEqual(native.block_names, mine.block_names)
        _perturb(native, seed=21)
        _perturb(mine, seed=21)
        tn, kn, rn, _, gl_n, _ = native.eval_loss_and_grad(need_grad=True)
        tm, km, rm, _, gl_m, _ = mine.eval_loss_and_grad(need_grad=True)
        self.assertAlmostEqual(kn, km, delta=1e-5 * max(1.0, abs(kn)))
        self.assertAlmostEqual(rn, rm, delta=1e-6 * max(1.0, abs(rn)))
        self.assertAlmostEqual(tn, tm, delta=1e-5 * max(1.0, abs(tn)))
        for a, b in zip(gl_n, gl_m):
            self.assertLess(_rel(a, b), 1e-4)
        idxs = native.active_indices("all")
        gen = torch.Generator().manual_seed(17)
        v = [torch.randn(native.params[i].shape, generator=gen) for i in idxs]
        for a, b in zip(native.exact_ggn_vp(idxs, v), mine.exact_ggn_vp(idxs, v)):
            self.assertLess(_rel(a, b), 1e-4)
        fn = native.eval_folded_loss(native.materialize_folded_model(dtype=torch.float32))
        fm = mine.eval_folded_loss(mine.materialize_folded_model(dtype=torch.float32))
        self.assertAlmostEqual(fn[0], fm[0], delta=1e-5 * max(1.0, abs(fn[0])))

    def test_run_gn_v2_mirrors_compile_quiet_lane_gn_v2(self):
        att_b = _rand_batches(seed=404, left_pad=True)
        cfg = QGN.QuietLaneGNConfig(active_layers=(0, 1), objective="donor_logit_kl", retention_mode="forward_kl",
                                    schedule="alternating", gn_steps=3, max_cg_iters=6, gamma_ridge=0.05,
                                    tau_init=0.10, lam_ret=2.0, check_folded_bf16=True, bf16_dtype=torch.float32)
        ref = QGN.compile_quiet_lane_gn_v2(self.m_exp, self.mR, self.mD, [], self.gbs, [(1, 0)], cfg,
                                           logit_batches=att_b, log=lambda _: None)
        prob = QGN.QuietLaneProblem(self.m_exp, self.mR, self.mD, [], self.gbs, [(1, 0)], cfg, logit_batches=att_b)
        mine = F3.run_gn_v2(prob, cfg, log=lambda _: None)
        self.assertEqual([h["accepted"] for h in ref.history], [h["accepted"] for h in mine.history])
        self.assertEqual([h["subset"] for h in ref.history], [h["subset"] for h in mine.history])
        self.assertEqual(ref.total_matvecs, mine.total_matvecs)
        self.assertEqual(sorted(ref.fp32_deltas), sorted(mine.fp32_deltas))
        for k in ref.fp32_deltas:
            self.assertTrue(torch.allclose(ref.fp32_deltas[k], mine.fp32_deltas[k], rtol=1e-5, atol=1e-7), k)
        self.assertEqual(mine.config["objective"], "donor_logit_kl")

    def test_answer_span_gn_fits_and_folds_exactly(self):
        cfg = self._cfg(active_layers=(1, 2), schedule="alternating", gn_steps=4, max_cg_iters=8, gamma_ridge=0.05,
                        tau_init=0.10, check_folded_bf16=True, bf16_dtype=torch.float32)
        prob = F3.AnswerSpanKLProblem(self.m_exp, self.mR, self.sbs, self.gbs, cfg)
        task_before = prob.span_task_value()
        res = F3.run_gn_v2(prob, cfg, log=lambda _: None, tag="toy")
        self.assertGreaterEqual(sum(1 for h in res.history if h["accepted"]), 2, res.history)
        self.assertEqual(res.config["objective"], "answer_span_kl")
        self.assertLess(prob.span_task_value(res.model), task_before)
        m1 = QGN.fold_scaled_deltas(self.m_exp, res.fp32_deltas, 1.0)
        for (k, a), b in zip(res.model.state_dict().items(), m1.state_dict().values()):
            self.assertTrue(torch.equal(a, b), k)
        m0 = QGN.fold_scaled_deltas(self.m_exp, res.fp32_deltas, 0.0)
        for a, b in zip(self.m_exp.state_dict().values(), m0.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        summ = F3.summarize_compile(res, prob.n_span_positions, torch.device("cpu"))
        self.assertEqual(summ["n_span_positions"], sum(len(a) for a in self.answers))
        self.assertEqual(summ["n_params"], sum(v.numel() for v in res.fp32_deltas.values()))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "arm.pt")
            torch.save({"deltas": res.fp32_deltas, "meta": F3._jsonable({"x": np.float32(1.5), "cfg": res.config})},
                       path)
            back = torch.load(path, map_location="cpu")
            for k, t in res.fp32_deltas.items():
                self.assertTrue(torch.equal(back["deltas"][k], t))
            self.assertEqual(back["meta"]["x"], 1.5)
            v = F3.verify_promoted_model(res.model, self.mR, _CallTok(), os.path.join(d, "ck"), keep=False)
            self.assertFalse(os.path.exists(os.path.join(d, "ck")))
        self.assertTrue(v["base_weights_100pct_bit_identical"], v)
        self.assertEqual(v["slice_rollback_max_bit_diff"], 0, v)
        self.assertEqual(v["slice_rollback_max_logit_diff"], 0.0, v)
        self.assertEqual(v["reload_max_logit_diff"], 0.0, v)
        self.assertTrue(v["all_pass"], v)
        self.assertTrue(v["reload_is_stock_qwen3"], v)
        self.assertFalse(v["config_has_auto_map"], v)
        self.assertTrue(v["all_pass_extended"], v)

    def test_recipient_only_band_scoring(self):
        cfg = self._cfg(gamma_ridge=0.05, max_cg_iters=6, n_diag_probes=2)
        rec = F3.score_bands(self.m_exp, self.mR, self.sbs, self.gbs, cfg, width=2, mode="diag", log=lambda _: None)
        self.assertEqual(len(rec["band"]), 2)
        self.assertEqual(rec["band"][1], rec["band"][0] + 1)
        self.assertEqual(set(rec["window_scores_diag"]), {"0-1", "1-2", "2-3"})
        self.assertTrue(all(v >= 0.0 for v in rec["per_layer_diag"].values()))
        self.assertGreater(sum(rec["per_layer_diag"].values()), 0.0)
        for key, sc in rec["window_scores_diag"].items():
            lo, hi = (int(x) for x in key.split("-"))
            self.assertAlmostEqual(sc, sum(rec["per_layer_diag"][l] for l in range(lo, hi + 1)), places=9)
        rec_cg = F3.score_bands(self.m_exp, self.mR, self.sbs, self.gbs, cfg, width=2, mode="cg", starts=[0, 2],
                                log=lambda _: None)
        self.assertEqual(set(rec_cg["window_scores_cg"]), {"0-1", "2-3"})
        self.assertTrue(all(v > 0.0 for v in rec_cg["window_scores_cg"].values()))
        self.assertIn(tuple(rec_cg["band"]), ((0, 1), (2, 3)))

    def test_greedy_generate_cutting(self):
        tok = _GenTok()
        prompts = [[5, 6, 7], [8, 9], [10, 11, 12, 13, 14]]
        out = F3.greedy_generate(self.mR, tok, prompts, max_new_tokens=3, bs=2, stop_ids=[])
        self.assertEqual(len(out), 3)
        for o in out:
            self.assertTrue(1 <= len(o["ids"]) <= 3)
            self.assertFalse(o["terminated"])
        out = F3.greedy_generate(self.mR, tok, prompts, max_new_tokens=3, bs=2, stop_ids=list(range(V)))
        for o in out:
            self.assertEqual(len(o["ids"]), 1)
            self.assertTrue(o["terminated"])
        out = F3.greedy_generate(self.mR, tok, prompts, max_new_tokens=4, bs=3, stop_ids=[], stop_on_newline=True)
        for o in out:
            self.assertTrue(all(t % 2 == 1 for t in o["ids"][:-1]))
            if o["terminated"]:
                self.assertEqual(o["ids"][-1] % 2, 0)


# ================================================================================================ pure helpers
class TestHelpers(unittest.TestCase):
    def test_best_window(self):
        band, scores = F3.best_window({0: 1.0, 1: 0.0, 2: 0.0, 3: 1.0}, 2, 4)
        self.assertEqual(band, (0, 1))                          # tie -> earliest start
        self.assertEqual(scores, {"0-1": 1.0, "1-2": 0.0, "2-3": 1.0})
        band, _ = F3.best_window({0: 1.0, 1: 0.0, 2: 0.0, 3: 1.0}, 2, 4, starts=[1, 2])
        self.assertEqual(band, (2, 3))
        band, _ = F3.best_window({l: float(l == 20) for l in range(28)}, 12, 28, starts=[8, 14])
        self.assertEqual(band, tuple(range(14, 26)))
        with self.assertRaises(ValueError):
            F3.best_window({}, 12, 8)
        self.assertEqual(F3.parse_band("8-19"), tuple(range(8, 20)))

    def test_kl_match_per_domain(self):
        def meas(a):
            return {"code": 0.01 * a * a, "prose": 0.004 * a * a}
        km = F3.kl_match_alpha_per_domain(meas, {"code": 0.0049, "prose": 0.00196}, tol=0.10)
        self.assertTrue(km["all_domains_within_tol"])
        self.assertLess(abs(km["alpha"] - 0.7), 0.05)
        km2 = F3.kl_match_alpha_per_domain(meas, {"code": 0.0049, "prose": 0.004}, tol=0.10)
        self.assertTrue(km2["matched_binding_domain"])
        self.assertFalse(km2["all_domains_within_tol"])
        self.assertLess(km2["rel_err_by_domain"]["prose"], -0.4)
        km3 = F3.kl_match_alpha_per_domain(lambda a: {"code": 0.001 * a, "prose": 0.001 * a},
                                           {"code": 0.02, "prose": 0.02}, tol=0.10, alpha_max=4.0)
        self.assertFalse(km3["matched_binding_domain"])
        self.assertEqual(km3["alpha"], 4.0)
        self.assertEqual(km3["reason"], "unreachable_below_target")
        km4 = F3.kl_match_alpha_per_domain(meas, {"code": 0.04, "prose": 0.016}, tol=0.05)
        self.assertTrue(km4["all_domains_within_tol"])
        self.assertGreater(km4["alpha"], 1.0)

    def test_stats_and_persistence(self):
        srec = {"rows": {"A": {"items": {"m": "1101"}}, "B": {"items": {"m": "0100"}}}}
        c = F3.compare_rows(srec, "A", "B", ["m", "missing"], n_boot=200)
        self.assertAlmostEqual(c["m"]["diff"], 0.5)
        self.assertEqual(c["m"]["mcnemar"]["n10"], 2)
        self.assertNotIn("missing", c)
        a = np.array([1, 0, 1, 1, 0], bool)
        self.assertTrue(np.array_equal(F3.unbits(F3.bits(a)), a))
        obj = {"a": np.float32(1.5), "b": np.int64(3), "c": np.array([True, False]), "d": torch.tensor([1.0, 2.0]),
               "e": float("nan"), "f": torch.float32, "g": (1, 2), 3: {"x": np.bool_(True)}}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.json")
            F3.save_json_atomic(p, obj)
            with open(p) as fh:
                back = json.load(fh)
            self.assertFalse(os.path.exists(p + ".tmp"))
        self.assertEqual(back["a"], 1.5)
        self.assertEqual(back["b"], 3)
        self.assertEqual(back["c"], [True, False])
        self.assertEqual(back["d"], [1.0, 2.0])
        self.assertEqual(back["e"], "nan")
        self.assertEqual(back["f"], "torch.float32")
        self.assertEqual(back["g"], [1, 2])
        self.assertEqual(back["3"], {"x": True})

    def test_vartrack_generator(self):
        count = F3.approx_token_count
        items = F3.make_vartrack_items(12, F3.F3B_CAL_SEED, 400, count, id_prefix="T")
        again = F3.make_vartrack_items(12, F3.F3B_CAL_SEED, 400, count, id_prefix="T")
        self.assertEqual([it["prompt"] for it in items], [it["prompt"] for it in again])
        other = F3.make_vartrack_items(12, F3.F3B_DEV_SEED, 400, count, id_prefix="T")
        self.assertTrue({it["prompt"] for it in items}.isdisjoint({it["prompt"] for it in other}))
        for it in items:
            self.assertIn(it["hops"], (3, 4, 5))
            self.assertEqual(F3.vt_resolve(it["prompt"], it["query_var"]), it["target"])
            self.assertRegex(it["target"], r"^[A-Z2-9]{5}$")
            self.assertTrue(2 <= sum(ch.isdigit() for ch in it["target"]) <= 3)
            self.assertLessEqual(it["n_tokens"], 400)
            self.assertTrue(it["prompt"].endswith("Answer:"))
            self.assertIn("Text:\n", it["prompt"])
            self.assertEqual(it["prompt"].count(f"VAR {it['query_var']} ="), 1)
            self.assertEqual(it["n_chains"], 4)
        for it in F3.make_vartrack_items(3, F3.F3B_CAL_SEED, 2000, count):
            self.assertTrue(1800 <= it["n_tokens"] <= 2000, it["n_tokens"])
            self.assertGreater(it["n_filler"], 10)
        for it in F3.make_vartrack_items(6, F3.F3B_CAL_SEED, (300, 600), count):
            self.assertTrue(300 <= it["target_tokens"] <= 600)
        self.assertTrue(F3.vt_is_correct(" 4K7P2\nmore text", "4K7P2"))
        self.assertTrue(F3.vt_is_correct("4K7P2.", "4K7P2"))
        self.assertFalse(F3.vt_is_correct("4K7P", "4K7P2"))
        self.assertFalse(F3.vt_is_correct("", "4K7P2"))
        self.assertFalse(F3.vt_is_correct("The value is 4K7P2", "4K7P2"))

    def test_math_extraction_and_reference_solution(self):
        self.assertEqual(F3.extract_answer("so \\boxed{72} done"), 72.0)
        self.assertEqual(F3.extract_answer("\\boxed{1,234.5}"), 1234.5)
        self.assertEqual(F3.extract_answer("first \\boxed{3} then \\boxed{\\$18}"), 18.0)
        self.assertEqual(F3.extract_answer("\\boxed{-7}"), -7.0)
        self.assertEqual(F3.extract_answer("The answer is: 42."), 42.0)
        self.assertEqual(F3.extract_answer("blah\n#### 1,000"), 1000.0)
        self.assertEqual(F3.extract_answer("3 apples and 5 pears"), 5.0)
        self.assertIsNone(F3.extract_answer("no numbers here"))
        self.assertTrue(F3.answers_match(72.0, 72))
        self.assertFalse(F3.answers_match(71.0, 72.0))
        self.assertFalse(F3.answers_match(None, 1.0))
        sol = F3.gsm8k_reference_solution("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
                                          "Natalia sold 48+24 = <<48+24=72>>72 clips.\n#### 72")
        self.assertNotIn("<<", sol)
        self.assertTrue(sol.endswith("The final answer is \\boxed{72}."))
        self.assertEqual(F3.extract_answer(sol), 72.0)

    def test_local_dataset_loaders_and_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            tr = [{"question": "Q1?", "answer": "a <<1+1=2>>2\n#### 2"}, {"question": "Q2?", "answer": "#### 1,500"},
                  {"question": "bad", "answer": "no marker"}]
            te = [{"question": "T1?", "answer": "x\n#### 7"}]
            for name, rows in (("train.jsonl", tr), ("test.jsonl", te)):
                with open(os.path.join(d, name), "w") as fh:
                    fh.write("\n".join(json.dumps(r) for r in rows) + "\n")
            data, src = F3.load_gsm8k(d)
            self.assertEqual((len(data["train"]), len(data["test"])), (2, 1))
            self.assertEqual(data["train"][1]["gold"], 1500.0)
            self.assertIn("\\boxed{2}", data["train"][0]["solution"])
            self.assertNotIn("<<", data["train"][0]["solution"])
            data2, _ = F3.load_gsm8k(os.path.join(d, "train.jsonl") + "," + os.path.join(d, "test.jsonl"))
            self.assertEqual(len(data2["train"]), 2)
            none, reason = F3.load_gsm8k(os.path.join(d, "missing.jsonl"))
            self.assertIsNone(none)
            self.assertIn("no such file", reason)
            sv_path = os.path.join(d, "SVAMP.json")
            with open(sv_path, "w") as fh:
                json.dump([{"ID": "chal-1", "Body": "Jack has 5 apples.", "Question": "How many apples?",
                            "Answer": 5.0}], fh)
            sv, _ = F3.load_svamp(sv_path)
            self.assertEqual(sv[0]["question"], "Jack has 5 apples. How many apples?")
            self.assertEqual(sv[0]["gold"], 5.0)
            sv2_path = os.path.join(d, "svamp.jsonl")
            with open(sv2_path, "w") as fh:
                fh.write(json.dumps({"question": "2 + 3?", "answer": "5"}) + "\n")
            sv2, _ = F3.load_svamp(sv2_path)
            self.assertEqual((sv2[0]["question"], sv2[0]["gold"]), ("2 + 3?", 5.0))

        class _Chat:
            chat_template = "x"

            def __init__(self):
                self.kw = None

            def apply_chat_template(self, msgs, **kw):
                self.kw = kw
                return "<chat>" + msgs[0]["content"]

            def convert_tokens_to_ids(self, t):
                return {"<|im_end|>": 7, "<|endoftext|>": 8}.get(t)
            eos_token_id, unk_token_id = 7, None

        ct = _Chat()
        self.assertTrue(F3.math_prompt(ct, "What is 2+2?").startswith("<chat>What is 2+2?\n"))
        self.assertIs(ct.kw.get("enable_thinking"), False)
        self.assertTrue(ct.kw.get("add_generation_prompt"))
        plain = F3.math_prompt(SimpleNamespace(chat_template=None), "What is 2+2?")
        self.assertTrue(plain.startswith("Question: What is 2+2?") and plain.endswith("Answer:"))
        self.assertEqual(F3.stop_token_ids(ct, chat=True), [7, 8])
        self.assertEqual(F3.stop_token_ids(ct, chat=False), [7, 8])

    def test_cli_defaults_smoke_and_gates(self):
        b = F3.parse_args(["--stage", "f3c", "--local-only"])
        self.assertEqual((b.n_eval, b.gn_steps, b.cg_iters), (512, 8, 24))
        self.assertEqual((b.donor_4b, b.donor_1p7b, b.recipient), ("Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"))
        self.assertEqual((b.f3c_n_cal, b.kl_tol, b.band, b.cal_filter), ("64,256", 0.10, "8-19", "donor_right_stock_wrong"))
        a = F3.parse_args(["--smoke", "--stage", "f3a"])
        self.assertEqual((a.n_eval, a.gn_steps, a.cg_iters), (8, 2, 2))
        self.assertEqual(a.curve_alphas, [0.5, 1.0])
        with self.assertRaises(SystemExit):
            F3.parse_args(["--n-eval", "128"])
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(F3.Ctx(F3.parse_args(["--smoke", "--out-dir", d]), torch.device("cpu")).enforce_gates)
            self.assertTrue(F3.Ctx(F3.parse_args(["--smoke", "--enforce-gates", "--out-dir", d]),
                                   torch.device("cpu")).enforce_gates)
            self.assertFalse(F3.Ctx(F3.parse_args(["--ignore-gates", "--out-dir", d]), torch.device("cpu")).enforce_gates)
            ctx = F3.Ctx(F3.parse_args(["--out-dir", d]), torch.device("cpu"))
            self.assertTrue(ctx.enforce_gates)
            srec = ctx.stage("f3a")
            self.assertEqual((srec["status"], srec["rows"], srec["arms"]), ("pending", {}, {}))
            ctx.save()
            self.assertTrue(os.path.isfile(os.path.join(d, "phaseF3_results.json")))


if __name__ == "__main__":
    unittest.main()
