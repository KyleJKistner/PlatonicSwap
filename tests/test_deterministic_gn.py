"""CPU-only unit tests for platonicswap/deterministic_gn.py (toy Qwen3 models; NO MPS, NO network).

Run from the repo root:  python -m unittest tests.test_deterministic_gn -v
"""
import copy
import os
import shutil
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from platonicswap import deterministic_gn as G  # noqa: E402
from platonicswap import sealed_eval as SE  # noqa: E402

VOCAB = 512


def toy(seed, hidden=64, inter=128, layers=6, attn="sdpa"):
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
                      tie_word_embeddings=True, rms_norm_eps=1e-6)
    m = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    d = tempfile.mkdtemp()
    m.save_pretrained(d)                    # round-trip -> fp32 rotary buffers exactly like the lab loader
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, local_files_only=True, attn_implementation=attn).eval()
    shutil.rmtree(d)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def left_padded(seed, B=4, T=24, lens=(24, 19, 15, 22)):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (B, T), generator=g)
    am = torch.zeros(B, T, dtype=torch.long)
    for b, n in enumerate(lens):
        am[b, T - n:] = 1
        ids[b, :T - n] = 0
    return ids, am


def right_padded(seed, B=4, T=20, lens=(20, 14, 17, 11)):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (B, T), generator=g)
    am = torch.zeros(B, T, dtype=torch.long)
    for b, n in enumerate(lens):
        am[b, :n] = 1
        ids[b, n:] = 0
    return ids, am


TARGETS = [(2, 0), (3, 1), (4, 1)]
KW = dict(up_layers=range(1, 5), gn_steps=2, cg_iters=3, mu=0.5, lam_kl=4.0, heavy_ls=(4,), log=None)


class TestBosMask(unittest.TestCase):
    def test_left_pad_bos_mask_matches_per_row_reference(self):
        torch.manual_seed(0)
        B, H, T = 3, 2, 10
        am = torch.tensor([[1] * 10, [0, 0, 0] + [1] * 7, [0] * 5 + [1] * 5])
        causal = torch.triu(torch.full((T, T), -1e9), 1)
        pad = (1.0 - am[:, None, None, :].float()) * -1e9
        sc = torch.randn(B, H, T, T) + causal + pad
        pT = F.softmax(torch.randn(B, H, T, T) * 2 + causal + pad, -1)
        loss, wt, bos_mask = G.bos_nonsink_kl_and_fisher(sc, pT, am)
        self.assertEqual(am.argmax(1).tolist(), [0, 3, 5])
        self.assertEqual(bos_mask[:, 0, 0].nonzero()[:, 1].tolist(), [0, 3, 5])
        num, den = 0.0, 0.0
        for b in range(B):
            bi = int(am[b].argmax())
            for h in range(H):
                for t in range(T):
                    if not am[b, t] or t < bi + 2:
                        self.assertEqual(float(wt[b, h, t]), 0.0)
                        continue
                    w = max(1.0 - float(pT[b, h, t, bi]), 0.05)
                    p = pT[b, h, t]
                    kf = float((p * (p.clamp_min(1e-9).log() - F.log_softmax(sc[b, h, t], -1))).sum())
                    keep = torch.ones(T, dtype=torch.bool); keep[bi] = False
                    pn = p * keep; pn = pn / pn.sum().clamp(min=1e-6)
                    sn = sc[b, h, t].masked_fill(~keep, -1e9)
                    kn = float((pn * (pn.clamp_min(1e-9).log() - F.log_softmax(sn, -1))).sum())
                    self.assertAlmostEqual(float(wt[b, h, t]), w, places=5)
                    num += w * (kf + kn); den += w
        self.assertAlmostEqual(float(loss), num / max(den, 1.0), places=4)

    def test_old_column0_sink_was_wrong_under_left_pad(self):
        am = torch.tensor([[0, 0, 1, 1, 1, 1]])
        T = 6
        causal = torch.triu(torch.full((T, T), -1e9), 1)
        pad = (1.0 - am[:, None, None, :].float()) * -1e9
        pT = F.softmax(torch.randn(1, 1, T, T) + causal + pad, -1)
        self.assertLess(float(pT[0, 0, -1, 0]), 1e-6)            # column 0 is a PAD with zero mass, not the sink
        _, wt, _ = G.bos_nonsink_kl_and_fisher(torch.zeros(1, 1, T, T) + causal + pad, pT, am)
        self.assertAlmostEqual(float(wt[0, 0, -1]), max(1 - float(pT[0, 0, -1, 2]), 0.05), places=5)


class TestGeometry(unittest.TestCase):
    def test_group_probs_equal_model_attention(self):
        m = toy(5, attn="eager")
        ids, am = left_padded(1, lens=(24, 24, 24, 24))
        z = G.get_layers_z(m, ids, am, [3])[3]
        mine = G.group_probs(m, 3, z, am, None)
        with torch.no_grad():
            ref = m(ids, attention_mask=am, output_attentions=True, use_cache=False).attentions[3].float()
        self.assertEqual(mine.shape, ref.shape)
        self.assertLess(float((mine - ref).abs().max()), 2e-2)
        sub = G.group_probs(m, 3, z, am, [1])
        self.assertTrue(torch.allclose(sub, mine[:, 2:4], atol=1e-6))


class TestCompiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.mR = toy(0)
        cls.mD = toy(1, hidden=96, inter=192)               # wider "donor", same head geometry (like 1.7B -> 0.6B)
        cls.att = [left_padded(10), left_padded(11, lens=(24, 23, 18, 12))]
        cls.ret = [right_padded(20)]
        cls.stock_sha = SE.state_dict_sha256(cls.mR)
        cls.res = G.compile_coupled_gn(cls.mR, cls.mD, cls.att, cls.ret, TARGETS, **KW)
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_loss_decreases_and_recipient_untouched(self):
        h = self.res.history
        self.assertTrue(h and h[0]["accepted"], h)
        self.assertLess(h[-1]["loss1"], h[0]["loss0"])
        self.assertLess(h[-1]["att1"], h[0]["att0"])
        self.assertEqual(SE.state_dict_sha256(self.mR), self.stock_sha)     # mR is never modified

    def test_vanilla_model_zero_hooks_and_scoped_edits(self):
        m = self.res.model
        self.assertEqual(type(m).__name__, "Qwen3ForCausalLM")
        self.assertEqual(SE.count_hooks(m)["total"], 0)
        self.assertFalse(any(isinstance(x, G.DenseDeltaWrap) for x in m.modules()))
        pr, pm = dict(self.mR.named_parameters()), dict(m.named_parameters())
        for n in pr:
            same = torch.equal(pr[n].view(torch.int16), pm[n].view(torch.int16))
            if n not in self.res.deltas:
                self.assertTrue(same, n)
        changed = [n for n in self.res.deltas if not torch.equal(pr[n].view(torch.int16), pm[n].view(torch.int16))]
        self.assertTrue(any("q_proj" in n for n in changed) and any("down_proj" in n for n in changed))
        # q/k row masks: only rows of the targeted KV groups may change (gs=2, hd=16)
        q = (pr["model.layers.2.self_attn.q_proj.weight"].view(torch.int16) != pm["model.layers.2.self_attn.q_proj.weight"].view(torch.int16)).any(1)
        k = (pr["model.layers.3.self_attn.k_proj.weight"].view(torch.int16) != pm["model.layers.3.self_attn.k_proj.weight"].view(torch.int16)).any(1)
        self.assertFalse(bool(q[32:].any()))           # group 0 -> q rows 0..31 only
        self.assertFalse(bool(k[:16].any()))           # group 1 -> k rows 16..31 only
        self.assertEqual(G.delta_budget(self.res.deltas)["n_tensors"], 2 * 3 + 3 * 4)

    def test_deterministic_bit_identical_rerun(self):
        res2 = G.compile_coupled_gn(self.mR, self.mD, self.att, self.ret, TARGETS, **KW)
        for n, d in self.res.deltas.items():
            self.assertTrue(torch.equal(d, res2.deltas[n]), n)
        self.assertEqual(SE.max_bit_diff(self.res.model, res2.model)["max_bit_diff"], 0)
        legacy = G.compile_coupled_gn_bosfix(self.mR, self.mD, self.att, self.ret, TARGETS, up_layers=range(1, 5),
                                             gn_steps=2, cg_iters=3, mu=0.5, lam_kl=4.0, heavy_ls=(4,))
        self.assertEqual(SE.max_bit_diff(self.res.model, legacy)["max_bit_diff"], 0)

    def test_materialize_alpha0_and_alpha1(self):
        m0 = G.materialize(self.mR, self.res.deltas, 0.0)
        self.assertEqual(SE.max_bit_diff(m0, self.mR)["max_bit_diff"], 0)
        ids, am = self.att[0]
        with torch.no_grad():
            self.assertEqual(float((m0(ids, attention_mask=am).logits - self.mR(ids, attention_mask=am).logits).abs().max()), 0.0)
        m1 = G.materialize(self.mR, self.res.deltas, 1.0)
        self.assertEqual(SE.max_bit_diff(m1, self.res.model)["max_bit_diff"], 0)

    def test_self_teacher_is_null_and_controls_move(self):
        null = G.compile_coupled_gn(self.mR, self.mR, self.att, self.ret, TARGETS, **dict(KW, gn_steps=1))
        self.assertLess(null.history[0]["att0"], 0.02 * self.res.history[0]["att0"] + 1e-3)
        sharp = G.compile_coupled_gn(self.mR, self.mR, self.att, self.ret, TARGETS, self_sharp_beta=1.8, **KW)
        self.assertGreater(sharp.history[0]["att0"], 10 * null.history[0]["att0"])
        self.assertTrue(sharp.history[0]["accepted"])
        tmap = {(2, 0): (1, 1), (3, 1): (0, 0), (4, 1): (5, 0)}             # donor-free cross-layer SELF-GRAFT
        sg = G.compile_coupled_gn(self.mR, self.mR, self.att, self.ret, TARGETS, teacher_map=tmap, **KW)
        self.assertTrue(sg.history[0]["accepted"])
        self.assertGreater(G.delta_budget(sg.deltas)["frobenius"], 0.0)
        self.assertEqual(sg.config["teacher_map"]["(2, 0)"], [1, 1])

    def test_kl_matched_alpha(self):
        ids, am = right_padded(33)

        def kl_fn(m):
            with torch.no_grad():
                lr = F.log_softmax(self.mR(ids, attention_mask=am).logits[:, :-1].float(), -1)
                lm = F.log_softmax(m(ids, attention_mask=am).logits[:, :-1].float(), -1)
            vm = am[:, 1:].bool()
            return float((lr.exp() * (lr - lm)).sum(-1)[vm].mean())

        k1 = kl_fn(self.res.model)
        self.assertGreater(k1, 0.0)
        r = G.kl_matched_alpha(self.mR, self.res.deltas, kl_fn, target_kl=0.5 * k1, rtol=0.05, strict=True)
        self.assertTrue(r["reachable"])
        self.assertTrue(r["within_tol"])
        self.assertLess(abs(r["kl"] - 0.5 * k1), 0.05 * 0.5 * k1 + 1e-9)
        self.assertTrue(0.0 < r["alpha"] < 1.0)
        with self.assertRaises(RuntimeError):
            G.kl_matched_alpha(self.mR, self.res.deltas, kl_fn, target_kl=1e6, alpha_max=1.5, rtol=0.05, strict=True)
        with self.assertRaises(RuntimeError):
            G.kl_matched_alpha(self.mR, self.res.deltas, kl_fn, target_kl=0.5 * k1, iters=1, rtol=1e-9, strict=True)
        sweep = G.alpha_sweep(self.mR, self.res.deltas, [0.0, 0.5, 1.0], kl_fn)
        self.assertEqual(sweep[0][1], 0.0)
        self.assertLess(sweep[1][1], sweep[2][1])

    def test_shuffled_teacher_differs_from_aligned(self):
        shuf = G.compile_coupled_gn(self.mR, self.mD, self.att, self.ret, TARGETS, shuffled_teacher=True, **KW)
        self.assertTrue(shuf.history[0]["accepted"])
        diffs = sum(float((shuf.deltas[k] - self.res.deltas[k]).abs().max()) for k in self.res.deltas)
        self.assertGreater(diffs, 1e-4)

    def test_standalone_checkpoint_and_rollback(self):
        rep = SE.verify_standalone_checkpoint(self.res.model, self.mR, None, os.path.join(self.tmp, "gn_ckpt"),
                                              expected_n_tensors=6 * 11 + 3)
        self.assertTrue(rep["all_pass"], rep["gates"])
        self.assertEqual(rep["checks"]["rollback_vs_stock_bits"]["max_bit_diff"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
