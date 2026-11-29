#!/usr/bin/env python3
"""CPU-only unit tests for experiments/phaseF4_fold_to_stock.py (tiny synthetic Qwen3 models; NO MPS, NO network).

The toy recipient/donor keep the PRODUCTION layer geometry the script hard-codes (28 layers, 16Q/8KV heads, so BRIDGE7 and
the L8..L19 band apply unchanged) at a tiny width (hidden 32, head_dim 4, d_ff 64), so the full pipeline also runs end to
end through `main()` with an injected deterministic character tokenizer.

Run from the repo root:  python -m unittest tests.test_phaseF4 -v
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments import phaseF4_fold_to_stock as F4  # noqa: E402

VOCAB = 160
CPU = torch.device("cpu")


# ------------------------------------------------------------------------------------------------ toy fixtures
def toy(seed: int, hidden: int = 32, inter: int = 64, layers: int = 28, n_h: int = 16, n_kv: int = 8, hd: int = 4):
    """bf16 toy Qwen3 round-tripped through save/from_pretrained (FP32 rotary buffers exactly like the lab loader)."""
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=n_h, num_key_value_heads=n_kv, head_dim=hd, max_position_embeddings=1024,
                      tie_word_embeddings=True, rms_norm_eps=1e-6)
    m = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    d = tempfile.mkdtemp()
    try:
        m.save_pretrained(d)
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, local_files_only=True).eval()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def padded(seed: int, lens, left: bool, T: int = 20):
    g = torch.Generator().manual_seed(seed)
    B = len(lens)
    ids = torch.randint(2, VOCAB, (B, T), generator=g)
    am = torch.zeros(B, T, dtype=torch.long)
    for b, n in enumerate(lens):
        if left:
            am[b, T - n:] = 1
            ids[b, :T - n] = 0
        else:
            am[b, :n] = 1
            ids[b, n:] = 0
    return ids, am


def synthetic_lane(mR, gen_batches, seed: int = 5, add_kv: int = 2, add_mlp: int = 8):
    """Expanded copy of mR (phaseE geometry: masked-SVD lanes in L8..L27) whose MLP lane in L8..L19 writes strongly."""
    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": gen_batches[:1], "prose": gen_batches[1:]},
                                               layers=list(F4.INIT_LAYERS), max_tokens_per_source=256)
    m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=add_kv, add_mlp=add_mlp, z_attn_by_layer=z_a, z_mlp_by_layer=z_m,
                                           active_layers=list(F4.INIT_LAYERS), init_mode="masked_svd",
                                           split_gate_up_subspace=True)
    lane = copy.deepcopy(m_init)
    f0 = mR.config.intermediate_size
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for l in F4.LANE_LAYERS:
            mlp = lane.model.layers[l].mlp
            for lin in (mlp.gate_proj, mlp.up_proj):
                w = lin.weight
                w[f0:].copy_((torch.randn(tuple(w[f0:].shape), generator=g) * 0.3).to(w.dtype))
            w = mlp.down_proj.weight
            w[:, f0:].copy_((torch.randn(tuple(w[:, f0:].shape), generator=g) * 0.05).to(w.dtype))
    for m in (m_init, lane):
        for p in m.parameters():
            p.requires_grad_(False)
    return m_init.eval(), lane.eval()


class _Enc(dict):
    def to(self, dev):
        return _Enc({k: v.to(dev) for k, v in self.items()})


class FakeTok:
    """Deterministic character tokenizer (no network): ' X' (space + alphanumeric) is one token, any other char is one
    token, unknown chars map to '?'. Enough of the HF tokenizer API for sealed_eval and the F4 pipeline."""

    def __init__(self):
        chars = [chr(c) for c in range(32, 127)] + ["\n"]
        merged = [" " + c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"]
        self.itos = ["<pad>", "<eos>"] + chars + merged
        assert len(self.itos) == VOCAB
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad_token, self.eos_token = "<pad>", "<eos>"
        self.pad_token_id, self.eos_token_id = 0, 1
        self.padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            two = text[i:i + 2]
            if len(two) == 2 and two in self.stoi:
                ids.append(self.stoi[two])
                i += 2
                continue
            ids.append(self.stoi.get(text[i], self.stoi["?"]))
            i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for t in ids:
            t = int(t)
            if skip_special_tokens and t in (0, 1):
                continue
            out.append(self.itos[t] if 0 <= t < len(self.itos) else "")
        return "".join(out)

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=False, max_length=None):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t) or [self.stoi["?"]] for t in texts]
        if truncation and max_length:
            seqs = [s[:int(max_length)] for s in seqs]
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            if self.padding_side == "left":
                ids[b, T - len(s):] = torch.tensor(s, dtype=torch.long)
                am[b, T - len(s):] = 1
            else:
                ids[b, :len(s)] = torch.tensor(s, dtype=torch.long)
                am[b, :len(s)] = 1
        return _Enc(input_ids=ids, attention_mask=am)

    def save_pretrained(self, d):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "fake_tokenizer.json"), "w") as f:
            json.dump({"itos": self.itos}, f)


def fake_splits():
    code = [f"def f{i}(x, y):\n    z = x * {i} + y\n    return z - {i % 7}\n" for i in range(24)]
    prose = [f"The river number {i} wound slowly through the valley while birds sang above the old bridge." for i in range(24)]

    def items(texts, kind, lo, hi):
        return [{"id": f"{kind}#{i}", "source": f"{kind}_src_{i // 2}", "text": texts[i]} for i in range(lo, hi)]

    return {"code_fit": items(code, "code", 0, 12), "code_match": items(code, "code", 12, 18),
            "code_test": items(code, "code", 18, 24), "prose_fit": items(prose, "prose", 0, 12),
            "prose_match": items(prose, "prose", 12, 18), "prose_test": items(prose, "prose", 18, 24)}


class TestPhaseF4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.mR = toy(101)
        cls.mD = toy(202, hidden=48, inter=96)
        cls.gen = [padded(303, (20, 14, 17, 11), left=False), padded(304, (20, 18, 9, 15), left=False)]
        cls.task = [padded(404, (20, 15, 12, 18), left=True), padded(405, (16, 20, 13, 19), left=True)]
        cls.val = [padded(406, (20, 17, 14, 11), left=True)]
        cls.f0 = cls.mR.config.intermediate_size
        cls.m_init, cls.lane = synthetic_lane(cls.mR, cls.gen)
        cls.ret = RO.prepare_retention_group_batches(cls.mR, cls.gen, group_names=["code", "prose"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # -------------------------------------------------------------------------------------------- firewall / accounting
    def test_seed_firewall_and_disjoint_suites(self):
        for s in F4.EVAL_SEEDS + F4.VAL_SEEDS:
            self.assertNotIn(s, F4.SEALED_SEEDS)
            self.assertNotIn(s, F4.FORBIDDEN_SEEDS)
        with self.assertRaises(AssertionError):
            F4.make_disc_hop(4, (90001, 87002, 87003), "X")
        with self.assertRaises(AssertionError):
            F4.make_disc_hop(4, (87001, 74001, 87003), "X")
        ev = F4.make_disc_hop(16, F4.EVAL_SEEDS, "T")
        va = F4.make_disc_hop(16, F4.VAL_SEEDS, "V")
        p_cal = H.make_hop2_sealed(64, 10, 2, F4.CAL_SEED)[0]
        p_g = H.make_hop2_sealed(16, 10, 2, F4.GUARD_SEED, one_hop=True)[0]
        self.assertEqual(F4.prompt_overlap(ev, va, list(p_cal) + list(p_g)),
                         {"eval_vs_fit": 0, "eval_vs_val": 0, "val_vs_fit": 0})
        for k in F4.HOP_SPLITS:
            self.assertEqual(len(ev[k]), 16)

    def test_param_accounting_formulas(self):
        q06 = types.SimpleNamespace(num_attention_heads=16, num_key_value_heads=8, head_dim=128, hidden_size=1024,
                                    intermediate_size=3072, num_hidden_layers=28)
        self.assertEqual(F4.lane_extra_params(q06, 2, 256), 66_060_288)        # the 11% global width tax
        self.assertEqual(F4.lane_active_params(12, 256, 1024), 9_437_184)       # what the HOP2 organ trains
        n0 = sum(p.numel() for p in self.mR.parameters())
        n1 = sum(p.numel() for p in self.lane.parameters())
        self.assertEqual(n1 - n0, F4.lane_extra_params(self.mR.config, 2, 8))
        insp = F4.inspect_lane(self.lane, self.mR, F4.LANE_LAYERS)
        self.assertTrue(insp["ok"], insp)
        self.assertEqual(insp["mlp_write_layers"], list(F4.LANE_LAYERS))
        self.assertEqual(insp["head_write_layers"], [])

    # -------------------------------------------------------------------------------------------- Step A: closed form
    def test_stats_collector_masks_padding_and_decomposes_mlp(self):
        ids, am = self.task[0]
        st = F4.collect_fold_stats(self.lane, self.f0, [9, 12], {"s": [(ids, am)]}, with_lane=True)
        self.assertEqual(st["s"][9]["n"], int(am.sum()))
        ids2 = ids.clone()
        ids2[am == 0] = 77                                    # padding content must not matter
        st2 = F4.collect_fold_stats(self.lane, self.f0, [9, 12], {"s": [(ids2, am)]}, with_lane=True)
        for l in (9, 12):
            for key in ("A", "B"):
                a, b = st["s"][l][key], st2["s"][l][key]
                self.assertLessEqual(float((a - b).abs().max()), 1e-6 * max(1.0, float(a.abs().max())))
        # independent recomputation from the MLP input (post_attention_layernorm output)
        box = {}
        hk = self.lane.model.layers[9].post_attention_layernorm.register_forward_hook(
            lambda _m, _i, o: box.__setitem__("x", o.detach()))
        try:
            with torch.no_grad():
                self.lane(ids, attention_mask=am, use_cache=False)
        finally:
            hk.remove()
        mlp = self.lane.model.layers[9].mlp
        with torch.no_grad():
            x = box["x"]
            h = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
            hv = h.reshape(-1, h.shape[-1])[am.bool().reshape(-1)]
            hn = hv[:, :self.f0].double()
            y = F.linear(hv[:, self.f0:].float(), mlp.down_proj.weight[:, self.f0:].float()).double()
            self.assertTrue(torch.allclose(st["s"][9]["A"], hn.T @ hn, rtol=1e-10, atol=1e-12))
            self.assertTrue(torch.allclose(st["s"][9]["B"], y.T @ hn, rtol=1e-10, atol=1e-12))
            self.assertAlmostEqual(st["s"][9]["yy"], float((y * y).sum()), delta=1e-9 * max(1.0, float((y * y).sum())))
            # the lane model's MLP output = native write W[:, :f0] h + lane write y (up to bf16 rounding)
            out = mlp(x).float()
            nat = F.linear(h[..., :self.f0].float(), mlp.down_proj.weight[:, :self.f0].float())
            lw = F.linear(h[..., self.f0:].float(), mlp.down_proj.weight[:, self.f0:].float())
            self.assertLess(float((nat + lw - out).abs().max()), 0.02 * float(out.abs().max()) + 1e-3)
            self.assertGreater(float(lw.abs().max()), 0.0)

    def test_closed_form_recovers_exact_linear_map_and_rho_shrinks_generic_writes(self):
        g = torch.Generator().manual_seed(7)
        n_h, d = 12, 5
        W = torch.randn(d, n_h, generator=g, dtype=torch.float64)

        def src(N):
            Hm = torch.randn(N, n_h, generator=g, dtype=torch.float64)
            Y = Hm @ W.T
            return {"A": Hm.T @ Hm, "B": Y.T @ Hm, "yy": float((Y * Y).sum()), "n": N}

        stats = {name: {3: src(64)} for name in ("task", "code", "prose", "val_task", "val_code", "val_prose")}
        mom = F4.layer_moments(stats, 3, w_task=0.5, sigma_mode="unit", dev=CPU)
        M, _, _ = F4.build_metric(mom, 1e-9, 1e-12)
        dD, sol = F4.solve_layer(M, mom["B_mix"])
        self.assertLess(float((dD - W).abs().max()), 1e-6)
        self.assertLess(sol["normal_eq_rel_resid"], 1e-10)
        diag = F4.layer_diagnostics(dD, mom)
        self.assertGreater(diag["val_task_explained"], 1.0 - 1e-8)
        self.assertGreater(diag["val_gen_explained"], 1.0 - 1e-8)
        prev = float("inf")
        for rho in (0.01, 0.1, 1.0, 10.0):                    # ridge path: generic write energy is non-increasing
            M, _, _ = F4.build_metric(mom, rho, 1e-12)
            dD, _ = F4.solve_layer(M, mom["B_mix"])
            e = F4._quad(dD, mom["fit_gen"]["A"])
            self.assertLessEqual(e, prev * (1.0 + 1e-9))
            prev = e
        raw = F4.layer_moments(stats, 3, sigma_mode="raw", dev=CPU)
        self.assertTrue(torch.equal(raw["P"], raw["fit_gen"]["A"]))

    def test_bf16_fold_exact_cases_and_error_feedback_rounding(self):
        g = torch.Generator().manual_seed(11)
        d, n = 16, 48
        mag = 0.01 + 0.09 * torch.rand(d, n, generator=g)
        sign = torch.where(torch.rand(d, n, generator=g) < 0.5, -1.0, 1.0)
        W0 = (sign * mag).to(torch.bfloat16)
        X = torch.randn(512, n, generator=g, dtype=torch.float64) @ torch.randn(n, n, generator=g, dtype=torch.float64)
        M = X.T @ X / 512 + 1e-6 * torch.eye(n, dtype=torch.float64)
        W1 = (W0.float() + 0.004 * torch.randn(d, n, generator=g)).to(torch.bfloat16)
        for mode in ("nearest", "gptq", "best"):
            q0, _ = F4.fold_delta_rounded(W0, torch.zeros(d, n), M, mode)
            self.assertTrue(torch.equal(q0, W0), mode)                       # zero delta -> untouched
            q1, _ = F4.fold_delta_rounded(W0, W1.double() - W0.double(), M, mode)
            self.assertTrue(torch.equal(q1, W1), mode)                       # representable target -> exact
        q_lib, _ = F4.fold_delta_rounded(W0, W1.float() - W0.float() + 1e-5, None, "best")
        self.assertTrue(torch.equal(q_lib, (W0.float() + (W1.float() - W0.float() + 1e-5)).to(torch.bfloat16)))
        delta = 1e-3 * torch.randn(d, n, generator=g)
        qn, _ = F4.fold_delta_rounded(W0, delta, M, "nearest")
        qg, ig = F4.fold_delta_rounded(W0, delta, M, "gptq")
        qb, ib = F4.fold_delta_rounded(W0, delta, M, "best")
        T = W0.double() + delta.double()

        def J(Q):
            E = Q.double() - T
            return float(((E @ M) * E).sum())

        self.assertLessEqual(J(qb), min(J(qn), J(qg)) * (1.0 + 1e-12))
        self.assertLess(ig["J_gptq"], ig["J_nearest"])        # error feedback beats round-to-nearest on correlated inputs
        self.assertEqual(ib["mode_used"], "gptq")
        qg2, _ = F4.fold_delta_rounded(W0, delta, M, "gptq")
        self.assertTrue(torch.equal(qg, qg2))                  # deterministic

    def test_closed_form_fold_is_stock_shape_allowlisted_and_rolls_back(self):
        sources = {"task": self.task, "code": self.gen[:1], "prose": self.gen[1:], "val_task": self.val,
                   "val_code": self.gen[:1], "val_prose": self.gen[1:]}
        stats = F4.collect_fold_stats(self.lane, self.f0, F4.LANE_LAYERS, sources, with_lane=True)
        sweep = F4.closed_form_sweep(self.mR, stats, F4.LANE_LAYERS, [0.1, 1.0], dev=CPU)
        self.assertEqual(sorted(sweep), [0.1, 1.0])
        m = sweep[0.1]["model"]
        self.assertEqual(m.config.intermediate_size, self.mR.config.intermediate_size)
        sd0, sd1 = self.mR.state_dict(), m.state_dict()
        changed = sorted(k for k in sd0 if not torch.equal(sd0[k], sd1[k]))
        self.assertGreater(len(changed), 0)
        self.assertTrue(set(changed) <= set(F4.down_keys(F4.LANE_LAYERS)), changed)
        for l, info in sweep[0.1]["layers"].items():
            self.assertLess(info["normal_eq_rel_resid"], 1e-8)
            self.assertIn(info["fold"]["mode_used"], ("nearest", "gptq"))
        out = tempfile.mkdtemp(dir=self.tmp)
        allow = F4.down_keys(F4.LANE_LAYERS)
        rep = F4.verify_stock_shape_deployment(m, self.mR, None, os.path.join(out, "ck"), allow, out)
        self.assertTrue(rep["all_pass"], {k: rep[k] for k in ("standalone_gates", "outside_allowlist", "stock_shape", "xor")})
        self.assertEqual(rep["reload_max_logit_diff"], 0.0)
        self.assertEqual(rep["n_hooks_in_memory"] + rep["n_hooks_reloaded"], 0)
        self.assertEqual(rep["u16_rollback_max_bit_diff"], 0)
        self.assertEqual(rep["u16_rollback_max_logit_diff"], 0.0)
        self.assertEqual(rep["xor"]["rollback_max_bit_diff"], 0)
        self.assertEqual(rep["xor"]["rollback_max_logit_diff"], 0.0)
        self.assertTrue(rep["xor"]["reapply_sha_ok"])
        self.assertTrue(os.path.isfile(os.path.join(out, "ck", "rollback", "delta_manifest.json")))
        self.assertTrue(os.path.isfile(os.path.join(out, "ck", "rollback_xor", "delta_xor_manifest.json")))
        # negative control: an edit OUTSIDE the allowlist is caught although the u16 rollback itself stays exact
        bad = copy.deepcopy(m)
        with torch.no_grad():
            w = bad.model.layers[3].self_attn.q_proj.weight
            w[0, 0] = w[0, 0] + 0.25
        rep2 = F4.verify_stock_shape_deployment(bad, self.mR, None, os.path.join(out, "ck_bad"), allow, out)
        self.assertFalse(rep2["all_pass"])
        self.assertIn("model.layers.3.self_attn.q_proj.weight", rep2["outside_allowlist"])
        self.assertTrue(rep2["standalone_all_pass"])
        with self.assertRaises(RuntimeError):                  # never deletes outside the output directory
            F4._safe_rmtree(self.tmp, out)

    # -------------------------------------------------------------------------------------------- Step B: native GN
    def test_native_problem_exact_ggn_output_block_gradient_and_fold(self):
        att_cache, out_probs = F4.teacher_caches(self.lane, self.task, self.task)
        cfg = F4.native_gn_cfg(1, 0.05, max_cg_iters=4, n_diag_probes=1)
        prob = F4.NativeMLPProblem(self.mR, self.mR, self.task, self.ret, F4.BRIDGE7, cfg, teacher_att_cache=att_cache,
                                   out_batches=self.task, teacher_out_probs=out_probs, out_weight=1.0)
        self.assertEqual([w.block_name for _, _, w, _ in prob.wrapped], [f"L{l}.mlp.down" for l in F4.LANE_LAYERS])
        self.assertEqual(sum(p.numel() for p in prob.params), 12 * 32 * 64)
        f0 = prob.materialize_folded_model(dtype=torch.bfloat16)
        self.assertEqual(H.max_bit_diff(f0, self.mR)["max_bit_diff"], 0)      # zero delta folds to the start exactly
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for p in prob.params:
                p.copy_(torch.randn(tuple(p.shape), generator=g) * 0.02)
        rep = QGN.verify_jvp_vjp_and_symmetry(prob, seed=77)
        self.assertLess(rep["ggn_symmetry_rel_err"], 1e-4, rep)
        self.assertLess(rep["jvp_vjp_adjoint_rel_err"], 1e-4, rep)
        self.assertGreater(rep["vHv"], 0.0)
        # the added output-KL block alone (objective 'none', no retention, no ridge) is exactly J^T F(p) J
        cfg0 = copy.deepcopy(cfg)
        cfg0.objective, cfg0.gamma_ridge = "none", 0.0
        w_out = 0.7
        pout = F4.NativeMLPProblem(self.mR, self.mR, self.task, [], F4.BRIDGE7, cfg0, out_batches=self.task,
                                   teacher_out_probs=out_probs, out_weight=w_out)
        with torch.no_grad():
            for p in pout.params:
                p.copy_(torch.randn(tuple(p.shape), generator=g) * 0.02)
        idxs = pout.active_indices("all")
        u = [torch.randn(tuple(p.shape), generator=g) for p in pout.params]
        v = [torch.randn(tuple(p.shape), generator=g) for p in pout.params]
        uHv = sum(float((a * b).sum()) for a, b in zip(u, pout.exact_ggn_vp(idxs, v, include_ridge=True)))
        expl = 0.0
        for ids, am in self.task:
            _, ju = pout.exact_jvp_logits(ids, am, idxs, u, slice_mode="last")
            prim, jv = pout.exact_jvp_logits(ids, am, idxs, v, slice_mode="last")
            fjv = RO.softmax_fisher_vp(torch.softmax(prim, dim=-1), jv)
            expl += float((ju * fjv).sum()) * w_out / (ids.shape[0] * len(self.task))
        self.assertLess(abs(uHv - expl), 1e-4 * max(abs(expl), 1e-12) + 1e-10)
        # reverse-mode gradient of the output-KL block vs the exact forward-mode identity
        #   <grad, v> = sum_b w/(B n_out) sum_i (p_theta,i - p_T,i)^T (J v)_i       (no finite-difference noise)
        _, _, _, _, g_list, diag = pout.eval_loss_and_grad(need_grad=True, active_idxs=idxs)
        self.assertGreater(diag["out_kl"], 0.0)
        an = sum(float((a * b).sum()) for a, b in zip(g_list, v))
        fwd = 0.0
        for bi, (ids, am) in enumerate(self.task):
            prim, jv = pout.exact_jvp_logits(ids, am, idxs, v, slice_mode="last")
            fwd += float(((torch.softmax(prim, dim=-1) - out_probs[bi]) * jv).sum()) * w_out / (ids.shape[0] * len(self.task))
        self.assertLess(abs(an - fwd), 1e-4 * max(abs(fwd), 1e-12) + 1e-9, (an, fwd))
        self.assertGreater(abs(fwd), 0.0)
        # the output block is part of the folded (deployed) objective as well (the only non-zero term of this problem)
        f_out = pout.eval_folded_loss(pout.materialize_folded_model(dtype=torch.bfloat16))[0]
        self.assertGreater(f_out, 0.0)
        self.assertTrue(math.isfinite(f_out))

    def test_gn_refine_accepts_and_stays_in_allowlist(self):
        att_cache, out_probs = F4.teacher_caches(self.lane, self.task, self.task)
        cfg = F4.native_gn_cfg(2, 0.05, max_cg_iters=6, n_diag_probes=1)
        prob = F4.NativeMLPProblem(self.mR, self.mR, self.task, self.ret, F4.BRIDGE7, cfg, teacher_att_cache=att_cache,
                                   out_batches=self.task, teacher_out_probs=out_probs, fold_metric=None,
                                   fold_mode="nearest")
        run = F4.gn_refine(prob, cfg, 2, log=lambda _: None, tag="t")
        self.assertGreaterEqual(run["accepted_steps"], 1, run["history"])
        self.assertLessEqual(run["best_folded_loss"], run["start_folded_loss"])
        self.assertGreater(run["matvecs"], 0)
        m = prob.materialize_folded_model(dtype=torch.bfloat16)
        sd0, sd1 = self.mR.state_dict(), m.state_dict()
        changed = {k for k in sd0 if not torch.equal(sd0[k], sd1[k])}
        self.assertTrue(changed <= set(F4.down_keys(F4.LANE_LAYERS)), changed)
        self.assertEqual(set(prob.last_fold_info), set(F4.down_keys(F4.LANE_LAYERS)))

    def test_alpha_paths_endpoints(self):
        g = torch.Generator().manual_seed(3)
        sd = self.mR.state_dict()
        deltas = {k: torch.randn(tuple(sd[k].shape), generator=g) * 0.01 for k in F4.down_keys(F4.LANE_LAYERS)}
        m1, _ = F4.fold_native(self.mR, deltas, None, "nearest")
        R = F4.realized_deltas(m1, self.mR, list(deltas))
        self.assertEqual(H.max_bit_diff(F4.fold_native(self.mR, R, None, "best")[0], m1)["max_bit_diff"], 0)
        self.assertEqual(H.max_bit_diff(F4.fold_native(self.mR, {k: 0.0 * r for k, r in R.items()}, None, "best")[0],
                                        self.mR)["max_bit_diff"], 0)
        l1 = F4.scale_lane_writes(self.lane, self.f0, F4.LANE_LAYERS, 1.0)
        self.assertEqual(H.max_bit_diff(l1, self.lane)["max_bit_diff"], 0)
        l0 = F4.scale_lane_writes(self.lane, self.f0, F4.LANE_LAYERS, 0.0)
        ids, am = self.gen[0]
        with torch.no_grad():
            d0 = (l0(ids, attention_mask=am).logits.float() - self.mR(ids, attention_mask=am).logits.float()).abs()
            d1 = (self.lane(ids, attention_mask=am).logits.float() - self.mR(ids, attention_mask=am).logits.float()).abs()
        self.assertLess(float(d0[am.bool()].max()), 1e-2)                     # alpha=0: stock function
        self.assertGreater(float(d1[am.bool()].max()), float(d0[am.bool()].max()))

    # -------------------------------------------------------------------------------------------- matching / GO
    def test_kl_match_minimax(self):
        ref = {"code": 0.0018, "prose": 0.0026}
        km = F4.kl_match_minimax(lambda a: {"code": 0.002 * a * a, "prose": 0.003 * a * a}, ref, tol=0.10)
        self.assertTrue(km["matched"], km)
        a_star = math.sqrt(2.0 / (0.002 / 0.0018 + 0.003 / 0.0026))
        self.assertLess(abs(km["alpha"] - a_star), 0.01)
        self.assertTrue(all(abs(r - 1.0) <= 0.10 for r in km["ratio"].values()))
        km2 = F4.kl_match_minimax(lambda a: {"code": 0.001 * a, "prose": 0.01 * a}, {"code": 0.001, "prose": 0.001})
        self.assertFalse(km2["matched"])                       # no overlapping operating point
        km3 = F4.kl_match_minimax(lambda a: {"code": 1e-5 * a, "prose": 1e-5 * a}, {"code": 0.01, "prose": 0.01},
                                  alpha_max=4.0)
        self.assertFalse(km3["matched"])
        self.assertIn("unreachable", km3["reason"])
        km4 = F4.kl_match_minimax(lambda a: {"code": a, "prose": a}, {"code": 0.0, "prose": 0.0})
        self.assertFalse(km4["matched"])

    def test_go_checks(self):
        g = F4.go_checks(0.50, 0.52, 0.30, -0.02, 0.004, 0.006, True)
        self.assertTrue(g["GO"], g)
        self.assertAlmostEqual(g["retained_fraction"], 0.20 / 0.22)
        self.assertFalse(F4.go_checks(0.45, 0.52, 0.30, -0.02, 0.004, 0.006, True)["GO"])    # retains 68%
        self.assertFalse(F4.go_checks(0.50, 0.52, 0.30, -0.06, 0.004, 0.006, True)["GO"])    # CI lower bound
        self.assertFalse(F4.go_checks(0.50, 0.52, 0.30, -0.02, 0.011, 0.006, True)["GO"])    # CodeKL
        self.assertFalse(F4.go_checks(0.50, 0.52, 0.30, -0.02, 0.004, 0.012, True)["GO"])    # ProseKL
        self.assertFalse(F4.go_checks(0.50, 0.52, 0.30, -0.02, 0.004, 0.006, False)["GO"])   # rollback
        g0 = F4.go_checks(0.50, 0.30, 0.30, 0.0, 0.0, 0.0, True)                              # lane has no gain
        self.assertIsNone(g0["retained_fraction"])
        self.assertFalse(g0["GO"])

    # -------------------------------------------------------------------------------------------- teacher / footprint
    def test_teacher_compile_persist_and_bit_exact_reload(self):
        res, m_init = F4.compile_teacher_lane(self.mR, self.mD, self.task, self.ret, self.gen[:1], self.gen[1:],
                                              add_kv=2, add_mlp=8, gn_steps=1, max_cg_iters=2, n_diag_probes=1,
                                              log=lambda _: None)
        self.assertEqual(sorted(res.fp32_deltas), sorted(f"L{l}.mlp.{b}" for l in F4.LANE_LAYERS for b in ("gate", "up", "down")))
        self.assertEqual(sum(v.numel() for v in res.fp32_deltas.values()), F4.lane_active_params(12, 8, 32))
        path = os.path.join(self.tmp, "teacher.pt")
        info = F4.save_teacher_payload(path, res, m_init, self.mR, {"add_kv": 2, "add_mlp": 8})
        self.assertEqual(info["n_delta_params"], F4.lane_active_params(12, 8, 32))
        pl = F4.load_teacher_payload(path)
        m_init2 = F4.rebuild_from_slices(self.mR, 2, 8, pl["m_init_slices"])
        self.assertEqual(H.max_bit_diff(m_init2, m_init)["max_bit_diff"], 0)
        lane2 = F4.fold_lane_deltas(m_init2, pl["fp32_deltas"], 1.0)
        self.assertEqual(H.max_bit_diff(lane2, res.model)["max_bit_diff"], 0)
        insp = F4.inspect_lane(res.model, self.mR, F4.LANE_LAYERS)
        self.assertTrue(insp["ok"], insp)

    def test_lane_verify_footprint_and_latency(self):
        out = tempfile.mkdtemp(dir=self.tmp)
        rep = F4.verify_lane_deployment(self.lane, self.mR, None, os.path.join(out, "lane"), out)
        self.assertTrue(rep["all_pass"], rep)
        ck_s = os.path.join(out, "stock")
        self.mR.save_pretrained(ck_s)
        sd = self.mR.state_dict()
        m_f, _ = F4.fold_native(self.mR, {k: torch.full(tuple(sd[k].shape), 1e-2) for k in F4.down_keys(F4.LANE_LAYERS)},
                                None, "nearest")
        ck_f = os.path.join(out, "fold")
        m_f.save_pretrained(ck_f)
        fs, fl, ff = F4.footprint(self.mR, ck_s), F4.footprint(self.lane, os.path.join(out, "lane")), F4.footprint(m_f, ck_f)
        self.assertEqual(ff["safetensors_bytes"], fs["safetensors_bytes"])
        self.assertEqual(ff["params"], fs["params"])
        self.assertGreater(fl["safetensors_bytes"], fs["safetensors_bytes"])
        self.assertEqual(fl["params"] - fs["params"], F4.lane_extra_params(self.mR.config, 2, 8))
        lat = F4.measure_latency(self.mR, self.gen, warmup=1, iters=2)
        self.assertEqual(lat["n_forwards"], 2 * len(self.gen))
        self.assertGreater(lat["ms_per_forward_median"], 0.0)

    def test_cli_defaults_and_guards(self):
        a = F4.parse_args([])
        self.assertEqual((a.n_eval, a.gn_steps, a.refine_steps), (512, 8, 2))
        self.assertEqual(a.rho_grid, [0.01, 0.1, 1.0, 10.0])
        self.assertEqual(a.arms, list(F4.ARM_ORDER))
        self.assertEqual(a.refine_blocks, ("down",))
        self.assertFalse(a.local_only)
        s = F4.parse_args(["--smoke"])
        self.assertEqual((s.n_eval, s.gn_steps, s.refine_steps), (8, 1, 1))
        for bad in (["--n-eval", "100"], ["--arms", "fold_gn"], ["--arms", "fold_gn,closed_form"],
                    ["--teacher-lane-dir", "a", "--teacher-deltas-pt", "b"], ["--refine-blocks", "q"],
                    ["--rho-grid", "-1"]):
            with self.assertRaises(SystemExit):
                F4.parse_args(bad)

    # -------------------------------------------------------------------------------------------- end to end
    def test_end_to_end_pipeline_on_toy_models(self):
        tok = FakeTok()
        lane_dir = os.path.join(self.tmp, "lane_ckpt")
        self.lane.save_pretrained(lane_dir)
        out = os.path.join(self.tmp, "e2e")
        rec = F4.main(["--smoke", "--device", "cpu", "--out-dir", out, "--teacher-lane-dir", lane_dir, "--add-mlp", "8"],
                      tok=tok, mR=copy.deepcopy(self.mR), mD=copy.deepcopy(self.mD), splits=fake_splits())
        tags = [F4.CF_TAG, "F4-FOLD-PLUS-GN1", "F4-STOCK-PLUS-GN1", F4.DIRECT_TAG]
        allow = set(F4.down_keys(F4.LANE_LAYERS))
        self.assertTrue(rec["teacher"]["verify"]["all_pass"], rec["teacher"]["verify"])
        self.assertEqual(rec["width_tax"]["lane_extra_params_measured"], rec["width_tax"]["lane_extra_params_formula"])
        self.assertGreater(rec["width_tax"]["lane_extra_bytes"], 0)
        self.assertIn(rec["closed_form"]["selection"]["rho"], (0.1, 1.0))
        for t in tags:
            self.assertIn(t, rec["rows"])
            v = rec["arms"][t]["verify"]
            self.assertTrue(v["all_pass"], {k: v[k] for k in ("standalone_gates", "outside_allowlist", "stock_shape", "xor")})
            self.assertEqual(v["reload_max_logit_diff"], 0.0)
            self.assertEqual(v["u16_rollback_max_bit_diff"], 0)
            self.assertEqual(v["xor"]["rollback_max_logit_diff"], 0.0)
            self.assertTrue(set(v["changed_tensors"]) <= allow, v["changed_tensors"])
            self.assertEqual(rec["footprint"][t]["safetensors_bytes"], rec["footprint"]["STOCK"]["safetensors_bytes"])
            self.assertEqual(rec["footprint"][t]["params"], rec["footprint"]["STOCK"]["params"])
            self.assertIn("kl_match", rec["arms"][t])
            self.assertTrue(rec["arms"][t]["alpha_curve"])
            self.assertIn(t, rec["go"])
            self.assertTrue(os.path.isfile(os.path.join(out, "deltas", f"{t}.pt")))
            self.assertTrue(os.path.isfile(os.path.join(out, f"ckpt_{t}", "rollback", "delta_u16.safetensors")))
        self.assertGreater(rec["arms"][F4.CF_TAG]["verify"]["n_changed_tensors"], 0)
        self.assertIn(f"{F4.CF_TAG} vs LANE (raw)", rec["comparisons"])
        self.assertIn(f"{F4.CF_TAG} vs DIRECT (raw)", rec["comparisons"])
        self.assertIn("recommendation", rec["verdict"])
        with open(os.path.join(out, "phaseF4_results.json")) as f:
            disk = json.load(f)
        self.assertEqual(sorted(disk["rows"]), sorted(rec["rows"]))
        self.assertTrue(os.path.isfile(os.path.join(out, "preds", "STOCK.json")))

        # compile branch: the teacher is compiled here and its fp32 deltas + m_init slices are persisted immediately ...
        out2 = os.path.join(self.tmp, "e2e_compile")
        rec2 = F4.main(["--smoke", "--device", "cpu", "--out-dir", out2, "--add-mlp", "8", "--arms", "closed_form",
                        "--no-donor-row"], tok=tok, mR=copy.deepcopy(self.mR), mD=copy.deepcopy(self.mD),
                       splits=fake_splits())
        self.assertEqual(rec2["teacher"]["source"], "compiled")
        pt = os.path.join(out2, "teacher_lane_fp32_deltas.pt")
        self.assertTrue(os.path.isfile(pt))
        self.assertTrue(rec2["arms"][F4.CF_TAG]["verify"]["all_pass"])
        # ... and reloading them reproduces the same teacher bit-exactly (identical item-level predictions)
        out3 = os.path.join(self.tmp, "e2e_reload")
        rec3 = F4.main(["--smoke", "--device", "cpu", "--out-dir", out3, "--add-mlp", "8", "--arms", "closed_form",
                        "--no-donor-row", "--teacher-deltas-pt", pt], tok=tok, mR=copy.deepcopy(self.mR),
                       mD=copy.deepcopy(self.mD), splits=fake_splits())
        self.assertEqual(rec3["teacher"]["m_init_source"], "m_init_slices (bit-exact)")
        self.assertEqual(rec3["rows"][F4.TEACHER_TAG]["eval"], rec2["rows"][F4.TEACHER_TAG]["eval"])
        self.assertEqual(rec3["rows"][F4.TEACHER_TAG]["match_kl"], rec2["rows"][F4.TEACHER_TAG]["match_kl"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
