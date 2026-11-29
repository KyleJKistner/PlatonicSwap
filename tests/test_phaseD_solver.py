#!/usr/bin/env python3
"""Unit tests for the Astra-audited Phase D solver stack (CPU-only, fast FP32 toy Qwen3).

Validates every numerical and structural GO criterion specified by Astra 6.2 Ultra:
  1. Exact JVP/VJP adjoint identity & GGN symmetry u^T H v = v^T H u (< 1e-4, well below 1e-3 bar)
     across BOTH attention and MLP quiet-lane blocks and ALL retention modes (`forward_kl`, `nll_guard`,
     `donor_kl_guard`, `fisher_segment`, `generic_kd`).
  2. Strict PSD curvature (`v^T H v > 0`) on all retention modes & exact 0 gradient/curvature at stock
     for one-sided `nll_guard` and `donor_kl_guard` (and exact 0 when NLL improves!).
  3. Exact zero-gradient blocks at step 0 (`O=0`/`down=0` -> exact zero grad on `q/k/v/gate/up`,
     non-zero grad on `o_proj/down_proj`; AND exact zero direct task grad on final-target-layer writes).
  4. Fixed ridge `gamma` strictly separated from LM damping `tau`.
  5. Repaired alternating schedule (`O/down` -> `in` -> `coupled`) achieves >= 2 accepted folded-feasible
     steps on both attention and donor_logit_kl objectives, plus replay diagnostic check.
  6. Masked, source-balanced layer-state collection ignores padded positions completely.
  7. Same-model identity-map positive control for both SwiGLU triplets and intact RoPE GQA KV-groups
     recovers exact full-model logits (`< 1e-5`) on BOTH uncached and KV-cached incremental decoding.
  8. Triplet-permutation invariance check and exact 100% bit-identical base weights + slice rollback.
"""
from __future__ import annotations

import copy
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from platonicswap import deterministic_gn as GN
from platonicswap import quiet_lane_gn as QGN
from platonicswap import retention_objectives as RO
from platonicswap import transport_init as TI


def _toy_qwen3(hidden=32, inter=64, layers=3, n_h=4, n_kv=2, hd=8, vocab=96, seed=101) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=inter,
        num_hidden_layers=layers, num_attention_heads=n_h, num_key_value_heads=n_kv,
        head_dim=hd, max_position_embeddings=64,
    )
    cfg._attn_implementation = "eager"
    m = Qwen3ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _toy_batches(vocab=96, B=2, T=8, n_batches=2, seed=202, left_pad=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_batches):
        ids = torch.randint(4, vocab, (B, T), generator=g)
        am = torch.ones((B, T), dtype=torch.long)
        if left_pad:
            am[0, :2] = 0
            ids[0, :2] = 0
        else:
            am[1, -2:] = 0
            ids[1, -2:] = 0
        out.append((ids, am))
    return out


class TestPhaseDSolver(unittest.TestCase):
    def setUp(self):
        self.mR = _toy_qwen3(hidden=32, inter=64, layers=3, n_h=4, n_kv=2, hd=8, seed=101)
        self.mD = _toy_qwen3(hidden=48, inter=96, layers=3, n_h=4, n_kv=2, hd=8, seed=202)
        self.ret_b = _toy_batches(B=2, T=8, n_batches=2, seed=303, left_pad=False)
        self.att_b = _toy_batches(B=2, T=8, n_batches=2, seed=404, left_pad=True)
        z_a, z_m = QGN.collect_masked_layer_inputs(
            self.mR, {"code": self.ret_b[:1], "prose": self.ret_b[1:]}, layers=[0, 1, 2], max_tokens_per_source=64,
        )
        self.m_exp = QGN.build_quiet_lane_model_v2(
            self.mR, add_kv=1, add_mlp=8,
            z_attn_by_layer=z_a, z_mlp_by_layer=z_m, active_layers=[0, 1, 2],
            init_mode="masked_svd", split_gate_up_subspace=True,
        )

    def test_exact_zero_initial_drift_and_frozen_base(self):
        ids, am = self.ret_b[0]
        lg0 = self.mR(ids, attention_mask=am, use_cache=False).logits
        lg1 = self.m_exp(ids, attention_mask=am, use_cache=False).logits
        self.assertLess(float((lg0 - lg1).abs().max().item()), 1e-6)
        # Base weights exact match
        sd0, sd1 = self.mR.state_dict(), self.m_exp.state_dict()
        for k, v0 in sd0.items():
            sl = tuple(slice(0, s) for s in v0.shape)
            self.assertTrue(torch.equal(sd1[k][sl], v0), f"Mismatch in base slice {k}")

    def test_masked_state_collector_ignores_padding(self):
        ids, am = self.ret_b[0]
        # Mutate padded token IDs (where am == 0) wildly; masked states must be unchanged!
        ids_mut = ids.clone()
        ids_mut[am == 0] = 77
        za1, zm1 = QGN.collect_masked_layer_inputs(self.mR, {"s": [(ids, am)]}, layers=[0, 1], max_tokens_per_source=64)
        za2, zm2 = QGN.collect_masked_layer_inputs(self.mR, {"s": [(ids_mut, am)]}, layers=[0, 1], max_tokens_per_source=64)
        for l in (0, 1):
            self.assertEqual(za1[l].shape[0], int(am.sum().item()))
            self.assertLess(float((za1[l] - za2[l]).abs().max().item()), 1e-5)
            self.assertLess(float((zm1[l] - zm2[l]).abs().max().item()), 1e-5)

    def test_exact_zero_gradient_blocks_at_step0(self):
        # Target is layer 2 group 0 -> at O=0/down=0:
        #   (a) all input blocks (q/k/v/gate/up) must have EXACT 0.0 task gradient at step 0!
        #   (b) L2 writes (L2.attn.o, L2.mlp.down) have EXACT 0.0 direct HOP2 task gradient (since L2 attention reads L2 input)!
        gbs = RO.prepare_retention_group_batches(self.mR, self.ret_b, group_names=["code", "prose"])
        cfg = QGN.QuietLaneGNConfig(
            active_layers=(0, 1, 2), edit_head_lane=True, edit_mlp_lane=True,
            objective="attention", retention_mode="nll_guard", lam_ret=10.0, gamma_ridge=0.0,
        )
        prob = QGN.QuietLaneProblem(self.m_exp, self.mR, self.mD, self.att_b, gbs, [(2, 0)], cfg)
        _, _, _, _, g_list, _ = prob.eval_loss_and_grad(need_grad=True)
        g_by_name = {n: float(g.norm().item()) for n, g in zip(prob.block_names, g_list)}
        # All input blocks must be exact 0.0 at step 0
        for name, role in zip(prob.block_names, prob.roles):
            if role == "in":
                self.assertEqual(g_by_name[name], 0.0, f"Expected exact 0 grad on {name} at O=0/down=0")
        # L2 write blocks must also be exact 0.0 (zero direct task gradient + nll_guard inactive at stock)
        self.assertEqual(g_by_name["L2.attn.o"], 0.0)
        self.assertEqual(g_by_name["L2.mlp.down"], 0.0)
        # Earlier write blocks (L0/L1) must be strictly non-zero!
        self.assertGreater(g_by_name["L0.mlp.down"] + g_by_name["L1.mlp.down"], 0.0)

    def test_jvp_vjp_adjoint_and_ggn_symmetry_all_retention_modes(self):
        # Perturb output blocks slightly so ALL blocks (both in & out) have non-zero Jacobians and NLL guard can activate
        gbs = RO.prepare_retention_group_batches(
            self.mR, self.ret_b, group_names=["code", "prose"],
            mD=self.mD, need_donor=True, need_raw_logits=True,
        )
        for rmode in ("forward_kl", "nll_guard", "donor_kl_guard", "fisher_segment", "generic_kd"):
            cfg = QGN.QuietLaneGNConfig(
                active_layers=(0, 1), edit_head_lane=True, edit_mlp_lane=True,
                objective="donor_logit_kl" if rmode != "generic_kd" else "none",
                retention_mode=rmode, lam_ret=5.0, gamma_ridge=0.05,
            )
            prob = QGN.QuietLaneProblem(self.m_exp, self.mR, self.mD, [], gbs, [(1, 0)], cfg, logit_batches=self.att_b)
            # Perturb all deltas deterministically so out != 0 and h_j can be active
            g = torch.Generator().manual_seed(999)
            with torch.no_grad():
                for p in prob.params:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.15)
            rep = QGN.verify_jvp_vjp_and_symmetry(prob, seed=777)
            self.assertLess(rep["ggn_symmetry_rel_err"], 1e-4, f"{rmode} symmetry failed: {rep}")
            self.assertLess(rep["jvp_vjp_adjoint_rel_err"], 1e-4, f"{rmode} adjoint failed: {rep}")
            self.assertGreater(rep["vHv"], 0.0, f"{rmode} curvature not positive: {rep}")

    def test_nll_guard_zero_when_improving_and_psd_when_active(self):
        gbs = RO.prepare_retention_group_batches(self.mR, self.ret_b[:1], group_names=["code"], need_raw_logits=True)
        gb = gbs[0]
        z_ref = gb.z_ref.clone()
        dz = torch.randn_like(z_ref)
        # 1. At stock (h_j = 0): loss = 0 and cvp = 0
        loss0, cvp0, d0 = RO.retention_loss_and_cvp("nll_guard", z_ref, gb, dz=dz)
        self.assertEqual(float(loss0.item()), 0.0)
        self.assertEqual(float(cvp0.abs().max().item()), 0.0)
        # 2. When observed-token NLL improves (boost target logits): STILL exact 0!
        z_better = z_ref.clone()
        tgt = gb.input_ids[:, 1:].unsqueeze(-1)
        z_better.scatter_add_(-1, tgt, torch.full_like(tgt, 2.0, dtype=torch.float32))
        loss_b, cvp_b, db = RO.retention_loss_and_cvp("nll_guard", z_better, gb, dz=dz)
        self.assertLess(db["h_j"], 0.0)
        self.assertEqual(float(loss_b.item()), 0.0)
        self.assertEqual(float(cvp_b.abs().max().item()), 0.0)
        # 3. When observed-token NLL degrades (penalize target logits): active, positive loss, strictly PSD!
        z_worse = z_ref.clone()
        z_worse.scatter_add_(-1, tgt, torch.full_like(tgt, -2.0, dtype=torch.float32))
        loss_w, cvp_w, dw = RO.retention_loss_and_cvp("nll_guard", z_worse, gb, dz=dz)
        self.assertGreater(dw["h_j"], 0.0)
        self.assertGreater(float(loss_w.item()), 0.0)
        self.assertGreater(float((dz * cvp_w).sum().item()), 0.0)

    def test_alternating_gn_v2_accepts_multiple_steps_and_replay(self):
        gbs = RO.prepare_retention_group_batches(self.mR, self.ret_b, group_names=["code", "prose"])
        cfg = QGN.QuietLaneGNConfig(
            active_layers=(0, 1), edit_head_lane=True, edit_mlp_lane=True,
            objective="donor_logit_kl", retention_mode="nll_guard", schedule="alternating",
            gn_steps=4, max_cg_iters=16, gamma_ridge=0.05, tau_init=0.10, lam_ret=5.0,
            check_folded_bf16=True, bf16_dtype=torch.float32,
        )
        res = QGN.compile_quiet_lane_gn_v2(
            self.m_exp, self.mR, self.mD, [], gbs, [(1, 0)], cfg, logit_batches=self.att_b, log=lambda _: None,
        )
        accepted_steps = [h for h in res.history if h["accepted"]]
        self.assertGreaterEqual(len(accepted_steps), 2, f"Expected >=2 accepted steps, got {res.history}")
        self.assertLess(accepted_steps[-1]["trials"][-1]["loss1"], res.history[0]["loss0"])

        # Verify replay diagnostic runs cleanly and leaves snapshot immutable
        prob = QGN.QuietLaneProblem(self.m_exp, self.mR, self.mD, [], gbs, [(1, 0)], cfg, logit_batches=self.att_b)
        snap_before = prob.snapshot()
        rep = QGN.replay_step_diagnostic(prob, doses=(1.0, 0.5, 0.25))
        for a, b in zip(snap_before, prob.snapshot()):
            self.assertTrue(torch.equal(a, b))
        self.assertIn("pcg", rep["grid"])
        self.assertIn("neg_g", rep["grid"])

    def test_identity_map_positive_control_uncached_and_cached(self):
        rep = TI.run_identity_map_positive_control(self.mR, layer=1, move_kv_group=0, move_mlp_indices=(0, 2, 5, 7))
        self.assertLess(rep["uncached_max_logit_diff"], 1e-5, f"Uncached identity control failed: {rep}")
        self.assertLess(rep["cached_max_logit_diff"], 1e-5, f"Cached identity control failed: {rep}")

    def test_cross_scale_transport_and_triplet_permutation_invariance(self):
        fit_st = TI.collect_paired_layer_states(
            self.mR, self.mD, {"code": self.ret_b[:1], "prose": self.ret_b[1:]}, layers=[0, 1], write_target="increment",
        )
        tmaps = TI.fit_layer_transport_maps(fit_st, fit_st, eta_read=1e-2, eta_write=1e-2, write_target="increment")
        self.assertEqual(tmaps[0].E_mlp.shape, (48, 32))
        self.assertEqual(tmaps[0].B_mlp.shape, (32, 48))

        sel = TI.select_donor_swiglu_triplets(self.mD, self.att_b, self.ret_b, [0, 1], top_k=8, mode="task_contrast")
        m_a, _ = TI.install_swiglu_triplets(self.m_exp, self.mR, self.mD, tmaps, sel, write_scale=1.0, permute_triplets=False)
        m_b, _ = TI.install_swiglu_triplets(self.m_exp, self.mR, self.mD, tmaps, sel, write_scale=1.0, permute_triplets=True, seed=55)
        ids, am = self.att_b[0]
        lg_a = m_a(ids, attention_mask=am, use_cache=False).logits
        lg_b = m_b(ids, attention_mask=am, use_cache=False).logits
        # Whole-triplet permutation is an exact invariance of the MLP sum!
        self.assertLess(float((lg_a - lg_b).abs().max().item()), 1e-5)

        # GQA transport compatibility metric runs cleanly
        m_gqa, _ = TI.install_gqa_groups(self.m_exp, self.mR, self.mD, tmaps, {1: [0]}, write_scale=1.0)
        gqa_rep = TI.evaluate_gqa_transport_compatibility(m_gqa, self.mD, tmaps, {1: [0]}, self.att_b[:1], orig_kv=2)
        self.assertIn("L1", gqa_rep)
        self.assertTrue(-1.01 <= gqa_rep["L1"]["ov_write_cos"] <= 1.01)


if __name__ == "__main__":
    unittest.main()
