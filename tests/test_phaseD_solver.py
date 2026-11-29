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
  9. Solver speedup A (exact frozen-prefix / suffix cache): use_prefix_cache=True vs False parity (< 1e-5) of loss,
     gradient, logit JVP (shifted / last / full), attention-score JVP and GGN-VP for BOTH objectives with a frozen
     prefix (L_start = 2 > 0) and targets that end before the last layer (L_end = 3 < 4); cached residual vs the full
     forward (< 1e-6); late-wrapped lower layers (SeamProblem pattern), legacy-signature hook overrides and the
     LoRAProblem baseline (empty `wrapped`) stay exact; visible, exact fallbacks.
 10. Solver speedup B (jvp_mode): forward_ad and double_reverse meet the < 1e-4 adjoint / symmetry bar and agree;
     FP32 central_fd only gets a sanity bound (rounding-limited, never chosen by "auto"); benchmark helper smoke test.
 11. Perf speedups (quiet_lane_gn docstring items 9-12): single_pass_ggn=True vs False parity (< 1e-5) of exact_ggn_vp
     for attention AND donor_logit_kl x all 5 retention modes x both guard granularities x dense / multi-chunk, at a
     forced-active point and at stock (guards on their boundary); fallbacks to the two-pass path; curvature-only
     retention CVP == full CVP (< 1e-6, also with the stock reference / donor stripped where unused); streamed-head CVP
     == logit-space CVP; routing-weight cache exact; reusable folded workspace bit-identical to a fresh deepcopy
     (incl. an OVERLAPPING fold region) with exact folded-loss parity, also end to end in compile; batched _dot_list ==
     per-block Python sum; verify_jvp_vjp_and_symmetry < 1e-5 on the single-pass path; CUDA TF32 scope.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from platonicswap import deterministic_gn as GN
from platonicswap import quiet_lane_gn as QGN
from platonicswap import retention_objectives as RO
from platonicswap import transport_init as TI

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def _random_group_batch(B=3, T=11, V=37, seed=0, margin=0.0, weight=0.4):
    """Tiny random RetentionGroupBatch with every cache populated (padding on two rows)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (B, T), generator=g)
    am = torch.ones((B, T), dtype=torch.long)
    am[1, -3:] = 0
    am[2, :2] = 0
    zr = torch.randn((B, T - 1, V), generator=g)
    zd = zr + 0.7 * torch.randn((B, T - 1, V), generator=g)
    lpr, lpd = torch.log_softmax(zr, -1), torch.log_softmax(zd, -1)
    vm = RO.valid_next_mask(am)
    ce = -lpr.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    dce = -(lpd.exp() * lpr).sum(-1)
    gb = RO.RetentionGroupBatch(
        input_ids=ids, attention_mask=am, group_name="g", weight=weight, margin=margin,
        z_ref=zr, lp_ref=lpr, nll_ref_mean=float(ce[vm].mean()), z_donor=zd, lp_donor=lpd,
        dkl_ref_mean=float(dce[vm].mean()), n_valid=int(vm.sum()), ce_ref_tok=ce, dce_ref_tok=dce,
    )
    return gb, g


class TestPhaseDStage2Repairs(unittest.TestCase):
    """Stage 2 repairs: memory-chunked retention path, token-granular one-sided guard, KL-matching helpers."""

    MODES = ("forward_kl", "nll_guard", "donor_kl_guard", "fisher_segment", "generic_kd")

    @staticmethod
    def _loss_grad_cvp(mode, z0, gb, dz, gran, chunk):
        z = z0.clone().requires_grad_(True)
        loss, cvp, diag = RO.retention_loss_and_cvp(mode, z, gb, dz=dz, guard_granularity=gran, chunk_elems=chunk)
        if loss.requires_grad:
            (g,) = torch.autograd.grad(loss, z, allow_unused=True)
        else:
            g = None
        return float(loss.detach().item()), (torch.zeros_like(z0) if g is None else g), cvp, diag

    def test_chunked_retention_matches_dense_all_modes(self):
        gb, g = _random_group_batch()
        z0 = gb.z_ref + 0.5 * torch.randn(gb.z_ref.shape, generator=g)
        dz = torch.randn(gb.z_ref.shape, generator=g)
        B, _, V = gb.z_ref.shape
        for mode in self.MODES:
            for gran in ("group", "token"):
                L0, g0, c0, d0 = self._loss_grad_cvp(mode, z0, gb, dz, gran, None)          # legacy dense
                for chunk in (B * V, 3 * B * V, 10 ** 9):                                   # 1-pos, 3-pos, 1 chunk
                    L1, g1, c1, d1 = self._loss_grad_cvp(mode, z0, gb, dz, gran, chunk)
                    tag = f"{mode}/{gran}/chunk={chunk}"
                    self.assertLess(abs(L1 - L0), 1e-6 * max(abs(L0), 1.0), tag)
                    self.assertLess(float((g1 - g0).abs().max()), 1e-6 * max(float(g0.abs().max()), 1e-6), tag)
                    self.assertLess(float((c1 - c0).abs().max()), 1e-5 * max(float(c0.abs().max()), 1e-6), tag)
                    self.assertEqual(set(d1.keys()), set(d0.keys()), tag)
                    for k in d0:
                        self.assertAlmostEqual(d1[k], d0[k], places=5, msg=f"{tag} diag {k}")
        # Chunk slicing covers every position exactly once
        sl = RO.chunk_slices(10, 3, 37, 3 * 37 * 4)
        self.assertEqual([s.start for s in sl], [0, 4, 8])
        self.assertEqual(sl[-1].stop, 10)

    def test_chunked_path_in_solver_matches_dense(self):
        mR = _toy_qwen3(seed=101)
        mD = _toy_qwen3(hidden=48, inter=96, seed=202)
        ret_b = _toy_batches(seed=303)
        gbs = RO.prepare_retention_group_batches(mR, ret_b, group_names=["code", "prose"], mD=mD,
                                                 need_donor=True, need_raw_logits=True)
        z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"c": ret_b[:1], "p": ret_b[1:]}, layers=[0, 1], max_tokens_per_source=64)
        m_exp = QGN.build_quiet_lane_model_v2(mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a, z_mlp_by_layer=z_m, active_layers=[0, 1])
        att_b = _toy_batches(seed=404, left_pad=True)
        for rmode, gran in (("fisher_segment", "group"), ("nll_guard", "token"), ("generic_kd", "token")):
            outs = []
            for chunk in (0, 2 * 96 * 2):
                cfg = QGN.QuietLaneGNConfig(
                    active_layers=(0, 1), objective="none" if rmode == "generic_kd" else "donor_logit_kl",
                    retention_mode=rmode, lam_ret=3.0, guard_granularity=gran, ret_chunk_elems=chunk,
                )
                prob = QGN.QuietLaneProblem(m_exp, mR, mD, [], gbs, [(1, 0)], cfg, logit_batches=att_b)
                gen = torch.Generator().manual_seed(5)
                with torch.no_grad():
                    for p in prob.params:
                        p.copy_(torch.randn(p.shape, generator=gen) * 0.15)
                tot, _, ret, _, g_list, _ = prob.eval_loss_and_grad(need_grad=True)
                idxs = prob.active_indices("all")
                v = [torch.randn(prob.params[i].shape, generator=gen) for i in idxs]
                hv = prob.exact_ggn_vp(idxs, v)
                outs.append((tot, ret, g_list, hv))
            (t0, r0, g0, h0), (t1, r1, g1, h1) = outs
            self.assertGreater(r0, 0.0, rmode)
            self.assertAlmostEqual(t0, t1, places=6, msg=rmode)
            for a, b in zip(g0 + h0, g1 + h1):
                self.assertLess(float((a - b).abs().max()), 1e-5 * max(float(a.abs().max()), 1e-6), rmode)

    def test_token_nll_guard_binds_where_group_guard_cancels(self):
        gb, g = _random_group_batch(seed=7)
        vm = RO.valid_next_mask(gb.attention_mask)
        tgt = gb.input_ids[:, 1:].unsqueeze(-1)
        dz = torch.randn(gb.z_ref.shape, generator=g)
        # Regress half the valid tokens a little, improve the other half a lot -> group-mean NLL delta < 0.
        bump = torch.where(torch.rand(vm.shape, generator=g) < 0.5, torch.tensor(-0.5), torch.tensor(3.0))
        z_mix = gb.z_ref.clone()
        z_mix.scatter_add_(-1, tgt, bump.unsqueeze(-1))
        for chunk in (None, 37 * 3 * 2):
            lg, cg, dg = RO.retention_loss_and_cvp("nll_guard", z_mix, gb, dz=dz, guard_granularity="group", chunk_elems=chunk)
            lt, ct, dt = RO.retention_loss_and_cvp("nll_guard", z_mix, gb, dz=dz, guard_granularity="token", chunk_elems=chunk)
            # Legacy group guard: inactive (cancellation) -> exact 0 loss and curvature: the Stage-2 "ret=0.0000" failure.
            self.assertLess(dg["h_j"], 0.0)
            self.assertEqual(float(lg.item()), 0.0)
            self.assertEqual(float(cg.abs().max().item()), 0.0)
            # Token guard: binds on the regressing tokens, strictly PSD, curvature only on active tokens.
            self.assertGreater(float(lt.item()), 0.0)
            self.assertGreater(dt["active"], 0.1)
            self.assertLess(dt["active"], 0.9)
            self.assertGreater(float((dz * ct).sum().item()), 0.0)
            improved = (bump > 0) | ~vm
            self.assertEqual(float(ct[improved].abs().max().item()), 0.0)
            # Exact 0 loss/grad/curvature at stock and when every token improves (one-sided).
            for z_c in (gb.z_ref.clone(), gb.z_ref.clone().scatter_add_(-1, tgt, torch.full_like(tgt, 2.0, dtype=torch.float32))):
                zz = z_c.clone().requires_grad_(True)
                l0, c0, _ = RO.retention_loss_and_cvp("nll_guard", zz, gb, dz=dz, guard_granularity="token", chunk_elems=chunk)
                self.assertEqual(float(l0.item()), 0.0)
                self.assertEqual(float(c0.abs().max().item()), 0.0)
                if l0.requires_grad:
                    (gz,) = torch.autograd.grad(l0, zz)
                    self.assertEqual(float(gz.abs().max().item()), 0.0)

    def test_token_guard_cvp_is_exact_hessian(self):
        gb, g = _random_group_batch(seed=11)
        z0 = gb.z_ref + 0.6 * torch.randn(gb.z_ref.shape, generator=g)
        dz = torch.randn(gb.z_ref.shape, generator=g)
        for mode in ("nll_guard", "donor_kl_guard"):
            z = z0.clone().requires_grad_(True)
            loss, cvp, diag = RO.retention_loss_and_cvp(mode, z, gb, dz=dz, guard_granularity="token")
            self.assertGreater(diag["active"], 0.0)
            (gz,) = torch.autograd.grad(loss, z, create_graph=True)
            (hvp,) = torch.autograd.grad((gz * dz).sum(), z)
            # CE Hessian (observed or donor target) is F(p), so the active-token curvature is the exact Hessian.
            self.assertLess(float((hvp - cvp).abs().max()), 1e-5 * float(hvp.abs().max()), mode)

    def test_token_guard_ggn_symmetry_in_solver(self):
        mR = _toy_qwen3(seed=101)
        mD = _toy_qwen3(hidden=48, inter=96, seed=202)
        ret_b = _toy_batches(seed=303)
        gbs = RO.prepare_retention_group_batches(mR, ret_b, group_names=["code", "prose"], mD=mD, need_donor=True)
        z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"c": ret_b[:1], "p": ret_b[1:]}, layers=[0, 1], max_tokens_per_source=64)
        m_exp = QGN.build_quiet_lane_model_v2(mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a, z_mlp_by_layer=z_m, active_layers=[0, 1])
        for rmode in ("nll_guard", "donor_kl_guard", "generic_kd"):
            cfg = QGN.QuietLaneGNConfig(active_layers=(0, 1), objective="none", retention_mode=rmode,
                                        lam_ret=5.0, guard_granularity="token")
            prob = QGN.QuietLaneProblem(m_exp, mR, mD, [], gbs, [(1, 0)], cfg)
            gen = torch.Generator().manual_seed(999)
            with torch.no_grad():
                for p in prob.params:
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.15)
            rep = QGN.verify_jvp_vjp_and_symmetry(prob, seed=777)
            self.assertLess(rep["ggn_symmetry_rel_err"], 1e-4, f"{rmode}: {rep}")
            self.assertGreater(rep["vHv"], 0.0, f"{rmode}: {rep}")

    def test_fold_scaled_deltas_and_kl_match_alpha(self):
        mR = _toy_qwen3(seed=101)
        ret_b = _toy_batches(seed=303)
        gbs = RO.prepare_retention_group_batches(mR, ret_b, group_names=["code", "prose"])
        z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"c": ret_b[:1], "p": ret_b[1:]}, layers=[0, 1], max_tokens_per_source=64)
        m_exp = QGN.build_quiet_lane_model_v2(mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a, z_mlp_by_layer=z_m, active_layers=[0, 1])
        cfg = QGN.QuietLaneGNConfig(active_layers=(0, 1), objective="donor_logit_kl", retention_mode="forward_kl",
                                    gn_steps=3, max_cg_iters=8, check_folded_bf16=False)
        res = QGN.compile_quiet_lane_gn_v2(m_exp, mR, _toy_qwen3(hidden=48, inter=96, seed=202), [], gbs, [(1, 0)], cfg,
                                           logit_batches=_toy_batches(seed=404, left_pad=True), log=lambda _: None)
        m1 = QGN.fold_scaled_deltas(m_exp, res.fp32_deltas, 1.0)
        for (k, a), b in zip(res.model.state_dict().items(), m1.state_dict().values()):
            self.assertTrue(torch.equal(a, b), f"alpha=1 fold differs from compiled model at {k}")
        m0 = QGN.fold_scaled_deltas(m_exp, res.fp32_deltas, 0.0)
        for a, b in zip(m_exp.state_dict().values(), m0.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        ids, am = ret_b[0]
        self.assertLess(float((m0(ids, attention_mask=am).logits - mR(ids, attention_mask=am).logits).abs().max()), 1e-5)
        # Bisection on a monotone KL(alpha) = 0.01 alpha^2 curve
        km = QGN.kl_match_alpha(lambda a: 0.01 * a * a, target=0.0049, tol=0.05)
        self.assertTrue(km["matched"])
        self.assertLess(abs(km["kl"] - 0.0049) / 0.0049, 0.05)
        self.assertLess(abs(km["alpha"] - 0.7), 0.03)
        km_hi = QGN.kl_match_alpha(lambda a: 0.01 * a * a, target=0.02, tol=0.05)
        self.assertTrue(km_hi["matched"])
        self.assertGreater(km_hi["alpha"], 1.0)
        km_fail = QGN.kl_match_alpha(lambda a: 0.001 * a, target=0.02, tol=0.05, alpha_hi=2.0)
        self.assertFalse(km_fail["matched"])
        self.assertEqual(km_fail["alpha"], 2.0)


def _perturb(prob, seed: int, scale: float = 0.15) -> None:
    """Deterministic non-zero point so every block (in and out) has a non-zero Jacobian."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in prob.params:
            p.copy_(torch.randn(tuple(p.shape), generator=gen) * scale)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max()) / max(float(a.abs().max()), float(b.abs().max()), 1e-12)


class TestSolverSpeedups(unittest.TestCase):
    """Speedup A (exact frozen-prefix / suffix cache) and Speedup B (JVP engine) on a 5-layer toy: lane in L2-L3 (frozen
    prefix L0-L1, so L_start = 2 > 0), targets at L1 (below the lane), L2 and L3 (L_end = 3 < 4 = last layer)."""

    LAYERS = 5
    ACTIVE = (2, 3)
    TARGETS = [(1, 0), (2, 1), (3, 1)]

    def setUp(self):
        self.mR = _toy_qwen3(layers=self.LAYERS, seed=111)
        self.mD = _toy_qwen3(hidden=48, inter=96, layers=self.LAYERS, seed=222)
        self.ret_b = _toy_batches(B=2, T=8, n_batches=2, seed=303, left_pad=False)
        self.att_b = _toy_batches(B=2, T=8, n_batches=2, seed=404, left_pad=True)
        z_a, z_m = QGN.collect_masked_layer_inputs(self.mR, {"code": self.ret_b[:1], "prose": self.ret_b[1:]},
                                                   layers=list(self.ACTIVE), max_tokens_per_source=64)
        self.m_exp = QGN.build_quiet_lane_model_v2(self.mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a,
                                                   z_mlp_by_layer=z_m, active_layers=list(self.ACTIVE))
        self.gbs = RO.prepare_retention_group_batches(self.mR, self.ret_b, group_names=["code", "prose"], mD=self.mD,
                                                      need_donor=True, need_raw_logits=True)

    # ---------------------------------------------------------------- helpers
    def _cfg(self, objective, use_pc, **kw):
        base = dict(active_layers=self.ACTIVE, edit_head_lane=True, edit_mlp_lane=True, objective=objective,
                    retention_mode="forward_kl", lam_ret=3.0, gamma_ridge=0.05, use_prefix_cache=use_pc)
        base.update(kw)
        return QGN.QuietLaneGNConfig(**base)

    def _prob(self, objective, use_pc, seed=7, cls=QGN.QuietLaneProblem, **kw):
        prob = cls(self.m_exp, self.mR, self.mD, self.att_b if objective == "attention" else [], self.gbs,
                   self.TARGETS, self._cfg(objective, use_pc, **kw),
                   logit_batches=self.att_b if objective == "donor_logit_kl" else None)
        _perturb(prob, seed)
        return prob

    def _close(self, a, b, tol=1e-5, msg=None):
        a, b = a.detach().float(), b.detach().float()
        self.assertEqual(tuple(a.shape), tuple(b.shape), msg)
        if b.numel() == 0:
            return
        self.assertLess(float((a - b).abs().max()), tol * max(1.0, float(b.abs().max())), msg)

    def _scores_close(self, a, b, msg=None):
        """Attention scores carry -1e9 causal / pad masks: same mask, then compare the unmasked entries."""
        valid = b > -1e8
        self.assertTrue(torch.equal(valid, a > -1e8), msg)
        self._close(a[valid], b[valid], msg=msg)

    def _probe(self, prob, seed):
        gen = torch.Generator().manual_seed(seed)
        return [torch.randn(tuple(prob.params[i].shape), generator=gen) for i in prob.active_indices("all")]

    def _assert_loss_grad_parity(self, r1, r0, names):
        for k in range(4):                                                   # total, task, ret, reg
            self.assertAlmostEqual(r1[k], r0[k], delta=1e-5 * max(1.0, abs(r0[k])))
        for name, a, b in zip(names, r1[4], r0[4]):
            self._close(a, b, msg=name)

    # ---------------------------------------------------------------- Speedup A
    def test_prefix_cache_parity_attention_objective(self):
        on, off = self._prob("attention", True), self._prob("attention", False)
        r1, r0 = on.eval_loss_and_grad(need_grad=True), off.eval_loss_and_grad(need_grad=True)
        self._assert_loss_grad_parity(r1, r0, on.block_names)
        self.assertGreater(r0[1], 0.0)
        self.assertGreater(r0[2], 0.0)
        info = on.prefix_cache_info()
        self.assertTrue(info["enabled"], info)
        self.assertEqual((info["start"], info["att_start"], info["att_end"], info["n_layers"]), (2, 1, 3, 5), info)
        self.assertEqual(info["n_entries"], len(self.att_b) + len(self.gbs), info)
        self.assertLess(info["selfcheck_max_abs"], 1e-5, info)
        self.assertFalse(off.prefix_cache_info()["enabled"])
        idxs = on.active_indices("all")
        v = self._probe(on, 11)
        for bi, (ids, am) in enumerate(self.att_b):
            pfx = on.prefix_cache_for("att", bi)
            self.assertEqual((pfx.kind, pfx.start, pfx.stop), ("att", 1, 2))    # L3 = last target: only its norm runs
            p1, t1 = on.exact_jvp_att_scores(ids, am, idxs, v, prefix_cache=pfx)
            p0, t0 = off.exact_jvp_att_scores(ids, am, idxs, v)
            self.assertEqual(sorted(p1), [1, 2, 3])
            for l in (1, 2, 3):
                self._scores_close(p1[l], p0[l], msg=f"att batch {bi} L{l} primal")
                self._close(t1[l], t0[l], msg=f"att batch {bi} L{l} tangent")
            self.assertGreater(float(t0[3].abs().max()), 0.0)
        for bi, gb in enumerate(self.gbs):
            pfx = on.prefix_cache_for("ret", bi)
            self.assertEqual((pfx.kind, pfx.start, pfx.stop), ("ret", 2, 4))
            for mode in ("shifted", "last", "full"):
                p1, t1 = on.exact_jvp_logits(gb.input_ids, gb.attention_mask, idxs, v, slice_mode=mode,
                                             prefix_cache=pfx)
                p0, t0 = off.exact_jvp_logits(gb.input_ids, gb.attention_mask, idxs, v, slice_mode=mode)
                self._close(p1, p0, msg=f"ret batch {bi} {mode} primal")
                self._close(t1, t0, msg=f"ret batch {bi} {mode} tangent")
                self.assertGreater(float(t0.abs().max()), 0.0)
        for name, a, b in zip(on.block_names, on.exact_ggn_vp(idxs, v), off.exact_ggn_vp(idxs, v)):
            self._close(a, b, msg=name)

    def test_prefix_cache_parity_donor_logit_kl_objective(self):
        on, off = self._prob("donor_logit_kl", True), self._prob("donor_logit_kl", False)
        r1, r0 = on.eval_loss_and_grad(need_grad=True), off.eval_loss_and_grad(need_grad=True)
        self._assert_loss_grad_parity(r1, r0, on.block_names)
        self.assertGreater(r0[1], 0.0)
        info = on.prefix_cache_info()
        self.assertTrue(info["enabled"], info)
        self.assertEqual(info["start"], 2, info)
        self.assertEqual(info["n_entries"], len(self.att_b) + len(self.gbs), info)
        idxs = on.active_indices("all")
        v = self._probe(on, 13)
        for bi, (ids, am) in enumerate(self.att_b):
            pfx = on.prefix_cache_for("logit", bi)
            self.assertEqual((pfx.kind, pfx.start, pfx.stop), ("logit", 2, 4))
            p1, t1 = on.exact_jvp_logits(ids, am, idxs, v, slice_mode="last", prefix_cache=pfx)
            p0, t0 = off.exact_jvp_logits(ids, am, idxs, v, slice_mode="last")
            self.assertEqual(tuple(p1.shape), (ids.shape[0], 96))
            self._close(p1, p0, msg=f"logit batch {bi} primal")
            self._close(t1, t0, msg=f"logit batch {bi} tangent")
            self.assertGreater(float(t0.abs().max()), 0.0)
        for name, a, b in zip(on.block_names, on.exact_ggn_vp(idxs, v), off.exact_ggn_vp(idxs, v)):
            self._close(a, b, msg=name)
        # The folded (deployed-model) objective never uses the FP32 cache.
        f1 = on.eval_folded_loss(on.materialize_folded_model(dtype=torch.float32))
        f0 = off.eval_folded_loss(off.materialize_folded_model(dtype=torch.float32))
        for a, b in zip(f1, f0):
            self.assertAlmostEqual(a, b, delta=1e-6 * max(1.0, abs(b)))

    def test_cached_prefix_matches_the_full_forward(self):
        prob = self._prob("donor_logit_kl", True)
        gb = self.gbs[0]
        for kind, bi, ids, am in (("ret", 0, gb.input_ids, gb.attention_mask), ("logit", 1, *self.att_b[1])):
            pfx = prob.prefix_cache_for(kind, bi)
            self.assertIsNotNone(pfx, kind)
            box = {}

            def _grab(_m, args, kwargs, box=box):
                box.setdefault("h", (args[0] if args else kwargs["hidden_states"]).detach().clone())
                return None

            handle = prob.mc.model.layers[2].register_forward_pre_hook(_grab, with_kwargs=True)
            try:
                with torch.no_grad():
                    full = prob.mc(ids, attention_mask=am, use_cache=False).logits
            finally:
                handle.remove()
            self.assertLess(float((pfx.h_start - box["h"]).abs().max()), 1e-6, kind)
            with torch.no_grad():
                rep = prob._forward_from_prefix(pfx, 2, 4, apply_norm_and_head=True, slice_mode="full")
                last = prob._forward_from_prefix(pfx, apply_norm_and_head=True, slice_mode="last")
                shifted = prob._forward_from_prefix(pfx, apply_norm_and_head=True, slice_mode="shifted")
            self.assertLess(float((rep - full).abs().max()), 1e-6, kind)
            self.assertLess(float((last - full[:, -1]).abs().max()), 1e-5, kind)
            self.assertLess(float((shifted - full[:, :-1]).abs().max()), 1e-5, kind)
            self.assertGreater(pfx.nbytes(), 0)

    def test_prefix_cache_follows_late_wrapped_lower_layer(self):
        """SeamProblem pattern (an extra slice wrapped AFTER QuietLaneProblem.__init__) but BELOW cfg.active_layers: a
        prefix frozen at min(cfg.active_layers) would silently skip it; the lazy plan must move the boundary to L1."""

        class LateWrap(QGN.QuietLaneProblem):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                mlp = self.mc.model.layers[1].mlp
                w = QGN.ActiveSliceLinear(mlp.down_proj, axis="cols", start=0, block_name="L1.mlp.down_native")
                mlp.down_proj = w
                self.wrapped.append((mlp, "down_proj", w, "out"))
                self.params = [x.delta for _, _, x, _ in self.wrapped]
                self.roles = [r for _, _, _, r in self.wrapped]
                self.block_names = [x.block_name for _, _, x, _ in self.wrapped]

        on = self._prob("donor_logit_kl", True, seed=31, cls=LateWrap)
        off = self._prob("donor_logit_kl", False, seed=31, cls=LateWrap)
        r1, r0 = on.eval_loss_and_grad(need_grad=True), off.eval_loss_and_grad(need_grad=True)
        self._assert_loss_grad_parity(r1, r0, on.block_names)
        self.assertGreater(float(r0[4][-1].abs().max()), 0.0)                # the late L1 slice is in the objective
        info = on.prefix_cache_info()
        self.assertTrue(info["enabled"], info)
        self.assertEqual(info["start"], 1, info)
        idxs = on.active_indices("all")
        v = self._probe(on, 32)
        for name, a, b in zip(on.block_names, on.exact_ggn_vp(idxs, v), off.exact_ggn_vp(idxs, v)):
            self._close(a, b, msg=name)
        rep = QGN.verify_jvp_vjp_and_symmetry(on, seed=5)
        self.assertLess(rep["ggn_symmetry_rel_err"], 1e-4, rep)
        self.assertLess(rep["jvp_vjp_adjoint_rel_err"], 1e-4, rep)

    def test_legacy_signature_hook_overrides_keep_working(self):
        """Subclasses written against the old hook signatures (no prefix_cache kwarg) are called exactly as before."""

        class Legacy(QGN.QuietLaneProblem):
            jvp_calls = 0

            def exact_jvp_logits(self, ids_d, am_d, idxs, v_list, slice_mode="shifted"):
                Legacy.jvp_calls += 1
                return super().exact_jvp_logits(ids_d, am_d, idxs, v_list, slice_mode=slice_mode)

            def exact_jvp_att_scores(self, ids_d, am_d, idxs, v_list):
                return super().exact_jvp_att_scores(ids_d, am_d, idxs, v_list)

            def _att_scores(self, ids_d, am_d):
                return super()._att_scores(ids_d, am_d)

        leg, ref = self._prob("attention", True, cls=Legacy), self._prob("attention", False)
        self._assert_loss_grad_parity(leg.eval_loss_and_grad(need_grad=True), ref.eval_loss_and_grad(need_grad=True),
                                      leg.block_names)
        idxs = leg.active_indices("all")
        v = self._probe(leg, 17)
        for name, a, b in zip(leg.block_names, leg.exact_ggn_vp(idxs, v), ref.exact_ggn_vp(idxs, v)):
            self._close(a, b, msg=name)
        self.assertGreater(Legacy.jvp_calls, 0)
        info = leg.prefix_cache_info()
        self.assertTrue(info["enabled"], info)
        self.assertEqual(info["n_entries"], len(self.gbs), info)             # no attention entry: both hooks are legacy
        rep = QGN.verify_jvp_vjp_and_symmetry(leg, seed=3)
        self.assertLess(rep["ggn_symmetry_rel_err"], 1e-4, rep)
        self.assertLess(rep["jvp_vjp_adjoint_rel_err"], 1e-4, rep)

    def test_lora_problem_without_wrapped_slices(self):
        """experiments/baselines LoRAProblem skips QuietLaneProblem.__init__ and keeps its trainable factors only in
        self.params (self.wrapped == []): the frozen boundary must come from those parameters."""
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)
        from experiments.baselines import lora_rank64 as LR

        runs = []
        for use_pc in (True, False):
            cfg = self._cfg("attention", use_pc, edit_head_lane=False)
            prob = LR.LoRAProblem(self.mR, self.mD, self.att_b, self.gbs, self.TARGETS, cfg, rank=4, seed=1)
            _perturb(prob, seed=41, scale=0.1)
            runs.append((prob, prob.eval_loss_and_grad(need_grad=True)))
        (on, r1), (_, r0) = runs
        self.assertEqual(on.wrapped, [])
        info = on.prefix_cache_info()
        self.assertTrue(info["enabled"], info)
        self.assertEqual((info["start"], info["att_start"]), (2, 1), info)
        self._assert_loss_grad_parity(r1, r0, on.block_names)
        self.assertGreater(sum(float(g.abs().sum()) for g in r0[4]), 0.0)

    def test_prefix_cache_fallbacks_are_exact_and_visible(self):
        ref = self._prob("donor_logit_kl", False)
        r0 = ref.eval_loss_and_grad(need_grad=True)
        self.assertEqual(ref.prefix_cache_info()["reason"], "use_prefix_cache=False")
        # (a) a failed replay self-check turns the cache off (RuntimeWarning); every batch then runs the legacy forward
        prob = self._prob("donor_logit_kl", True)
        saved = QGN.PREFIX_SELFCHECK_RTOL
        QGN.PREFIX_SELFCHECK_RTOL = -1.0
        try:
            with self.assertWarns(RuntimeWarning):
                r1 = prob.eval_loss_and_grad(need_grad=True)
        finally:
            QGN.PREFIX_SELFCHECK_RTOL = saved
        info = prob.prefix_cache_info()
        self.assertFalse(info["enabled"], info)
        self.assertIn("self-check", info["reason"])
        self.assertEqual(info["n_entries"], 0)
        self._assert_loss_grad_parity(r1, r0, prob.block_names)
        # (b) a hook on the CausalLM would be bypassed by a replay, so the plan refuses (RuntimeWarning), still exact
        prob2 = self._prob("donor_logit_kl", True)
        handle = prob2.mc.register_forward_hook(lambda *_: None)
        try:
            with self.assertWarns(RuntimeWarning):
                info2 = prob2.prefix_cache_info()
            self.assertFalse(info2["enabled"], info2)
            self.assertIn("hooks", info2["reason"])
            r2 = prob2.eval_loss_and_grad(need_grad=True)
        finally:
            handle.remove()
        self._assert_loss_grad_parity(r2, r0, prob2.block_names)
        prob2.invalidate_prefix_cache()
        self.assertTrue(prob2.prefix_cache_info()["enabled"])

    # ---------------------------------------------------------------- Speedup B
    def test_jvp_modes_exactness_and_agreement(self):
        self.assertEqual(QGN.resolve_jvp_mode("auto", torch.device("cpu")), "forward_ad")
        self.assertEqual(QGN.resolve_jvp_mode("auto", "cuda"), "forward_ad")
        self.assertEqual(QGN.resolve_jvp_mode(None, "cpu"), "forward_ad")
        self.assertEqual(QGN.resolve_jvp_mode("auto", "mps"), QGN.AUTO_JVP_MODE_MPS)
        self.assertIn(QGN.AUTO_JVP_MODE_MPS, ("forward_ad", "double_reverse"))   # never the inexact central_fd
        for m in ("forward_ad", "double_reverse", "central_fd"):
            self.assertEqual(QGN.resolve_jvp_mode(m, "mps"), m)
        with self.assertRaises(ValueError):
            QGN.resolve_jvp_mode("finite_diff", "cpu")
        with self.assertRaises(ValueError):
            self._prob("attention", True, jvp_mode="finite_diff")
        modes = ("forward_ad", "double_reverse", "central_fd")
        gb = self.gbs[0]
        for objective in ("attention", "donor_logit_kl"):
            probs = {m: self._prob(objective, True, seed=19, jvp_mode=m) for m in modes}
            ref = probs["forward_ad"]
            idxs = ref.active_indices("all")
            v = self._probe(ref, 29)
            p_ref, t_ref = ref.exact_jvp_logits(gb.input_ids, gb.attention_mask, idxs, v,
                                                prefix_cache=ref.prefix_cache_for("ret", 0))
            hv_ref = ref.exact_ggn_vp(idxs, v)
            for mode, prob in probs.items():
                tag = f"{objective}/{mode}"
                self.assertEqual(prob.resolved_jvp_mode(), mode)
                snap = prob.snapshot()
                p, t = prob.exact_jvp_logits(gb.input_ids, gb.attention_mask, idxs, v,
                                             prefix_cache=prob.prefix_cache_for("ret", 0))
                p_full, t_full = prob.exact_jvp_logits(gb.input_ids, gb.attention_mask, idxs, v)   # uncached path
                for a, b in zip(snap, prob.snapshot()):                   # central_fd restores parameters bit-exactly
                    self.assertTrue(torch.equal(a, b), tag)
                hv = prob.exact_ggn_vp(idxs, v)
                rep = QGN.verify_jvp_vjp_and_symmetry(prob, seed=777)
                self.assertGreater(rep["vHv"], 0.0, tag)
                self._close(p, p_ref, msg=tag)                            # every engine returns the exact primal
                self._close(p_full, p_ref, msg=tag)
                # Exact engines: the requested < 1e-4 bar. FP32 central differences are rounding-limited (~1e-3 on this
                # toy, see QGN.AUTO_JVP_MODE_MPS), so they only get a sanity bound -- why "auto" never picks them.
                bound = 2e-2 if mode == "central_fd" else 1e-4
                self.assertLess(rep["ggn_symmetry_rel_err"], bound, f"{tag} {rep}")
                self.assertLess(rep["jvp_vjp_adjoint_rel_err"], bound, f"{tag} {rep}")
                self.assertLess(_rel_err(t, t_ref), bound, tag)
                self.assertLess(_rel_err(t_full, t_ref), bound, tag)
                for name, a, b in zip(prob.block_names, hv, hv_ref):
                    self.assertLess(_rel_err(a, b), bound, f"{tag} {name}")

    def test_benchmark_jvp_modes_smoke(self):
        prob = self._prob("attention", True)
        cfg0, snap = prob.cfg, prob.snapshot()
        rep = QGN.benchmark_jvp_modes(prob, n_matvec=1, log=None)
        self.assertIs(prob.cfg, cfg0)
        for a, b in zip(snap, prob.snapshot()):
            self.assertTrue(torch.equal(a, b))
        rows = rep["rows"]
        self.assertEqual(list(rows), ["forward_ad[no_prefix]", "forward_ad", "double_reverse", "central_fd"])
        for label, r in rows.items():
            self.assertNotIn("error", r, f"{label}: {r}")
            self.assertGreater(r["sec_per_matvec"], 0.0, label)
        self.assertFalse(rows["forward_ad[no_prefix]"]["prefix_cache"]["enabled"])
        self.assertTrue(rows["forward_ad"]["prefix_cache"]["enabled"])
        self.assertTrue(rows["forward_ad"]["exact"] and rows["double_reverse"]["exact"], rows)
        self.assertIn(rep["fastest_exact_mode"], ("forward_ad", "double_reverse", "central_fd"))


class _DenseColsDelta(torch.nn.Module):
    """Test wrapper in the mould of F1's SeamLowRank: y = inner(x) + x D^T with a dense FP32 delta D over ALL input
    columns of an already lane-wrapped projection, folded by its own fold_into_copy. Its fold region OVERLAPS the lane's
    appended columns, so the BF16 fold ORDER changes the folded weights."""

    def __init__(self, inner: torch.nn.Module, block_name: str):
        super().__init__()
        self.inner = inner
        out_f, in_f = inner.base.weight.shape
        self.delta = torch.nn.Parameter(torch.zeros((out_f, in_f), dtype=torch.float32, device=inner.base.weight.device))
        self._tangent = None
        self.block_name = block_name
        self.axis, self.start = "seam", 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = torch.autograd.forward_ad.make_dual(self.delta, self._tangent) if self._tangent is not None else self.delta
        return self.inner(x).float() + F.linear(x.float(), d)

    @torch.no_grad()
    def fold_into_copy(self, target_linear: torch.nn.Linear) -> None:
        w = target_linear.weight.float()
        w.add_(self.delta.detach().float())
        target_linear.weight.copy_(w.to(target_linear.weight.dtype))


class TestPerfSpeedups(unittest.TestCase):
    """quiet_lane_gn docstring items 9-12 (single-pass GGN + streamed head, curvature-only retention, routing cache,
    folded workspace, batched host syncs, CUDA TF32 scope) on TestSolverSpeedups' 5-layer toy: lane L2-L3 behind a frozen
    prefix, targets L1-L3, retention batches with donor and raw logits cached."""

    LAYERS = 5
    ACTIVE = (2, 3)
    TARGETS = [(1, 0), (2, 1), (3, 1)]
    MODES = (("forward_kl", "group"), ("fisher_segment", "group"), ("nll_guard", "group"), ("nll_guard", "token"),
             ("donor_kl_guard", "group"), ("donor_kl_guard", "token"), ("generic_kd", "group"), ("generic_kd", "token"))
    CHUNK = 2 * 96 * 3              # B * V * 3: three positions per chunk -> 3 chunks over T-1 = 7 positions

    def setUp(self):
        self.mR = _toy_qwen3(layers=self.LAYERS, seed=111)
        self.mD = _toy_qwen3(hidden=48, inter=96, layers=self.LAYERS, seed=222)
        self.ret_b = _toy_batches(B=2, T=8, n_batches=2, seed=303, left_pad=False)
        self.att_b = _toy_batches(B=2, T=8, n_batches=2, seed=404, left_pad=True)
        z_a, z_m = QGN.collect_masked_layer_inputs(self.mR, {"code": self.ret_b[:1], "prose": self.ret_b[1:]},
                                                   layers=list(self.ACTIVE), max_tokens_per_source=64)
        self.m_exp = QGN.build_quiet_lane_model_v2(self.mR, add_kv=1, add_mlp=8, z_attn_by_layer=z_a,
                                                   z_mlp_by_layer=z_m, active_layers=list(self.ACTIVE))
        self.gbs = RO.prepare_retention_group_batches(self.mR, self.ret_b, group_names=["code", "prose"], mD=self.mD,
                                                      need_donor=True, need_raw_logits=True)

    # ---------------------------------------------------------------- helpers
    def _cfg(self, objective, **kw):
        base = dict(active_layers=self.ACTIVE, edit_head_lane=True, edit_mlp_lane=True, objective=objective,
                    retention_mode="forward_kl", lam_ret=3.0, gamma_ridge=0.05)
        base.update(kw)
        return QGN.QuietLaneGNConfig(**base)

    def _prob(self, objective, gbs=None, cls=QGN.QuietLaneProblem, **kw):
        return cls(self.m_exp, self.mR, self.mD, self.att_b if objective == "attention" else [],
                   self.gbs if gbs is None else gbs, self.TARGETS, self._cfg(objective, **kw),
                   logit_batches=self.att_b if objective == "donor_logit_kl" else None)

    def _probe(self, prob, seed):
        gen = torch.Generator().manual_seed(seed)
        return [torch.randn(tuple(prob.params[i].shape), generator=gen) for i in prob.active_indices("all")]

    def _close(self, a, b, tol, msg=None):
        a, b = a.detach().float(), b.detach().float()
        self.assertEqual(tuple(a.shape), tuple(b.shape), msg)
        self.assertLess(float((a - b).abs().max()), tol * max(1.0, float(b.abs().max())), msg)

    def _hv(self, prob, v, **cfg_kw):
        """(H v, pass counts of this call) with prob.cfg temporarily replaced (as benchmark_jvp_modes does)."""
        cfg0 = prob.cfg
        prob.cfg = dataclasses.replace(cfg0, **cfg_kw)
        try:
            before = prob.ggn_pass_counts()
            hv = prob.exact_ggn_vp(prob.active_indices("all"), v)
            after = prob.ggn_pass_counts()
        finally:
            prob.cfg = cfg0
        return hv, {k: after[k] - before[k] for k in after}

    # ---------------------------------------------------------------- single-pass GGN
    def test_single_pass_ggn_matches_two_pass(self):
        """single_pass_ggn=True vs False on the SAME problem: attention and donor_logit_kl x all 5 retention modes x both
        guard granularities x dense / multi-chunk retention, (a) at a perturbed point with every one-sided guard forced
        active (margin < 0), (b) at stock (margin 0: the guards sit on their boundary, where a different active set would
        be an O(1) error, not rounding), (c) with the prefix cache off (legacy full forward of both paths)."""
        forced = [dataclasses.replace(gb, margin=-0.25) for gb in self.gbs]
        points = [("perturbed", forced, 23, True), ("stock", self.gbs, None, True), ("no_prefix", forced, 29, False)]
        for objective in ("attention", "donor_logit_kl"):
            for label, gbs, seed, use_pc in points:
                if label == "no_prefix" and objective == "attention":
                    continue
                prob = self._prob(objective, gbs=gbs, use_prefix_cache=use_pc)
                if seed is not None:
                    _perturb(prob, seed)
                v = self._probe(prob, 31)
                n_batches = len(self.att_b) + len(gbs)
                for mode, gran in self.MODES:
                    for chunk in (0, self.CHUNK):
                        tag = f"{objective}/{label}/{mode}/{gran}/chunk={chunk}"
                        kw = dict(retention_mode=mode, guard_granularity=gran, ret_chunk_elems=chunk)
                        hv1, c1 = self._hv(prob, v, single_pass_ggn=True, **kw)
                        hv0, c0 = self._hv(prob, v, single_pass_ggn=False, **kw)
                        self.assertEqual(c1, {"single": n_batches, "two": 0}, tag)
                        self.assertEqual(c0, {"single": 0, "two": n_batches}, tag)
                        for name, a, b in zip(prob.block_names, hv1, hv0):
                            self._close(a, b, 1e-5, msg=f"{tag} {name}")
                        if label == "perturbed":           # the retention block really is in the compared product
                            hv_nr, _ = self._hv(prob, v, single_pass_ggn=True, lam_ret=0.0, **kw)
                            self.assertGreater(max(float((a - b).abs().max()) for a, b in zip(hv1, hv_nr)), 0.0, tag)

    def test_single_pass_falls_back_for_other_engines_and_overridden_hooks(self):
        class OverJVP(QGN.QuietLaneProblem):
            def exact_jvp_logits(self, *a, **kw):
                return super().exact_jvp_logits(*a, **kw)

        ref = self._prob("donor_logit_kl")
        _perturb(ref, 7)
        v = self._probe(ref, 3)
        hv_ref, c = self._hv(ref, v)
        self.assertEqual(c, {"single": 4, "two": 0})
        for mode in ("double_reverse", "central_fd"):
            p = self._prob("donor_logit_kl", jvp_mode=mode)
            _perturb(p, 7)
            _, c = self._hv(p, v)
            self.assertEqual(c, {"single": 0, "two": 4}, mode)
        over = self._prob("donor_logit_kl", cls=OverJVP)
        _perturb(over, 7)
        hv_o, c = self._hv(over, v)
        self.assertEqual(c, {"single": 0, "two": 4})                    # the override is honoured (two-pass)
        for name, a, b in zip(over.block_names, hv_o, hv_ref):
            self._close(a, b, 1e-5, msg=name)

    def test_verify_jvp_vjp_and_symmetry_single_pass(self):
        for objective in ("attention", "donor_logit_kl"):
            for mode, gran in (("forward_kl", "group"), ("nll_guard", "token"), ("donor_kl_guard", "group"),
                               ("fisher_segment", "group")):
                prob = self._prob(objective, retention_mode=mode, guard_granularity=gran)
                _perturb(prob, 41)
                rep = QGN.verify_jvp_vjp_and_symmetry(prob, seed=777)
                tag = f"{objective}/{mode}/{gran}: {rep}"
                self.assertLess(rep["ggn_symmetry_rel_err"], 1e-5, tag)
                self.assertLess(rep["jvp_vjp_adjoint_rel_err"], 1e-5, tag)
                self.assertGreater(rep["vHv"], 0.0, tag)
                self.assertGreater(prob.ggn_pass_counts()["single"], 0, tag)
                self.assertEqual(prob.ggn_pass_counts()["two"], 0, tag)

    def test_routing_weight_cache_is_exact(self):
        prob = self._prob("attention")
        _perturb(prob, 9)
        for bi, (ids, am) in enumerate(self.att_b):
            with torch.no_grad():
                sc = prob._att_scores(ids, am)
            for l in prob.tgt_ls:
                _, wt, bos = GN.bos_nonsink_kl_and_fisher(sc[l], prob.pT_cache[bi][l], am)
                wt_n, bos_c = prob._att_route(bi, l, am, am)
                self.assertTrue(torch.equal(wt_n, wt / wt.sum().clamp(min=1.0)), (bi, l))
                self.assertTrue(torch.equal(bos_c, bos), (bi, l))
                self.assertIs(prob._att_route(bi, l, am, am)[0], wt_n)     # built once, then reused

    # ---------------------------------------------------------------- curvature-only / streamed retention CVP
    def test_curvature_only_retention_cvp_matches_full_cvp(self):
        for margin in (0.0, -0.3):
            gb, g = _random_group_batch(seed=21, margin=margin)
            B, _, V = gb.z_ref.shape
            for point, z0 in (("stock", gb.z_ref.clone()), ("moved", gb.z_ref + 0.5 * torch.randn(gb.z_ref.shape,
                                                                                                generator=g))):
                dz = torch.randn(gb.z_ref.shape, generator=g)
                for mode in TestPhaseDStage2Repairs.MODES:
                    for gran in ("group", "token"):
                        for chunk in (None, B * V, 3 * B * V, 10 ** 9):
                            tag = f"margin={margin}/{point}/{mode}/{gran}/chunk={chunk}"
                            _, c_full, _ = RO.retention_loss_and_cvp(mode, z0, gb, dz=dz, guard_granularity=gran,
                                                                     chunk_elems=chunk)
                            c_only = RO.retention_cvp_only(mode, z0, gb, dz, guard_granularity=gran, chunk_elems=chunk)
                            self.assertEqual(tuple(c_only.shape), tuple(c_full.shape), tag)
                            self.assertLess(float((c_only - c_full).abs().max()),
                                            1e-6 * max(float(c_full.abs().max()), 1e-6), tag)
        # forward_kl's curvature never reads the stock reference, generic_kd's never reads the donor
        gb, g = _random_group_batch(seed=5, margin=-0.3)
        B, _, V = gb.z_ref.shape
        z0 = gb.z_ref + 0.5 * torch.randn(gb.z_ref.shape, generator=g)
        dz = torch.randn(gb.z_ref.shape, generator=g)
        for mode, drop in (("forward_kl", dict(lp_ref=None, z_ref=None, ce_ref_tok=None)),
                           ("generic_kd", dict(lp_donor=None, z_donor=None, dce_ref_tok=None))):
            stripped = dataclasses.replace(gb, **drop)
            for chunk in (None, 3 * B * V):
                for gran in ("group", "token"):
                    _, c_full, _ = RO.retention_loss_and_cvp(mode, z0, gb, dz=dz, guard_granularity=gran,
                                                             chunk_elems=chunk)
                    c_only = RO.retention_cvp_only(mode, z0, stripped, dz, guard_granularity=gran, chunk_elems=chunk)
                    self.assertLess(float((c_only - c_full).abs().max()), 1e-6 * max(float(c_full.abs().max()), 1e-6),
                                    f"{mode}/{gran}/chunk={chunk}")

    def test_streamed_head_cvp_matches_logit_space_cvp(self):
        H, scale = 16, 2.5
        for margin in (-5.0, 5.0):                          # forced-active guards / inactive group guards
            gb, g = _random_group_batch(seed=31, margin=margin)
            B, n, V = gb.z_ref.shape
            W = torch.randn((V, H), generator=g) * 0.4
            h = torch.randn((B, n, H), generator=g)
            dh = torch.randn((B, n, H), generator=g)
            z, dz = F.linear(h, W), F.linear(dh, W)
            for mode in TestPhaseDStage2Repairs.MODES:
                for gran in ("group", "token"):
                    for chunk in (None, B * V, 3 * B * V):
                        tag = f"margin={margin}/{mode}/{gran}/chunk={chunk}"
                        ref = scale * (RO.retention_cvp_only(mode, z, gb, dz, guard_granularity=gran,
                                                             chunk_elems=chunk) @ W)
                        for z_arg in ((z, None) if mode == "forward_kl" else (z,)):
                            got = RO.retention_head_cvp(mode, gb, h, dh, W, z=z_arg, scale=scale,
                                                        guard_granularity=gran, chunk_elems=chunk)
                            if got is None:                      # only an inactive group guard may skip the product
                                self.assertEqual(gran, "group", tag)
                                self.assertIn(mode, ("nll_guard", "donor_kl_guard"), tag)
                                self.assertEqual(float(ref.abs().max()), 0.0, tag)
                            else:
                                self._close(got, ref, 1e-5, msg=f"{tag} z={'exact' if z_arg is not None else 'h'}")
                        if margin > 0 and gran == "group" and mode in ("nll_guard", "donor_kl_guard"):
                            self.assertIsNone(RO.retention_head_cvp(mode, gb, h, dh, W, z=z, scale=scale,
                                                                    guard_granularity=gran, chunk_elems=chunk), tag)

    # ---------------------------------------------------------------- folded workspace
    def test_folded_workspace_is_bit_identical_to_fresh_copy(self):
        class Overlap(QGN.QuietLaneProblem):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                mlp = self.mc.model.layers[2].mlp
                w = _DenseColsDelta(mlp.down_proj, "L2.mlp.down_dense")
                mlp.down_proj = w
                self.wrapped.append((mlp, "down_proj", w, "out"))
                self.params = [x.delta for _, _, x, _ in self.wrapped]
                self.roles = [r for _, _, _, r in self.wrapped]
                self.block_names = [x.block_name for _, _, x, _ in self.wrapped]

        sd_exp0 = {k: v.clone() for k, v in self.m_exp.state_dict().items()}
        prob = self._prob("attention", cls=Overlap)
        self.assertEqual(prob.block_names[-1], "L2.mlp.down_dense")
        ws_first = None
        for dtype in (torch.bfloat16, torch.float32):
            for seed in (5, 6):
                _perturb(prob, seed, scale=0.2)
                fresh = prob.materialize_folded_model(dtype=dtype)
                ws = prob.materialize_folded_model(dtype=dtype, reuse_workspace=True)
                self.assertIsNot(ws, fresh)
                if dtype is torch.bfloat16:
                    ws_first = ws if ws_first is None else ws_first
                    self.assertIs(ws, ws_first)                            # one workspace, re-folded in place
                sd_f, sd_w = fresh.state_dict(), ws.state_dict()
                self.assertEqual(list(sd_f), list(sd_w))
                for k in sd_f:
                    self.assertTrue(torch.equal(sd_f[k], sd_w[k]), f"{dtype} seed={seed} {k}")
                self.assertEqual(prob.eval_folded_loss(fresh), prob.eval_folded_loss(ws), f"{dtype} seed={seed}")
                if dtype is torch.bfloat16:
                    # The overlap is real: folding the dense block BEFORE the lane slice gives different BF16 weights.
                    wrong = copy.deepcopy(self.m_exp)
                    for p in wrong.parameters():
                        p.data = p.data.to(torch.bfloat16)
                    lin = wrong.model.layers[2].mlp.down_proj
                    blocks = {w.block_name: w for _, _, w, _ in prob.wrapped}
                    blocks["L2.mlp.down_dense"].fold_into_copy(lin)
                    blocks["L2.mlp.down"].fold_into_copy(lin)
                    self.assertFalse(torch.equal(lin.weight, fresh.model.layers[2].mlp.down_proj.weight))
        self.assertIsNot(ws, ws_first)                                     # dtype change rebuilt the workspace
        kept = {k: v.clone() for k, v in fresh.state_dict().items()}
        _perturb(prob, 8, scale=0.2)
        prob.materialize_folded_model(dtype=torch.float32, reuse_workspace=True)
        for k, v in fresh.state_dict().items():                             # a fresh fold never aliases the workspace
            self.assertTrue(torch.equal(v, kept[k]), k)
        prob.release_folded_workspace()
        self.assertNotIn("_folded_workspace", prob.__dict__)
        for k, v in self.m_exp.state_dict().items():                        # m_exp_ref is never written
            self.assertTrue(torch.equal(v, sd_exp0[k]), k)

    def test_compile_uses_workspace_and_returns_a_fresh_fold(self):
        cfg = self._cfg("donor_logit_kl", retention_mode="nll_guard", guard_granularity="token", gn_steps=4,
                        max_cg_iters=8, lam_ret=2.0, check_folded_bf16=True, bf16_dtype=torch.bfloat16)
        res = QGN.compile_quiet_lane_gn_v2(self.m_exp, self.mR, self.mD, [], self.gbs, self.TARGETS, cfg,
                                           logit_batches=self.att_b, log=lambda _: None)
        self.assertGreaterEqual(sum(1 for h in res.history if h["accepted"]), 1, res.history)
        m1 = QGN.fold_scaled_deltas(self.m_exp, res.fp32_deltas, 1.0)
        for (k, a), b in zip(res.model.state_dict().items(), m1.state_dict().values()):
            self.assertTrue(torch.equal(a, b), k)
        # Every folded loss the compile scored on its workspace equals a fresh-copy score: the selected checkpoint's.
        prob = self._prob("donor_logit_kl", retention_mode="nll_guard", guard_granularity="token", lam_ret=2.0)
        f0 = prob.eval_folded_loss(prob.materialize_folded_model(dtype=torch.bfloat16))[0]
        with torch.no_grad():
            for _, _, w, _ in prob.wrapped:
                w.delta.copy_(res.fp32_deltas[w.block_name])
        f_best = prob.eval_folded_loss(prob.materialize_folded_model(dtype=torch.bfloat16))[0]
        recorded = [t["folded_loss"] for h in res.history for t in h["trials"] if "folded_loss" in t]
        self.assertTrue(recorded)
        self.assertEqual(f_best, min([f0] + recorded))
        self.assertTrue(res.config["single_pass_ggn"])
        self.assertGreater(res.config["ggn_batch_passes"]["single"], 0)
        self.assertEqual(res.config["ggn_batch_passes"]["two"], 0)
        self.assertTrue(res.config["folded_workspace"])
        prec = res.config["cuda_fp32_precision"]
        self.assertEqual(prec["requested"], "tf32")
        self.assertEqual((prec["applied"], prec["mode"]), (False, "native"))

    # ---------------------------------------------------------------- host syncs / precision scope
    def test_batched_dot_list_matches_per_block_python_sum(self):
        g = torch.Generator().manual_seed(3)
        a = [torch.randn(s, generator=g) for s in ((7, 5), (11,), (3, 4, 2), (1,), (64, 9))]
        b = [torch.randn(t.shape, generator=g) * 1e3 for t in a]
        ref = sum(float((x * y).sum().item()) for x, y in zip(a, b))
        got = QGN._dot_list(a, b)
        self.assertEqual(got, ref)                       # same per-block sums, same Python summation order
        self.assertLess(abs(got - ref), 1e-6 * max(1.0, abs(ref)))
        self.assertEqual(QGN._norm_list(a), math.sqrt(max(sum(float((x * x).sum().item()) for x in a), 0.0)))
        self.assertEqual(QGN._dot_list([], []), 0)
        self.assertEqual(QGN._host_floats([]), [])
        self.assertEqual(QGN._host_floats([t.sum() for t in a]), [float(t.sum().item()) for t in a])

    def test_cuda_fp32_precision_scope(self):
        cfg = QGN.QuietLaneGNConfig()
        self.assertTrue(cfg.single_pass_ggn)
        self.assertEqual(cfg.cuda_fp32_precision, "tf32")
        for mode in ("tf32", "ieee", "inherit", None):
            with QGN.cuda_fp32_precision(mode, "cpu") as info:
                self.assertFalse(info["applied"])
                self.assertEqual(info["mode"], "native")
        with self.assertRaises(ValueError):
            with QGN.cuda_fp32_precision("bf16", "cpu"):
                pass
        if torch.cuda.is_available():
            before = QGN._read_cuda_tf32()
            for mode in ("ieee", "tf32"):
                with QGN.cuda_fp32_precision(mode, "cuda") as info:
                    self.assertTrue(info["applied"], info)
                    self.assertEqual(info["mode"], mode)
                self.assertEqual(QGN._read_cuda_tf32(), before)


if __name__ == "__main__":
    unittest.main()
