#!/usr/bin/env python3
"""phaseE_stacking.py — Path 3: multi-organ composability pilot (discovery only).

Builds ONE vanilla Qwen3ForCausalLM (`+2KV / +256MLP` quiet lanes, 100% frozen stock Qwen3-0.6B weights)
that carries two GN v2 organs at once:
  * a HOP2 organ in layers L8..L19 (attention-routing objective, BRIDGE7 teacher groups), and
  * a Caesar +3 organ in layers L20..L27 (donor last-token logit KL on shifts +2/+4, eval on +3).

Arms
  STOCK
  PE-HOP2-MLP-GNv2        : GN v2 on the +MLP lane only (apples-to-apples with Phase B v2 PB-HOP2-MLP-ONLY)
  PE-HOP2-SIM-GNv2        : GN v2 on +Head and +MLP lanes
  PE-CAESAR-GNv2          : GN v2 Caesar organ alone (replicates PD1-CAESAR-ALT-GNv2)
  PE-STACK-MERGED         : best HOP2 organ (L8..L19) + Caesar organ (L20..L27), compiled independently,
                            combined by copying each organ's own layer band (no further optimization)
  PE-STACK-SEQ            : Caesar organ compiled ON TOP of the best HOP2 model (Caesar sees the HOP2-edited stream)

HOP2 arms are scored on two discovery seed sets: Phase D seeds 84001..84003 and Phase B seeds 80001..80003
(so GN v2 can be compared to Phase B v2 on the exact same items). `sealed_suite_v1` (seeds 90001..90006) stays CLOSED.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments.phaseD_solver_discovery import (  # noqa: E402
    BRIDGE7,
    _free_gpu,
    eval_caesar_detailed,
    load_source_tracked_qt0_splits,
    verify_quiet_lane_deployment,
)

HOP_SPLITS = ["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"]


def make_disc_hop(n: int, seeds: Sequence[int], tag: str) -> Dict[str, Any]:
    s10, s9, s1 = seeds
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
def merge_bands(base_model: Qwen3ForCausalLM, donor_model: Qwen3ForCausalLM, layers: Sequence[int]) -> Qwen3ForCausalLM:
    """Return a copy of `base_model` whose decoder layers in `layers` are copied verbatim from `donor_model`."""
    out = copy.deepcopy(base_model)
    for l in layers:
        out.model.layers[l].load_state_dict(donor_model.model.layers[l].state_dict())
    for p in out.parameters():
        p.requires_grad_(False)
    return out.eval()


@torch.no_grad()
def max_logit_diff(a: Qwen3ForCausalLM, b: Qwen3ForCausalLM, batches) -> float:
    dev = next(a.parameters()).device
    m = 0.0
    for ids, am in batches:
        la = a(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits.float()
        lb = b(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits.float()
        m = max(m, float((la - lb).abs().max().item()))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-prose-jsonl", default="")
    ap.add_argument("--out-dir", default="phaseE_stacking_out")
    ap.add_argument("--n-eval", type=int, default=128)
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--gn-steps", type=int, default=8)
    ap.add_argument("--skip-sim", action="store_true", help="skip the head+MLP HOP2 arm (use MLP-only for stacking)")
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "phaseE_stacking.json")
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== PHASE E STACKING PILOT (dev={dev}, sealed_suite_v1=CLOSED) ===", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)

    splits = load_source_tracked_qt0_splits(args.extra_prose_jsonl or None)
    tok.padding_side = "right"
    code_fit_b = GN.make_batches(tok([x["text"] for x in splits["code_fit"][:16]], return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    prose_fit_b = GN.make_batches(tok([x["text"] for x in splits["prose_fit"][:16]], return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    probe_b = GN.make_batches(tok([x["text"] for x in splits["code_test"][:8] + splits["prose_test"][:8]], return_tensors="pt", padding=True, truncation=True, max_length=128), 8)

    disc_D = make_disc_hop(args.n_eval, (84001, 84002, 84003), "PED")
    disc_B = make_disc_hop(args.n_eval, (80001, 80002, 80003), "PEB")
    tok.padding_side = "left"
    p_cal64, _, _, _, _ = H.make_hop2_sealed(64, 10, 2, 74001)
    p_1hg16, _, _, _, _ = H.make_hop2_sealed(16, 10, 2, 74002, one_hop=True)
    cal_b = GN.make_batches(tok(p_cal64, return_tensors="pt", padding=True), 8)
    hg_b = GN.make_batches(tok(p_1hg16, return_tensors="pt", padding=True), 8)
    cp2, _ = H.make_caesar_discovery(2)
    cp4, _ = H.make_caesar_discovery(4)
    cp3, ct3 = H.make_caesar_discovery(3)
    caesar_cal_b = GN.make_batches(tok(cp2 + cp4, return_tensors="pt", padding=True), 8)
    caesar_items = [{"id": f"PE-C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp3, ct3))]

    z_a, z_m = QGN.collect_masked_layer_inputs(mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=list(range(8, 28)), max_tokens_per_source=1024)
    m_init = QGN.build_quiet_lane_model_v2(mR, add_kv=args.add_kv, add_mlp=args.add_mlp, z_attn_by_layer=z_a, z_mlp_by_layer=z_m,
                                           active_layers=range(8, 28), init_mode="masked_svd", split_gate_up_subspace=True)
    ret_code_prose = RO.prepare_retention_group_batches(mR, code_fit_b + prose_fit_b,
                                                        group_names=["code"] * len(code_fit_b) + ["prose"] * len(prose_fit_b),
                                                        mD=mD, need_donor=True, need_raw_logits=True)
    ret_with_1hg = ret_code_prose + RO.prepare_retention_group_batches(mR, hg_b, group_names=["1hop_guard"] * len(hg_b),
                                                                       mD=mD, need_donor=True, need_raw_logits=True)

    rec: Dict[str, Any] = {"mode": "PHASE_E_STACKING", "add_kv": args.add_kv, "add_mlp": args.add_mlp,
                           "gn_steps": args.gn_steps, "results": {}, "checks": {}}

    def save():
        rec["total_sec"] = round(time.time() - t_all, 1)
        with open(out_json, "w") as f:
            json.dump(rec, f, indent=2)

    def hop_scores(mod, disc):
        P = H.evaluate_arm(mod, tok, disc, ref_mod=None, bs=32, splits=HOP_SPLITS)
        return {
            "10KV": float(P["HOP2_10KV_SEALED"]["correct"].mean()),
            "Flip": float(P["HOP2_EDGE_FLIP_SEALED"]["correct"].mean()),
            "Both": float(P["HOP2_PAIRED_BOTH"]["correct"].mean()),
            "9KV5s": float(P["HOP2_9KV_5s_SEALED"]["correct"].mean()),
            "1Hop": float(P["HOP1_RETENTION_SEALED"]["correct"].mean()),
        }

    def eval_arm(tag: str, mod) -> Dict[str, Any]:
        t0 = time.time()
        hD = hop_scores(mod, disc_D)
        hB = hop_scores(mod, disc_B)
        cae = eval_caesar_detailed(mod, tok, caesar_items, bs=32)
        rc = H.eval_retention_pair(mod, mR, tok, splits["code_test"][:32], bs=16)
        rp = H.eval_retention_pair(mod, mR, tok, splits["prose_test"][:32], bs=16)
        met = {
            "hop_seedsD": hD, "hop_seedsB": hB,
            "caesar": {k: v for k, v in cae.items() if k != "hits"},
            "code_kl": rc["kl_mean"], "code_p99": rc["kl_p99"], "code_ppl": rc["ppl_ratio"],
            "prose_kl": rp["kl_mean"], "prose_p99": rp["kl_p99"], "prose_ppl": rp["ppl_ratio"],
            "eval_sec": round(time.time() - t0, 1),
        }
        print(f"  [{tag:20s}] D: 10KV={hD['10KV']:.3f} Flip={hD['Flip']:.3f} Both={hD['Both']:.3f} 9KV5s={hD['9KV5s']:.3f} 1Hop={hD['1Hop']:.3f} | "
              f"B: 10KV={hB['10KV']:.3f} Both={hB['Both']:.3f} | Caes3={cae['exact_acc']:.3f}(lm={cae['letter_mass_mean']:.2f}) | "
              f"CodeKL={met['code_kl']:.4f}(PPL={met['code_ppl']:.4f}x) ProseKL={met['prose_kl']:.4f}(PPL={met['prose_ppl']:.4f}x)", flush=True)
        rec["results"][tag] = met
        save()
        return met

    def cfg(layers, head, mlp, objective):
        return QGN.QuietLaneGNConfig(active_layers=tuple(layers), edit_head_lane=head, edit_mlp_lane=mlp, objective=objective,
                                     retention_mode="forward_kl", schedule="alternating", gn_steps=args.gn_steps,
                                     gamma_ridge=0.05, tau_init=0.10, lam_ret=2.0)

    eval_arm("STOCK", mR)

    # 1. HOP2 organs (L8..L19)
    print("\n--- PE-HOP2-MLP-GNv2 (L8..L19, +MLP lane only) ---", flush=True)
    res = QGN.compile_quiet_lane_gn_v2(m_init, mR, mD, cal_b, ret_with_1hg, BRIDGE7, cfg(range(8, 20), False, True, "attention"))
    hop_models = {"PE-HOP2-MLP-GNv2": res.model}
    m = eval_arm("PE-HOP2-MLP-GNv2", res.model)
    m["history"] = res.history
    del res
    _free_gpu()

    if not args.skip_sim:
        print("\n--- PE-HOP2-SIM-GNv2 (L8..L19, +Head and +MLP lanes) ---", flush=True)
        res = QGN.compile_quiet_lane_gn_v2(m_init, mR, mD, cal_b, ret_with_1hg, BRIDGE7, cfg(range(8, 20), True, True, "attention"))
        hop_models["PE-HOP2-SIM-GNv2"] = res.model
        m = eval_arm("PE-HOP2-SIM-GNv2", res.model)
        m["history"] = res.history
        del res
        _free_gpu()

    def hop_key(tag):
        h = rec["results"][tag]["hop_seedsD"]
        return h["10KV"] + h["Both"]

    best_hop = max(hop_models, key=hop_key)
    for t in list(hop_models):
        if t != best_hop:
            del hop_models[t]
    _free_gpu()
    m_hop = hop_models[best_hop]
    rec["checks"]["hop_organ_used_for_stacking"] = best_hop
    print(f"\n[stacking] HOP2 organ selected on seeds 84001..84003: {best_hop}", flush=True)

    # 2. Caesar organ alone (L20..L27)
    print("\n--- PE-CAESAR-GNv2 (L20..L27, +Head and +MLP, donor logit KL on shifts +2/+4) ---", flush=True)
    res = QGN.compile_quiet_lane_gn_v2(m_init, mR, mD, [], ret_code_prose, BRIDGE7, cfg(range(20, 28), True, True, "donor_logit_kl"),
                                       logit_batches=caesar_cal_b)
    m_cae = res.model
    m = eval_arm("PE-CAESAR-GNv2", m_cae)
    m["history"] = res.history
    del res
    _free_gpu()

    # 3. Merged stack: independent organs, combined by layer band
    print("\n--- PE-STACK-MERGED (HOP2 L8..L19 + Caesar L20..L27, no re-optimization) ---", flush=True)
    m_merged = merge_bands(m_hop, m_cae, range(20, 28))
    eval_arm("PE-STACK-MERGED", m_merged)
    rec["results"]["PE-STACK-MERGED"]["verify"] = verify_quiet_lane_deployment(m_merged, mR, tok, os.path.join(args.out_dir, "ckpt_stack_merged"))
    print(f"  [PE-STACK-MERGED verify] {rec['results']['PE-STACK-MERGED']['verify']}", flush=True)
    # Per-organ detach: resetting the Caesar band to the un-compiled lane must recover the HOP2-only model exactly,
    # and resetting the HOP2 band must recover the Caesar-only model exactly.
    det_hop = merge_bands(m_merged, m_init, range(20, 28))
    det_cae = merge_bands(m_merged, m_init, range(8, 20))
    rec["checks"]["detach_caesar_band_maxdiff_vs_hop_only"] = max_logit_diff(det_hop, m_hop, probe_b)
    rec["checks"]["detach_hop_band_maxdiff_vs_caesar_only"] = max_logit_diff(det_cae, m_cae, probe_b)
    print(f"  [detach] {rec['checks']}", flush=True)
    save()
    del det_hop, det_cae, m_merged
    _free_gpu()

    # 4. Sequential stack: Caesar compiled on top of the HOP2 model
    print("\n--- PE-STACK-SEQ (Caesar L20..L27 compiled on top of the HOP2 model) ---", flush=True)
    res = QGN.compile_quiet_lane_gn_v2(m_hop, mR, mD, [], ret_code_prose, BRIDGE7, cfg(range(20, 28), True, True, "donor_logit_kl"),
                                       logit_batches=caesar_cal_b)
    m = eval_arm("PE-STACK-SEQ", res.model)
    m["history"] = res.history
    m["verify"] = verify_quiet_lane_deployment(res.model, mR, tok, os.path.join(args.out_dir, "ckpt_stack_seq"))
    print(f"  [PE-STACK-SEQ verify] {m['verify']}", flush=True)
    save()
    print(f"\nPHASE E STACKING DONE in {rec['total_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
