#!/usr/bin/env python3
"""Mac Mini M4 Pro (64 GB) Experiment:
  1. Pure Python Code-to-HOP2 Transfer (`PC2-PYTHON-DICT2`): 100% valid executable Python nested dict lookups
     (`t1 = {'A': 3, ...}; t2 = {3: 'X', ...}; ans = t2[t1['B']]`) — strict Q_T=0, zero English HOP2 prompts!
  2. Full Donor/Prompt/Site Control Battery for Syntax-Free `PC2-DELIM-FREE`:
     - PC2-DELIM-FREE (replicated on MPS, n=128)
     - PC2-SHUF-TEACHER (KL-matched shuffled donor patterns on exact same delim-free prompts)
     - PC2-SELF-SHARP (KL-matched donor-free beta=1.8)
     - PC2-SELF-GRAFT (KL-matched donor-free cross-layer recipient)
     - PC2-RAND-s106 (KL-matched strongest non-Bridge head-set from sealed v2.1)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments.phaseA_donor_mined_qt0 import (  # noqa: E402
    BRIDGE7, compute_att_gradient_vector, eval_phaseA_arm, load_strict_qt0_pools, mean_kl_batches,
)
from experiments.phaseC_datafree_dreaming import build_delim_free_single_token_relations  # noqa: E402

RAND_S106 = [(11, 4), (16, 0), (17, 5), (17, 6), (18, 0), (18, 4), (19, 6)]


def build_python_nested_dict_code(n_items: int = 64, seed: int = 72001):
    """100% valid executable Python nested dict-lookup snippets (zero HOP2 text/syntax, passes H.is_clean)."""
    rng = random.Random(seed)
    K_POOL = list("ABCDEFGHJKLMNPQRSTWXYZ")
    M_POOL = list("1234567890")
    V_POOL = list("abcdefghjkmnpqrstwxyz")
    var_pairs = [("t1", "t2", "res"), ("d1", "d2", "out"), ("idx", "tbl", "val"), ("a", "b", "x"), ("p", "q", "r")]

    def snippet(n_pairs, v1, v2, vo, with_comment):
        ks, ms, vs = rng.sample(K_POOL, n_pairs), rng.sample(M_POOL, n_pairs), rng.sample(V_POOL, n_pairs)
        d1, d2 = dict(zip(ks, ms)), dict(zip(ms, vs))
        mo = ms[:]; rng.shuffle(mo)
        q = rng.choice(ks)
        s1 = ", ".join(f"'{k}': '{d1[k]}'" for k in ks)
        s2 = ", ".join(f"'{m}': '{d2[m]}'" for m in mo)
        ans = d2[d1[q]]
        tail = f"{vo} = {v2}[{v1}['{q}']]  # '{ans}'" if with_comment else f"{vo} = {v2}[{v1}['{q}']]  # '"
        return f"{v1} = {{{s1}}}\n{v2} = {{{s2}}}\n{tail}"

    out = []
    for _ in range(n_items):
        v1, v2, vo = rng.choice(var_pairs)
        ex1 = snippet(4, v1, v2, vo, True)
        ex2 = snippet(4, v1, v2, vo, True)
        qry = snippet(9, v1, v2, vo, False)
        txt = f"{ex1}\n\n{ex2}\n\n{qry}"
        assert H.is_clean(txt) and "->" not in txt and "Map" not in txt and "Follow" not in txt
        out.append(txt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-qt0-jsonl", default="")
    ap.add_argument("--out-json", default="results/mini_pc2_controls.json")
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MAC MINI: PYTHON CODE-TO-HOP2 + DELIM-FREE CONTROL BATTERY (DEV={dev}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters(): p.requires_grad_(False)

    _, ret_txt, km_txt, val_code, val_prose = load_strict_qt0_pools(args.extra_qt0_jsonl)
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(128, 10, 2, 80001)
    p9, t9, v9, _, _ = H.make_hop2_sealed(128, 9, 5, 80002)
    p1, t1, v1, _, _ = H.make_hop2_sealed(128, 10, 2, 80003, one_hop=True)
    disc_hop = {
        "HOP2_10KV_SEALED": H._hop_items("M10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items("MF", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items("M9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items("M1", p1, t1, v1),
    }
    cp, ct = H.make_caesar_discovery(3)
    caesar_items = [{"id": f"C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp, ct))]

    tok.padding_side = "right"
    ret_b = GN.make_batches(tok(ret_txt, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    km_b = GN.make_batches(tok(km_txt, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    ref_km = []
    with torch.no_grad():
        for ids, am in km_b:
            lp = F.log_softmax(mR(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float(), dim=-1).cpu()
            ref_km.append((ids, am, lp))

    tok.padding_side = "left"
    py_code_64 = build_python_nested_dict_code(64, seed=72001)
    df_64 = build_delim_free_single_token_relations(64, seed=71001)
    b_py = GN.make_batches(tok(py_code_64, return_tensors="pt", padding=True), 8)
    b_df = GN.make_batches(tok(df_64, return_tensors="pt", padding=True), 8)

    p_hop_diag, _, _, _, _ = H.make_hop2_sealed(32, 10, 2, 70001)
    b_hop_diag = GN.make_batches(tok(p_hop_diag, return_tensors="pt", padding=True), 8)
    att_hop, g_hop = compute_att_gradient_vector(mR, mD, b_hop_diag, BRIDGE7)
    att_py, g_py = compute_att_gradient_vector(mR, mD, b_py, BRIDGE7)
    cos_py = float(F.cosine_similarity(g_py[None], g_hop[None]).item())
    print(f"[SCREEN PYTHON-DICT2] att0={att_py:.4f} (hop2={att_hop:.4f}) | grad_cos={cos_py:+.4f}", flush=True)
    del g_hop, g_py

    out = {"screen_python_dict2": {"att0": att_py, "grad_cos_vs_hop2": cos_py}, "arms": {}}
    out["arms"]["STOCK"] = eval_phaseA_arm("STOCK", mR, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)

    # 1. Pure Python nested dict code -> zero-shot HOP2!
    print("\n--- Compiling PC2-PYTHON-DICT2 (100% valid Python nested dict code, ZERO English HOP2!) ---", flush=True)
    r_py = GN.compile_coupled_gn(mR, mD, b_py, ret_b, BRIDGE7, up_layers=range(8, 20), gn_steps=6, cg_iters=8, mu=0.3, lam_kl=2.0)
    out["arms"]["PC2-PYTHON-DICT2"] = eval_phaseA_arm("PC2-PYTHON-DICT2", r_py.model, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    out["arms"]["PC2-PYTHON-DICT2"]["km_kl"] = mean_kl_batches(r_py.model, ref_km)
    del r_py; GN.free_cache(torch.device(dev))

    # 2. Delimiter-free + KL-matched controls (SHUF-TEACHER, SELF-SHARP, SELF-GRAFT, RAND-s106)
    print("\n--- Compiling PC2-DELIM-FREE (MPS replication) ---", flush=True)
    r_df = GN.compile_coupled_gn(mR, mD, b_df, ret_b, BRIDGE7, up_layers=range(8, 20), gn_steps=6, cg_iters=8, mu=0.3, lam_kl=2.0)
    target_km = mean_kl_batches(r_df.model, ref_km)
    out["arms"]["PC2-DELIM-FREE"] = eval_phaseA_arm("PC2-DELIM-FREE", r_df.model, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    out["arms"]["PC2-DELIM-FREE"]["km_kl"] = target_km
    del r_df; GN.free_cache(torch.device(dev))

    ctrl_specs = [
        ("PC2-SHUF-TEACHER", mD, BRIDGE7, None, None, True),
        ("PC2-SELF-SHARP", mR, BRIDGE7, 1.8, None, False),
        ("PC2-SELF-GRAFT", mR, BRIDGE7, 1.8, {(l, g): (min(l + 2, 27), g) for l, g in BRIDGE7}, False),
        ("PC2-RAND-s106", mD, RAND_S106, None, None, False),
    ]
    for tag, mT, grp, beta, tmap, shuf in ctrl_specs:
        print(f"\n--- Compiling {tag} (KL-matched to PC2-DELIM-FREE target_km={target_km:.5f}) ---", flush=True)
        r = GN.compile_coupled_gn(mR, mT, b_df, ret_b, grp, up_layers=range(8, 20), gn_steps=6, cg_iters=8,
                                  mu=0.3, lam_kl=2.0, self_sharp_beta=beta, teacher_map=tmap, shuffled_teacher=shuf)
        km = GN.kl_matched_alpha(mR, r.deltas, lambda m: mean_kl_batches(m, ref_km), target_km, rtol=0.05, strict=False)
        out["arms"][tag] = eval_phaseA_arm(tag, km["model"], mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
        out["arms"][tag]["km_alpha"] = km["alpha"]; out["arms"][tag]["km_kl"] = km["kl"]; out["arms"][tag]["within_tol"] = km["within_tol"]
        del r, km; GN.free_cache(torch.device(dev))

    out["total_sec"] = round(time.time() - t0, 1)
    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nMAC MINI DONE in {out['total_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
