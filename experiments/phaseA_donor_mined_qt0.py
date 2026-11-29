#!/usr/bin/env python3
"""Phase A: Donor-Mined Task-Blind Q_T=0 Attention Fusion (Qwen3-1.7B -> Qwen3-0.6B).

Strict Q_T=0 protocol:
  - Scans N_pool=384 clean generic WikiText-2 + Python stdlib chunks (all passing sealed_eval.is_clean:
    ZERO map/follow/step/caesar/alphabet/letter/shift/hexadecimal/decimal/->/0x tokens, ZERO task prompts).
  - Ranks chunks purely by task-blind donor-vs-recipient non-sink attention divergence KL(p_D || p_R).
  - Evaluates 4 arms compiled via identical deterministic coupled Gauss-Newton (ZERO AdamW, ZERO gating):
      1. PA-RAND-QT0       : 64 unmined random Q_T=0 chunks targeting BRIDGE7
      2. PA-MINE-BRIDGE7   : top-64 donor-mined high-divergence Q_T=0 chunks targeting BRIDGE7
      3. PA-MINE-AUTO12    : 100% blind auto-discovered top-12 divergent L10..L21 heads + top-64 mined chunks
      4. PA-MINE-SELFSHARP : donor-free KL-matched self-sharpening control (beta=1.8) on top-64 mined BRIDGE7 chunks
  - Logs prospective Excitation x Alignment diagnostic (gradient cosine cos(g_source, g_hop2)) BEFORE fitting.
  - Evaluates on DISCOVERY splits only (HOP2 n=128, Caesar +3 n=24, held-out Code/Prose KL, PPL, and Donor KL).
  - NEVER touches sealed_suite_v1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import sysconfig
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402

BRIDGE7: List[Tuple[int, int]] = [(11, 1), (16, 2), (17, 4), (17, 7), (18, 3), (18, 7), (19, 2)]
SCAN_LAYERS = list(range(10, 22))


def load_strict_qt0_pools(extra_jsonl: str, n_code_pool=192, n_prose_pool=192, n_ret=32, n_km=32, n_val=48):
    stdlib = sysconfig.get_paths()["stdlib"]
    code_fit, code_val = [], []
    for rel in H.DISCOVERY_MODS_FIT:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            code_fit.extend(c for c in H._code_chunks_from_file(p) if H.is_clean(c) and len(c) >= 160)
    for rel in H.DISCOVERY_MODS_VAL:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            code_val.extend(c for c in H._code_chunks_from_file(p) if H.is_clean(c) and len(c) >= 160)
    prose_fit = []
    if extra_jsonl and os.path.isfile(extra_jsonl):
        with open(extra_jsonl) as f:
            for line in f:
                tx = json.loads(line).get("text", "")
                if tx and len(tx) >= 200 and H.is_clean(tx):
                    prose_fit.append(tx)
                if len(prose_fit) >= n_prose_pool + n_ret + n_km + 64:
                    break
    rng = random.Random(20261129)
    rng.shuffle(code_fit); rng.shuffle(code_val); rng.shuffle(prose_fit)
    # Disjoint partition: first reserve ret & km (balanced code+prose), then build mining pool!
    ret_txt = code_fit[:n_ret // 2] + prose_fit[:n_ret // 2]
    km_txt = code_fit[n_ret // 2:n_ret // 2 + n_km // 2] + prose_fit[n_ret // 2:n_ret // 2 + n_km // 2]
    c_off = n_ret // 2 + n_km // 2
    p_off = n_ret // 2 + n_km // 2
    mine_code = [(c, "code") for c in code_fit[c_off:c_off + n_code_pool]]
    mine_prose = [(p, "prose") for p in prose_fit[p_off:p_off + n_prose_pool]]
    mine_pool = mine_code + mine_prose
    val_code = [{"id": f"VC-{i:03d}", "text": tx, "source": f"val-code-{i % 12}"} for i, tx in enumerate(code_val[:n_val])]
    val_prose = [{"id": f"VP-{i:03d}", "text": tx, "source": "val-prose"} for i, tx in enumerate(H.ORDINARY_PROSE_VAL[:n_val])]
    assert all(H.is_clean(tx) for tx, _ in mine_pool) and all(H.is_clean(tx) for tx in ret_txt + km_txt)
    return mine_pool, ret_txt, km_txt, val_code, val_prose


@torch.no_grad()
def scan_donor_divergence(mR, mD, tok, mine_pool: List[Tuple[str, str]], layers: List[int], bs=16, max_len=160):
    """Forward-only task-blind scan: returns score matrix [N_pool, len(layers), 8] of per-group non-sink KL(p_D || p_R)."""
    dev = next(mR.parameters()).device
    n_kv = mR.config.num_key_value_heads
    scores = np.zeros((len(mine_pool), len(layers), n_kv), dtype=np.float32)
    tok.padding_side = "right"
    texts = [tx for tx, _ in mine_pool]
    for st in range(0, len(texts), bs):
        enc = tok(texts[st:st + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        ids_d, am_d = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        zR = GN.get_layers_z(mR, ids_d, am_d, layers)
        zD = GN.get_layers_z(mD, ids_d, am_d, layers)
        B = ids_d.shape[0]
        for li, l in enumerate(layers):
            scR = GN.group_scores(mR, l, zR[l], am_d, list(range(n_kv)))  # [B, 16, T, T]
            pD = GN.group_probs(mD, l, zD[l], am_d, list(range(n_kv)))    # [B, 16, T, T]
            for g in range(n_kv):
                sg = scR[:, 2 * g:2 * g + 2]
                pg = pD[:, 2 * g:2 * g + 2]
                for b in range(B):
                    kl_val, _, _ = GN.bos_nonsink_kl_and_fisher(sg[b:b + 1], pg[b:b + 1], am_d[b:b + 1])
                    scores[st + b, li, g] = float(kl_val.item())
    return scores


def compute_att_gradient_vector(mR, mD, att_batches, target_groups, up_layers=range(8, 20), heavy_ls=(17, 19)):
    """Single-step gradient of attention loss at ΔW=0 for prospective Excitation x Alignment diagnostic."""
    import copy
    from contextlib import ExitStack
    dev = next(mR.parameters()).device
    mc = copy.deepcopy(mR)
    for p in mc.parameters(): p.requires_grad_(False)
    n_h, n_kv, hd, gs = GN.head_geometry(mc)
    by_l: Dict[int, List[int]] = {}
    for l, g in target_groups: by_l.setdefault(l, []).append(g)
    tgt_ls = sorted(by_l)
    wrapped, params = [], []
    for l in tgt_ls:
        attn = mc.model.layers[l].self_attn
        qm = torch.zeros((n_h * hd, 1), device=dev); km = torch.zeros((n_kv * hd, 1), device=dev)
        for g in by_l[l]:
            qm[g * gs * hd:(g + 1) * gs * hd] = 1.0; km[g * hd:(g + 1) * hd] = 1.0
        for attr, rm in (("q_proj", qm), ("k_proj", km)):
            w = GN.DenseDeltaWrap(getattr(attn, attr), row_mask=rm); setattr(attn, attr, w)
            wrapped.append(w); params.append(w.delta)
    for l in up_layers:
        attn, mlp = mc.model.layers[l].self_attn, mc.model.layers[l].mlp
        for parent, attr in ((attn, "v_proj"), (attn, "o_proj"), (mlp, "down_proj")):
            w = GN.DenseDeltaWrap(getattr(parent, attr)); setattr(parent, attr, w)
            wrapped.append(w); params.append(w.delta)
    pT_cache = GN._teacher_cache(mD, att_batches, by_l, {}, None)
    lw_of = {l: (3.0 if l in heavy_ls else 1.0) for l in tgt_ls}
    w_sum = max(sum(lw_of.values()), 1.0)
    tot_att = 0.0
    for bi, (ids, am) in enumerate(att_batches):
        ids_d, am_d = ids.to(dev), am.to(dev)
        z_box = {}
        with ExitStack() as stk:
            for l in tgt_ls:
                stk.callback(mc.model.layers[l].input_layernorm.register_forward_hook(
                    lambda _m, _i, o, li=l: z_box.__setitem__(li, o)).remove)
            mc(ids_d, attention_mask=am_d, use_cache=False)
        att_l = 0.0
        for l in tgt_ls:
            sc = GN.group_scores(mc, l, z_box[l], am_d, by_l[l])
            kl_l, _, _ = GN.bos_nonsink_kl_and_fisher(sc, pT_cache[bi][l].to(dev).float(), am_d)
            att_l = att_l + lw_of[l] * kl_l
        bl = (att_l / w_sum) / len(att_batches)
        tot_att += float(bl.detach().item())
        bl.backward()
    vecs = []
    for p, w in zip(params, wrapped):
        gp = p.grad.detach().float().cpu() if p.grad is not None else torch.zeros_like(p, device="cpu")
        if w.row_mask is not None:
            gp.mul_(w.row_mask.cpu())
        vecs.append(gp.reshape(-1))
    g_flat = torch.cat(vecs)
    del mc, wrapped, params
    GN.free_cache(dev)
    return tot_att, g_flat


@torch.no_grad()
def mean_kl_batches(mod, ref_cache):
    dev = next(mod.parameters()).device
    vals = []
    for ids, am, lr in ref_cache:
        ids_d, am_d = ids.to(dev), am.to(dev)
        lp = F.log_softmax(mod(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
        lrd = lr.to(dev)
        vm = am_d[:, :-1].bool() & am_d[:, 1:].bool()
        vals.append(float((lrd.exp() * (lrd - lp)).sum(-1)[vm].mean().item()))
    return float(np.mean(vals))


def eval_phaseA_arm(tag, mod, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose, bs=32):
    t0 = time.time()
    P = H.evaluate_arm(mod, tok, disc_hop, ref_mod=None, bs=bs,
                       splits=["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"])
    cae = H.eval_caesar_items(mod, tok, caesar_items, bs=bs)
    rc_vs_R = H.eval_retention_pair(mod, mR, tok, val_code, bs=16)
    rp_vs_R = H.eval_retention_pair(mod, mR, tok, val_prose, bs=16)
    rc_vs_D = H.eval_retention_pair(mod, mD, tok, val_code, bs=16)
    rp_vs_D = H.eval_retention_pair(mod, mD, tok, val_prose, bs=16)
    acc = {
        "10KV": float(P["HOP2_10KV_SEALED"]["correct"].mean()),
        "Flip": float(P["HOP2_EDGE_FLIP_SEALED"]["correct"].mean()),
        "Both": float(P["HOP2_PAIRED_BOTH"]["correct"].mean()),
        "9KV5s": float(P["HOP2_9KV_5s_SEALED"]["correct"].mean()),
        "1Hop": float(P["HOP1_RETENTION_SEALED"]["correct"].mean()),
        "Caesar3": float(cae["correct"].mean()),
    }
    met = {
        "tag": tag, "acc": acc,
        "code_kl_vs_R": rc_vs_R["kl_mean"], "code_p99_vs_R": rc_vs_R["kl_p99"], "code_ppl_vs_R": rc_vs_R["ppl_ratio"],
        "prose_kl_vs_R": rp_vs_R["kl_mean"], "prose_p99_vs_R": rp_vs_R["kl_p99"], "prose_ppl_vs_R": rp_vs_R["ppl_ratio"],
        "code_kl_vs_D": rc_vs_D["kl_mean"], "prose_kl_vs_D": rp_vs_D["kl_mean"],
        "sec": round(time.time() - t0, 1),
    }
    print(f"  [{tag:18s}] 10KV={acc['10KV']:.3f} Flip={acc['Flip']:.3f} Both={acc['Both']:.3f} "
          f"9KV5s={acc['9KV5s']:.3f} 1Hop={acc['1Hop']:.3f} Caes={acc['Caesar3']:.3f} | "
          f"CodeKL={met['code_kl_vs_R']:.4f}(PPL={met['code_ppl_vs_R']:.4f}x,D_KL={met['code_kl_vs_D']:.4f}) "
          f"ProseKL={met['prose_kl_vs_R']:.4f}(PPL={met['prose_ppl_vs_R']:.4f}x,D_KL={met['prose_kl_vs_D']:.4f}) | {met['sec']}s",
          flush=True)
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-qt0-jsonl", default="/content/work/qt0_wiki_corpus.jsonl")
    ap.add_argument("--out-json", default="/content/work/phaseA_results.json")
    ap.add_argument("--n-eval", type=int, default=128)
    ap.add_argument("--gn-steps", type=int, default=7)
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== PHASE A: DONOR-MINED TASK-BLIND Q_T=0 ATTENTION FUSION (DEV={dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters(): p.requires_grad_(False)

    mine_pool, ret_txt, km_txt, val_code, val_prose = load_strict_qt0_pools(args.extra_qt0_jsonl)
    print(f"[pool] strict Q_T=0 mine_pool={len(mine_pool)} (192 code + 192 prose), ret={len(ret_txt)}, km={len(km_txt)}", flush=True)

    # Discovery eval splits ONLY (never touches sealed_suite_v1!)
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(args.n_eval, 10, 2, 80001)
    p9, t9, v9, _, _ = H.make_hop2_sealed(args.n_eval, 9, 5, 80002)
    p1, t1, v1, _, _ = H.make_hop2_sealed(args.n_eval, 10, 2, 80003, one_hop=True)
    disc_hop = {
        "HOP2_10KV_SEALED": H._hop_items("PA10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items("PAF", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items("PA9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items("PA1", p1, t1, v1),
    }
    cp, ct = H.make_caesar_discovery(3)
    caesar_items = [{"id": f"C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp, ct))]

    # Step A1: Forward-only donor divergence mining across 384 strict Q_T=0 chunks
    ts = time.time()
    sc_mat = scan_donor_divergence(mR, mD, tok, mine_pool, SCAN_LAYERS, bs=16, max_len=160)
    print(f"[scan] Completed 384x12x8 donor-divergence scan in {time.time()-ts:.1f}s", flush=True)

    # (1) Mine top-64 chunks for BRIDGE7
    l_idx = {l: i for i, l in enumerate(SCAN_LAYERS)}
    b7_chunk_scores = np.mean([sc_mat[:, l_idx[l], g] for l, g in BRIDGE7], axis=0)
    top64_b7_idx = np.argsort(-b7_chunk_scores)[:64].tolist()
    rand64_idx = list(range(0, 384, 6))[:64]  # balanced 32 code + 32 prose unmined control
    b7_code_frac = float(np.mean([mine_pool[i][1] == "code" for i in top64_b7_idx]))
    print(f"[mine BRIDGE7] meanKL={b7_chunk_scores.mean():.4f} | top64 meanKL={b7_chunk_scores[top64_b7_idx].mean():.4f} "
          f"| rand64 meanKL={b7_chunk_scores[rand64_idx].mean():.4f} | top64 code_frac={b7_code_frac:.2f}", flush=True)

    # (2) 100% blind auto-discovery of top-12 divergent heads in L10..L21
    head_q75 = np.quantile(sc_mat, 0.75, axis=0)  # [len(SCAN_LAYERS), 8]
    head_rank = sorted([(float(head_q75[li, g]), SCAN_LAYERS[li], g) for li in range(len(SCAN_LAYERS)) for g in range(8)], reverse=True)
    auto12 = sorted([(l, g) for _, l, g in head_rank[:12]])
    auto12_b7_overlap = sorted(set(auto12) & set(BRIDGE7))
    auto_chunk_scores = np.mean([sc_mat[:, l_idx[l], g] for l, g in auto12], axis=0)
    top64_auto_idx = np.argsort(-auto_chunk_scores)[:64].tolist()
    auto_code_frac = float(np.mean([mine_pool[i][1] == "code" for i in top64_auto_idx]))
    print(f"[mine AUTO12] heads={auto12} | overlap_with_BRIDGE7={auto12_b7_overlap} ({len(auto12_b7_overlap)}/7) "
          f"| top64 meanKL={auto_chunk_scores[top64_auto_idx].mean():.4f} | code_frac={auto_code_frac:.2f}", flush=True)

    # Batch helper
    tok.padding_side = "right"
    def mk_qt0_b(idxs, bs=8):
        enc = tok([mine_pool[i][0] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=160)
        return GN.make_batches(enc, bs)

    ret_b = GN.make_batches(tok(ret_txt, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    km_b = GN.make_batches(tok(km_txt, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    ref_km = []
    with torch.no_grad():
        for ids, am in km_b:
            lp = F.log_softmax(mR(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float(), dim=-1).cpu()
            ref_km.append((ids, am, lp))

    b_rand = mk_qt0_b(rand64_idx)
    b_mine_b7 = mk_qt0_b(top64_b7_idx)
    b_mine_auto = mk_qt0_b(top64_auto_idx)

    # Prospective Excitation x Alignment diagnostic (diagnostic ONLY — never enters Q_T=0 fitting!)
    tok.padding_side = "left"
    p_hop_diag, _, _, _, _ = H.make_hop2_sealed(32, 10, 2, 70001)
    b_hop_diag = GN.make_batches(tok(p_hop_diag, return_tensors="pt", padding=True), 8)
    att_hop, g_hop = compute_att_gradient_vector(mR, mD, b_hop_diag, BRIDGE7)
    att_rnd, g_rnd = compute_att_gradient_vector(mR, mD, b_rand, BRIDGE7)
    att_mb7, g_mb7 = compute_att_gradient_vector(mR, mD, b_mine_b7, BRIDGE7)
    cos_rnd = float(F.cosine_similarity(g_rnd[None], g_hop[None]).item())
    cos_mb7 = float(F.cosine_similarity(g_mb7[None], g_hop[None]).item())
    diag = {
        "att0_hop2": att_hop, "att0_rand_qt0": att_rnd, "att0_mine_b7": att_mb7,
        "grad_norm_hop2": float(g_hop.norm()), "grad_norm_rand_qt0": float(g_rnd.norm()), "grad_norm_mine_b7": float(g_mb7.norm()),
        "grad_cos_rand_vs_hop2": cos_rnd, "grad_cos_mine_b7_vs_hop2": cos_mb7,
        "auto12_heads": auto12, "auto12_bridge7_overlap": auto12_b7_overlap,
        "mine_b7_code_frac": b7_code_frac, "mine_auto_code_frac": auto_code_frac,
    }
    print(f"[Excitation x Alignment] att0(hop2={att_hop:.3f}, rand_qt0={att_rnd:.3f}, mine_b7={att_mb7:.3f}) | "
          f"grad_cos(rand={cos_rnd:+.4f}, mine_b7={cos_mb7:+.4f})", flush=True)
    del g_hop, g_rnd, g_mb7

    results = {"mode": "PHASE_A_DONOR_MINED_QT0", "diagnostic": diag, "arms": {}}
    results["arms"]["STOCK"] = eval_phaseA_arm("STOCK", mR, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    results["arms"]["DONOR"] = eval_phaseA_arm("DONOR", mD, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)

    # Compile Phase A arms (ALL 100% strict Q_T=0, ZERO AdamW, ZERO gating!)
    print("\n--- Compiling PA-MINE-BRIDGE7 (strict Q_T=0, top-64 donor-mined chunks on BRIDGE7) ---", flush=True)
    r_mb7 = GN.compile_coupled_gn(mR, mD, b_mine_b7, ret_b, BRIDGE7, up_layers=range(8, 20),
                                  gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.3, lam_kl=2.0)
    target_km = mean_kl_batches(r_mb7.model, ref_km)
    results["arms"]["PA-MINE-BRIDGE7"] = eval_phaseA_arm("PA-MINE-BRIDGE7", r_mb7.model, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    results["arms"]["PA-MINE-BRIDGE7"]["km_kl"] = target_km
    del r_mb7; GN.free_cache(torch.device(dev))

    print("\n--- Compiling PA-RAND-QT0 (control: 64 unmined random Q_T=0 chunks on BRIDGE7) ---", flush=True)
    r_rnd = GN.compile_coupled_gn(mR, mD, b_rand, ret_b, BRIDGE7, up_layers=range(8, 20),
                                  gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.3, lam_kl=2.0)
    results["arms"]["PA-RAND-QT0"] = eval_phaseA_arm("PA-RAND-QT0", r_rnd.model, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    del r_rnd; GN.free_cache(torch.device(dev))

    print("\n--- Compiling PA-MINE-AUTO12 (100% blind: auto-discovered top-12 heads + top-64 mined Q_T=0) ---", flush=True)
    r_auto = GN.compile_coupled_gn(mR, mD, b_mine_auto, ret_b, auto12, up_layers=range(8, 20),
                                   gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.3, lam_kl=2.0,
                                   heavy_ls=tuple(sorted({l for l, _ in auto12})[-2:]))
    results["arms"]["PA-MINE-AUTO12"] = eval_phaseA_arm("PA-MINE-AUTO12", r_auto.model, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    del r_auto; GN.free_cache(torch.device(dev))

    print("\n--- Compiling PA-MINE-SELFSHARP (donor-free KL-matched control on top-64 mined BRIDGE7 chunks) ---", flush=True)
    r_ss = GN.compile_coupled_gn(mR, mR, b_mine_b7, ret_b, BRIDGE7, up_layers=range(8, 20),
                                 gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.3, lam_kl=2.0, self_sharp_beta=1.8)
    km_ss = GN.kl_matched_alpha(mR, r_ss.deltas, lambda m: mean_kl_batches(m, ref_km), target_km, rtol=0.10, strict=False)
    results["arms"]["PA-MINE-SELFSHARP"] = eval_phaseA_arm("PA-MINE-SELFSHARP", km_ss["model"], mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
    results["arms"]["PA-MINE-SELFSHARP"]["km_alpha"] = km_ss["alpha"]
    results["arms"]["PA-MINE-SELFSHARP"]["km_kl"] = km_ss["kl"]
    del r_ss, km_ss; GN.free_cache(torch.device(dev))

    results["total_sec"] = round(time.time() - t_all, 1)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nPHASE A DONE in {results['total_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
