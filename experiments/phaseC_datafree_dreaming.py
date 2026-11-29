#!/usr/bin/env python3
"""Phase C: Prompt-Free / Data-Free Attention-Gap Exploration Track ((1b) + (3) -> (2)).

Tests three principled pathways beyond generic WikiText mining, under identical deterministic coupled GN
(ZERO AdamW, ZERO gating, up_layers=L8..L19, BOS-fix, sealed_suite_v1 strictly CLOSED):
  - C1 (1b) Symbol/Code/JSON/Table-Dense Q_T=0 Mining:
      Builds a 512-chunk strict Q_T=0 symbol-dense corpus (Python stdlib dict/assignment/AST/table-heavy
      slices + strict Q_T=0 JSON/INI/CSV config blocks, all passing sealed_eval.is_clean) and mines top-64
      by donor-vs-recipient non-sink KL(p_D || p_R) on BRIDGE7.
  - C2 (3)  Council v5 Unexecuted Delimiter-Free Single-Token Varied Symbolic Relations:
      Per-item varied, delimiter-randomized single-token chains with ZERO HOP2 syntax (no 'Map:', 'Follow',
      'step', '->', ':') — all strictly passing sealed_eval.is_clean!
  - C3 (2)  Data-Free Model-Only Attention-Gap Dreaming (strict Q_T=0):
      Zero external task prompts! Samples 192 continuations directly from Qwen3-1.7B seeded only with generic
      1-2 token non-task prefixes ('def ', '{"', 'class ', 'The ', '[', 'table ', etc.), filters via is_clean,
      scores non-sink KL(p_D || p_R) on BRIDGE7 (and blind AUTO12), and runs 1 round of evolutionary prefix
      branching to mine the top-64 highest-attention-gap dreamed sequences.

Logs prospective Excitation x Alignment (att0 & gradient cosine cos(g_source, g_hop2)) BEFORE compiling all
arms, then evaluates on discovery HOP2 (10KV, Edge-Flip, Paired Both, 9KV_5s, 1-Hop, n=128) + Code/Prose KL/PPL.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import sysconfig
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from experiments.phaseA_donor_mined_qt0 import (  # noqa: E402
    BRIDGE7,
    SCAN_LAYERS,
    compute_att_gradient_vector,
    eval_phaseA_arm,
    load_strict_qt0_pools,
    mean_kl_batches,
    scan_donor_divergence,
)


def build_symbol_dense_qt0_pool(n_target: int = 512) -> List[Tuple[str, str]]:
    """(1b) Strict Q_T=0 symbol/dict/table/JSON-dense real code + synthetic config/table corpus (all H.is_clean)."""
    stdlib = sysconfig.get_paths()["stdlib"]
    scored_code = []
    for rel in H.DISCOVERY_MODS_FIT:
        p = os.path.join(stdlib, rel)
        if not os.path.isfile(p):
            continue
        for ch in H._code_chunks_from_file(p):
            if not H.is_clean(ch) or len(ch) < 150:
                continue
            # Symbol/binding density score: assignments, brackets, dicts, short tokens
            sym = sum(ch.count(c) for c in ("=", "{", "}", "[", "]", ",", ".")) / max(len(ch), 1)
            scored_code.append((sym, ch))
    scored_code.sort(key=lambda x: -x[0])
    code_top = [(ch, "sym_code") for _, ch in scored_code[: min(384, len(scored_code))]]

    # Strict Q_T=0 structured JSON / INI / CSV records (pure generic domains, zero HOP2 keywords/delimiters)
    rng = random.Random(20261130)
    keys = ["alpha", "beta", "gamma", "delta", "north", "south", "east", "west", "iron", "gold", "zinc", "lead",
            "pine", "oak", "birch", "cedar", "red", "blue", "gray", "cyan", "port", "host", "node", "zone"]
    vals = ["10", "24", "37", "42", "58", "63", "71", "89", "95", "112", "204", "318", "409", "512"]
    tags = ["ok", "idle", "warm", "cold", "fast", "slow", "open", "shut", "high", "low", "flat", "deep"]
    struct_pool = []
    for i in range(n_target - len(code_top)):
        k = rng.sample(keys, 8)
        v = rng.sample(vals, 8)
        t = rng.sample(tags, 8)
        if i % 3 == 0:
            # JSON-like nested lookup table
            obj1 = {k[j]: v[j] for j in range(6)}
            obj2 = {v[j]: t[j] for j in range(6)}
            txt = json.dumps({"index": obj1, "status": obj2, "active": k[0]})
        elif i % 3 == 1:
            # INI-style multi-section config
            lines = ["[primary]"] + [f"{k[j]} = {v[j]}" for j in range(6)] + ["[labels]"] + [f"id_{v[j]} = {t[j]}" for j in range(6)]
            txt = "\n".join(lines)
        else:
            # CSV-style relational table
            lines = ["name,code,state"] + [f"{k[j]},{v[j]},{t[j]}" for j in range(8)]
            txt = "\n".join(lines)
        if H.is_clean(txt):
            struct_pool.append((txt, "sym_struct"))
    pool = code_top + struct_pool
    assert all(H.is_clean(tx) for tx, _ in pool)
    return pool[:n_target]


def build_delim_free_single_token_relations(n_items: int = 64, seed: int = 71001) -> List[str]:
    """(3) Council v5 unexecuted single-token, delimiter-randomized, Map/Follow/->/:-free varied symbolic chains."""
    rng = random.Random(seed)
    K_POOL = list("ABCDEFGHJKLMNPQRSTWXYZ")
    M_POOL = list("1234567890")
    V_POOL = list("abcdefghjkmnpqrstwxyz")
    link_ops = ["=", "~", " is ", " to ", " eq ", " @ "]
    pair_seps = [", ", " | ", " ; ", " / "]
    block_seps = [" || ", " -- ", "\n", " // "]
    q_templates = [
        "twice from {q} gives",
        "chain two {q} equals",
        "double hop {q} yields",
        "link {q} twice gets",
        "second hop {q} is",
    ]

    def make_one(n_pairs: int, op: str, psep: str, bsep: str, qtpl: str, with_ans: bool) -> str:
        ks = rng.sample(K_POOL, n_pairs)
        ms = rng.sample(M_POOL, n_pairs)
        vs = rng.sample(V_POOL, n_pairs)
        d1 = dict(zip(ks, ms))
        d2 = dict(zip(ms, vs))
        mo = ms[:]
        rng.shuffle(mo)
        q = rng.choice(ks)
        s1 = psep.join(f"{k}{op}{d1[k]}" for k in ks)
        s2 = psep.join(f"{m}{op}{d2[m]}" for m in mo)
        tail = f"{qtpl.format(q=q)} {d2[d1[q]]}" if with_ans else qtpl.format(q=q)
        return f"{s1}{bsep}{s2}. {tail}"

    prompts = []
    for _ in range(n_items):
        op = rng.choice(link_ops)
        psep = rng.choice(pair_seps)
        bsep = rng.choice(block_seps)
        qtpl = rng.choice(q_templates)
        d_a = make_one(4, op, psep, bsep, qtpl, with_ans=True)
        d_b = make_one(4, op, psep, bsep, qtpl, with_ans=True)
        qry = make_one(9, op, psep, bsep, qtpl, with_ans=False)
        pr = f"{d_a}\n{d_b}\n{qry}"
        assert H.is_clean(pr), f"not clean: {pr}"
        assert "->" not in pr and ":" not in pr and "Map" not in pr and "Follow" not in pr
        prompts.append(pr)
    return prompts


@torch.no_grad()
def dream_high_gap_sequences(mR, mD, tok, n_round1: int = 160, n_keep: int = 64, max_new: int = 88) -> Tuple[List[str], Dict]:
    """(2) Data-free model-only attention-gap dreaming:
    Round 1: Sample continuations directly from Qwen3-1.7B from generic 1-2 token non-task seeds.
    Score non-sink KL(p_D || p_R) on BRIDGE7 (and blind AUTO12).
    Round 2 (evolutionary branching): Take top-24 highest-divergence dreamed prefixes (first 32 tokens)
    and sample 4 diverse continuations each from Qwen3-1.7B, then select top-64 overall clean dreams."""
    dev = next(mD.parameters()).device
    seeds = [
        "def ", "class ", "import ", '{"', "[\n", "# ", "The ", "In ", "When ", "Each ",
        "for ", "if ", "table ", "record ", "section ", "index ", "node ", "value ", "list ", "group ",
    ]
    tok.padding_side = "left"
    torch.manual_seed(20261130)

    def gen_from_prefixes(prefixes: List[str], new_toks: int, bs: int = 32) -> List[str]:
        outs = []
        for st in range(0, len(prefixes), bs):
            enc = tok(prefixes[st:st + bs], return_tensors="pt", padding=True).to(dev)
            gen = mD.generate(**enc, max_new_tokens=new_toks, do_sample=True, temperature=1.0, top_p=0.95,
                              pad_token_id=tok.pad_token_id)
            outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
        return outs

    r1_prefixes = [seeds[i % len(seeds)] for i in range(n_round1)]
    r1_raw = gen_from_prefixes(r1_prefixes, max_new)
    r1_clean = [(tx, "dream_r1") for tx in r1_raw if len(tx) >= 120 and H.is_clean(tx)]
    sc1 = scan_donor_divergence(mR, mD, tok, r1_clean, SCAN_LAYERS, bs=16, max_len=160)
    l_idx = {l: i for i, l in enumerate(SCAN_LAYERS)}
    b7_s1 = np.mean([sc1[:, l_idx[l], g] for l, g in BRIDGE7], axis=0)

    # Round 2 evolutionary branching from top-24 highest-gap Round 1 dreams
    top24 = np.argsort(-b7_s1)[: min(24, len(r1_clean))]
    r2_prefixes = []
    for idx in top24:
        ids = tok.encode(r1_clean[idx][0], add_special_tokens=False)[:36]
        pref = tok.decode(ids, skip_special_tokens=True)
        for _ in range(4):
            r2_prefixes.append(pref)
    r2_raw = gen_from_prefixes(r2_prefixes, max_new - 24)
    r2_clean = [(tx, "dream_r2") for tx in r2_raw if len(tx) >= 120 and H.is_clean(tx)]
    all_dreams = r1_clean + r2_clean
    sc_all = scan_donor_divergence(mR, mD, tok, all_dreams, SCAN_LAYERS, bs=16, max_len=160)
    b7_all = np.mean([sc_all[:, l_idx[l], g] for l, g in BRIDGE7], axis=0)
    # Deduplicate by first 80 chars and take top n_keep
    order = np.argsort(-b7_all)
    chosen, seen, chosen_scores = [], set(), []
    for idx in order:
        tx = all_dreams[idx][0]
        key = tx[:80]
        if key in seen:
            continue
        seen.add(key)
        chosen.append(tx)
        chosen_scores.append(float(b7_all[idx]))
        if len(chosen) >= n_keep:
            break
    meta = {
        "r1_clean": len(r1_clean), "r2_clean": len(r2_clean),
        "r1_mean_kl": float(b7_s1.mean()), "r1_top24_kl": float(b7_s1[top24].mean()),
        "final_top64_mean_kl": float(np.mean(chosen_scores)),
    }
    return chosen, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-qt0-jsonl", default="/content/work/qt0_wiki_corpus.jsonl")
    ap.add_argument("--out-json", default="/content/work/phaseC_results.json")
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
    print(f"=== PHASE C: (1b) SYMBOL-DENSE + (3) DELIM-FREE + (2) DATA-FREE DREAMING (DEV={dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=args.local_only)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters(): p.requires_grad_(False)

    _, ret_txt, km_txt, val_code, val_prose = load_strict_qt0_pools(args.extra_qt0_jsonl)
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(args.n_eval, 10, 2, 80001)
    p9, t9, v9, _, _ = H.make_hop2_sealed(args.n_eval, 9, 5, 80002)
    p1, t1, v1, _, _ = H.make_hop2_sealed(args.n_eval, 10, 2, 80003, one_hop=True)
    disc_hop = {
        "HOP2_10KV_SEALED": H._hop_items("PC10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items("PCF", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items("PC9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items("PC1", p1, t1, v1),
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

    # Build the 3 Phase C candidate datasets
    print("\n--- Step C1 (1b): Building & mining 512 symbol/code/JSON/table-dense strict Q_T=0 chunks ---", flush=True)
    sym_pool = build_symbol_dense_qt0_pool(512)
    sc_sym = scan_donor_divergence(mR, mD, tok, sym_pool, SCAN_LAYERS, bs=16, max_len=160)
    l_idx = {l: i for i, l in enumerate(SCAN_LAYERS)}
    sym_scores = np.mean([sc_sym[:, l_idx[l], g] for l, g in BRIDGE7], axis=0)
    top64_sym = [sym_pool[i][0] for i in np.argsort(-sym_scores)[:64]]
    sym_struct_frac = float(np.mean([sym_pool[i][1] == "sym_struct" for i in np.argsort(-sym_scores)[:64]]))
    print(f"[C1 sym_dense] meanKL={sym_scores.mean():.4f} top64_meanKL={np.sort(sym_scores)[-64:].mean():.4f} struct_frac={sym_struct_frac:.2f}", flush=True)

    print("\n--- Step C2 (3): Generating 64 delimiter-free single-token varied symbolic relations ---", flush=True)
    delim_free_64 = build_delim_free_single_token_relations(64, seed=71001)

    print("\n--- Step C3 (2): Data-free model-only attention-gap dreaming from Qwen3-1.7B ---", flush=True)
    dream_64, dream_meta = dream_high_gap_sequences(mR, mD, tok, n_round1=160, n_keep=64, max_new=88)
    print(f"[C3 dreaming] {dream_meta}", flush=True)

    tok.padding_side = "right"
    b_sym = GN.make_batches(tok(top64_sym, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    b_dream = GN.make_batches(tok(dream_64, return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    tok.padding_side = "left"
    b_delfree = GN.make_batches(tok(delim_free_64, return_tensors="pt", padding=True), 8)
    p_hop_diag, _, _, _, _ = H.make_hop2_sealed(32, 10, 2, 70001)
    b_hop_diag = GN.make_batches(tok(p_hop_diag, return_tensors="pt", padding=True), 8)

    # Prospective Excitation x Alignment screen BEFORE fitting!
    att_hop, g_hop = compute_att_gradient_vector(mR, mD, b_hop_diag, BRIDGE7)
    screen = {"att0_hop2": att_hop}
    for name, b in [("C1_sym_dense", b_sym), ("C2_delim_free", b_delfree), ("C3_dream_qt0", b_dream)]:
        att_s, g_s = compute_att_gradient_vector(mR, mD, b, BRIDGE7)
        cos_s = float(F.cosine_similarity(g_s[None], g_hop[None]).item())
        screen[name] = {"att0": att_s, "grad_cos_vs_hop2": cos_s, "grad_norm": float(g_s.norm())}
        print(f"  [SCREEN {name:14s}] att0={att_s:.4f} (hop2={att_hop:.4f}) | grad_cos={cos_s:+.4f}", flush=True)
        del g_s
    del g_hop

    res = {"mode": "PHASE_C_DATAFREE_DREAMING", "screen": screen, "dream_meta": dream_meta,
           "sym_struct_frac": sym_struct_frac, "arms": {}}
    res["arms"]["STOCK"] = eval_phaseA_arm("STOCK", mR, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)

    for tag, batches in [
        ("PC1-SYM-DENSE", b_sym),
        ("PC2-DELIM-FREE", b_delfree),
        ("PC3-DREAM-QT0", b_dream),
    ]:
        print(f"\n--- Compiling {tag} (GN{args.gn_steps}/cg{args.cg_iters}, up=8..19) ---", flush=True)
        r = GN.compile_coupled_gn(mR, mD, batches, ret_b, BRIDGE7, up_layers=range(8, 20),
                                  gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=0.3, lam_kl=2.0)
        res["arms"][tag] = eval_phaseA_arm(tag, r.model, mR, mD, tok, disc_hop, caesar_items, val_code, val_prose)
        res["arms"][tag]["km_kl"] = mean_kl_batches(r.model, ref_km)
        del r; GN.free_cache(torch.device(dev))

    res["total_sec"] = round(time.time() - t_all, 1)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nPHASE C DONE in {res['total_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
