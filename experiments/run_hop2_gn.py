#!/usr/bin/env python3
"""Portable, self-contained CLI runner for HOP2 Deterministic Coupled Gauss-Newton (Qwen3-1.7B -> Qwen3-0.6B).

Zero hardcoded scratch paths: imports strictly from `platonicswap.deterministic_gn` and `platonicswap.sealed_eval`.
Enforces every Astra 6.2 Ultra pre-seal gate:
  1. Leakage firewall asserted against discovery AND sealed suite BEFORE compiling or scoring.
  2. Every release/control arm is compiled deterministically (ZERO AdamW, ZERO random seeds in solver,
     ZERO query answer labels — donor attention patterns + retention KL only).
  3. KL-matched controls use strict relative tolerance (`strict=True` raises on out-of-tolerance match).
  4. GRAFT is saved as a standalone vanilla `Qwen3ForCausalLM` checkpoint, verified across ALL 12 gates of
     `verify_standalone_checkpoint` (never catching/swallowing errors), and evaluated strictly from its
     OFFLINE RELOAD (`local_files_only=True`).
  5. Sealed mode binds the immutable arm->checkpoint manifest and atomic canonical-arm `open_seal` ledger
     to the sealed suite directory (refusing to overwrite an existing manifest), uses the conservative
     macro-mean strongest-overall 8-seed `RAND` baseline (also reporting per-endpoint maxima), file-clustered
     code retention bootstrap, and the single combined `release_verdict`.

Usage:
  CPU dry-run (clean checkout verification, ~15s, no HF downloads):
    python experiments/run_hop2_gn.py --mode dry-run
  Discovery run:
    python experiments/run_hop2_gn.py --mode discovery --out-dir results/hop2_disc
  One-shot sealed evaluation (manual, after discovery & repo gates pass):
    python experiments/run_hop2_gn.py --mode sealed --sealed-dir <path> --expected-suite-sha <sha> --out-dir results/hop2_sealed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import sysconfig
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402

BRIDGE7: List[Tuple[int, int]] = [(11, 1), (16, 2), (17, 4), (17, 7), (18, 3), (18, 7), (19, 2)]
DEFAULT_RAND_SEEDS: Tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108)
DISCOVERY_SEEDS = {"HOP2_10KV": 80001, "HOP2_9KV_5s": 80002, "HOP1": 80003}
CAL_SEED_2HOP = 70001
CAL_SEED_1HOP = 70002

CAL_DEMOS_FIXED_2 = [
    "Map: P->4, Q->8, R->1; 4->M, 8->N, 1->K. Follow two steps from Q: N",
    "Map: S->6, T->0, U->5; 6->H, 0->F, 5->D. Follow two steps from U: D",
]


def rand_head_sets(seeds: Sequence[int] = DEFAULT_RAND_SEEDS, bridge: Sequence[Tuple[int, int]] = BRIDGE7,
                   n_groups: int = 8) -> Dict[int, List[Tuple[int, int]]]:
    bridge_set = set(bridge)
    layers = [l for l, _ in bridge]
    used = {l: set() for l in set(layers)}
    out: Dict[int, List[Tuple[int, int]]] = {}
    for s in seeds:
        rng = random.Random(s)
        hs, taken = [], {l: set() for l in set(layers)}
        for l in layers:
            pool = [g for g in range(n_groups) if (l, g) not in bridge_set and g not in taken[l]]
            fresh = [g for g in pool if g not in used[l]]
            g = rng.choice(fresh if fresh else pool)
            taken[l].add(g)
            hs.append((l, g))
        for l, g in hs:
            used[l].add(g)
        out[int(s)] = sorted(hs)
    return out


def build_discovery_suite(n_eval: int = 256) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    p, t, v, fp, ft = H.make_hop2_sealed(n_eval, 10, 2, DISCOVERY_SEEDS["HOP2_10KV"])
    out["HOP2_10KV_SEALED"] = H._hop_items("D2", p, t, v)
    flip = H._hop_items("DF", fp, ft, v)
    for it, base in zip(flip, out["HOP2_10KV_SEALED"]):
        it["pair_id"] = base["id"]
        it["orig_target"] = base["target"]
    out["HOP2_EDGE_FLIP_SEALED"] = flip
    p, t, v, _, _ = H.make_hop2_sealed(n_eval, 9, 5, DISCOVERY_SEEDS["HOP2_9KV_5s"])
    out["HOP2_9KV_5s_SEALED"] = H._hop_items("D9", p, t, v)
    p, t, v, _, _ = H.make_hop2_sealed(n_eval, 10, 2, DISCOVERY_SEEDS["HOP1"], one_hop=True)
    out["HOP1_RETENTION_SEALED"] = H._hop_items("D1", p, t, v)
    out["CODE_SEALED"] = [{"id": f"DC-{i:03d}", "text": tx, "source": f"disc-code-{i % 12}"}
                          for i, tx in enumerate(build_generic_fit_texts(n_ret=0, n_km=0, n_val_code=48)[2])]
    out["PROSE_SEALED"] = [{"id": f"DP-{i:03d}", "text": tx, "source": "disc-prose"}
                           for i, tx in enumerate(H.ORDINARY_PROSE_VAL[:48])]
    return out


def build_generic_fit_texts(n_ret: int = 32, n_km: int = 32, n_val_code: int = 48,
                            extra_jsonl: Optional[str] = None) -> Tuple[List[str], List[str], List[str]]:
    """Strict Q_T=0 generic texts disjoint from CODE_SEALED and PROSE_SEALED."""
    stdlib = sysconfig.get_paths()["stdlib"]
    fit_pool: List[str] = []
    for rel in H.DISCOVERY_MODS_FIT:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            fit_pool.extend(c for c in H._code_chunks_from_file(p) if H.is_clean(c) and len(c) >= 120)
    val_pool: List[str] = []
    for rel in H.DISCOVERY_MODS_VAL:
        p = os.path.join(stdlib, rel)
        if os.path.isfile(p):
            val_pool.extend(c for c in H._code_chunks_from_file(p) if H.is_clean(c) and len(c) >= 120)
    rng = random.Random(20261128)
    rng.shuffle(val_pool)
    val_code = val_pool[:n_val_code]
    if extra_jsonl and os.path.isfile(extra_jsonl):
        with open(extra_jsonl) as f:
            for line in f:
                tx = json.loads(line).get("text", "")
                if tx and H.is_clean(tx):
                    fit_pool.append(tx)
                if len(fit_pool) >= (n_ret + n_km + 256):
                    break
    rng.shuffle(fit_pool)
    need = n_ret + n_km
    if len(fit_pool) < need:
        raise RuntimeError(f"not enough strict Q_T=0 generic texts: {len(fit_pool)} < {need}")
    return fit_pool[:n_ret], fit_pool[n_ret:need], val_code


def assert_cal_disjoint(cal_prompts: Sequence[str], eval_suites: Sequence[Dict[str, Any]],
                        forbidden_demos: Optional[set] = None) -> Dict[str, int]:
    cal_demos = {ln for p in cal_prompts for ln in p.split("\n")[:-1]}
    cal_queries = {p.split("\n")[-1] for p in cal_prompts}
    cal_maps = {q.split(". Follow ")[0] for q in cal_queries if ". Follow " in q}
    ev_demos, ev_queries, ev_maps = set(), set(), set()
    for s in eval_suites:
        if s is None:
            continue
        for k in ("HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"):
            for it in s.get(k, []):
                pr = it["prompt"]
                ev_demos.update(pr.split("\n")[:-1])
                q = pr.split("\n")[-1]
                ev_queries.add(q)
                if ". Follow " in q:
                    ev_maps.add(q.split(". Follow ")[0])
    forb = set(forbidden_demos or ())
    d_ov = len(cal_demos & (ev_demos | forb))
    q_ov = len(cal_queries & ev_queries)
    m_ov = len(cal_maps & ev_maps)
    if d_ov or q_ov or m_ov:
        raise H.SealViolation(f"calibration leakage detected: demo={d_ov}, query={q_ov}, map={m_ov}")
    return {"cal_items": len(cal_prompts), "cal_unique_demos": len(cal_demos),
            "demo_overlap": d_ov, "query_overlap": q_ov, "map_overlap": m_ov}


@torch.no_grad()
def mean_kl_on_batches(mod, ref_logits: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> float:
    dev = next(mod.parameters()).device
    vals = []
    for ids, am, lp_ref in ref_logits:
        ids_d, am_d = ids.to(dev), am.to(dev)
        lp = F.log_softmax(mod(ids_d, attention_mask=am_d, use_cache=False).logits[:, :-1, :].float(), dim=-1)
        lr = lp_ref.to(dev)
        vm = am_d[:, :-1].bool() & am_d[:, 1:].bool()
        vals.append(float((lr.exp() * (lr - lp)).sum(-1)[vm].mean().item()))
    return float(np.mean(vals))


def run_dry_run() -> int:
    """CPU-only end-to-end verification of compile -> 12-gate offline reload -> retention -> release_verdict."""
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

    print("=== DRY-RUN (CPU toy Qwen3, offline reload, full retention + release_verdict) ===", flush=True)
    td = tempfile.mkdtemp(prefix="hop2_dryrun_")
    try:
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
                          tie_word_embeddings=True, rms_norm_eps=1e-6)
        mR = Qwen3ForCausalLM(cfg).eval()
        torch.manual_seed(1)
        mD = Qwen3ForCausalLM(cfg).eval()
        for m in (mR, mD):
            for p in m.parameters():
                p.data = p.data.to(torch.bfloat16)
                p.requires_grad_(False)
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(4, 250, (4, 20), generator=g)
        am = torch.ones(4, 20, dtype=torch.long)
        am[0, :3] = 0; ids[0, :3] = 0
        att_b = [(ids, am)]
        ret_b = [(torch.randint(4, 250, (4, 20), generator=g), torch.ones(4, 20, dtype=torch.long))]
        res = GN.compile_coupled_gn(mR, mD, att_b, ret_b, target_groups=[(4, 0)], up_layers=[3, 4],
                                    gn_steps=2, cg_iters=3, mu=0.5, lam_kl=2.0, heavy_ls=(4,), log=None)
        assert any(h["accepted"] for h in res.history)
        ck_dir = os.path.join(td, "ckpt_graft")
        rep = H.verify_standalone_checkpoint(res.model, mR, None, ck_dir, probe_texts=None, overwrite=True)
        assert rep["all_pass"], f"dry-run checkpoint verifier failed: {rep['gates']}"
        reloaded = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=torch.bfloat16, local_files_only=True).eval()
        sha = H.state_dict_sha256(reloaded)
        assert sha == rep["edited_state_dict_sha256"]

        # Exercise canonical-arm immutable manifest & ledger
        ledger = os.path.join(td, "ledger.jsonl")
        manifest = {"GRAFT": sha, "STOCK": H.state_dict_sha256(mR)}
        H.open_seal(ledger, "drysuite", "GRAFT", sha, manifest=manifest)
        H.open_seal(ledger, "drysuite", "STOCK", manifest["STOCK"], manifest=manifest)

        # Synthetic full predictions INCLUDING full CODE_SEALED & PROSE_SEALED retention dicts + 8 RAND arms
        rng = np.random.default_rng(7)
        preds: Dict[str, Dict[str, Any]] = {}
        n_map = {"HOP2_10KV_SEALED": 128, "HOP2_EDGE_FLIP_SEALED": 128, "HOP2_PAIRED_BOTH": 128,
                 "HOP2_9KV_5s_SEALED": 128, "HOP1_RETENTION_SEALED": 128}
        arms_acc = {"GRAFT": 0.68, "STOCK": 0.25, "SELF-GRAFT": 0.20, "SELF-SHARP": 0.30,
                    **{f"RAND-s{s}-KLM": 0.36 for s in DEFAULT_RAND_SEEDS}}
        for a, p_acc in arms_acc.items():
            preds[a] = {}
            for ep, n in n_map.items():
                u = rng.random(n)
                preds[a][ep] = {"correct": u < (0.92 if ep == "HOP1_RETENTION_SEALED" else p_acc)}
            preds[a]["CODE_SEALED"] = {
                "kl_mean": 0.007, "kl_p95": 0.03, "kl_p99": 0.055, "ppl_ratio": 1.008,
                "doc_kl": np.full(64, 0.007), "doc_nll_mod": np.full(64, 100.8),
                "doc_nll_ref": np.full(64, 100.0), "doc_ntok": np.full(64, 100.0),
                "doc_sources": [f"mod_{i % 24}.py" for i in range(64)], "n_tokens": 6400,
            }
            preds[a]["PROSE_SEALED"] = {
                "kl_mean": 0.008, "kl_p95": 0.035, "kl_p99": 0.062, "ppl_ratio": 1.009,
                "doc_kl": np.full(64, 0.008), "doc_nll_mod": np.full(64, 100.9),
                "doc_nll_ref": np.full(64, 100.0), "doc_ntok": np.full(64, 100.0),
                "doc_sources": ["handwritten-v1"] * 64, "n_tokens": 6400,
            }
        rand_arms = [f"RAND-s{s}-KLM" for s in DEFAULT_RAND_SEEDS]
        preds["RAND"], rmeta = H.conservative_rand_baseline(preds, rand_arms, H.HOP2_PRIMARY)
        verdict = H.release_verdict(preds, rep, graft="GRAFT", graft_checkpoint_sha=sha, n_boot=2000)
        assert verdict["release_pass"], f"dry-run release verdict failed: {verdict['gates']}"
        assert verdict["generic_retention"]["CODE_SEALED"]["n_clusters"] == 24
        assert verdict["generic_retention"]["CODE_SEALED"]["cluster_mode"] == "by_source_file"
        print(f"DRY-RUN PASS: gates={verdict['gates']} code_clusters={verdict['generic_retention']['CODE_SEALED']['n_clusters']} "
              f"rand_selected={ {k: v['arm'] for k, v in rmeta['selected_by_endpoint'].items()} }", flush=True)
        return 0
    finally:
        shutil.rmtree(td, ignore_errors=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Portable HOP2 Deterministic Coupled GN runner.")
    ap.add_argument("--mode", choices=("dry-run", "discovery", "sealed"), default="dry-run")
    ap.add_argument("--donor-id", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--recipient-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--donor-revision", default=None)
    ap.add_argument("--recipient-revision", default=None)
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--sealed-dir", default=None)
    ap.add_argument("--expected-suite-sha", default=None)
    ap.add_argument("--extra-qt0-jsonl", default=None)
    ap.add_argument("--out-dir", default="results/hop2_gn_run")
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--cal-n", type=int, default=96)
    ap.add_argument("--demo-mode", choices=("varied", "fixed"), default="varied")
    ap.add_argument("--up-start", type=int, default=8)
    ap.add_argument("--gn-steps", type=int, default=7)
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--mu", type=float, default=0.3)
    ap.add_argument("--lam-kl", type=float, default=2.0)
    ap.add_argument("--kl-rtol", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=32)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "dry-run":
        return run_dry_run()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.out_dir, exist_ok=True)
    preds_dir = os.path.join(args.out_dir, "preds")
    ck_dir = os.path.join(args.out_dir, "ckpt_graft")
    # Suite-bound ledger in sealed mode so zero-retry cannot be bypassed by changing --out-dir
    ledger_dir = os.path.abspath(args.sealed_dir) if (args.mode == "sealed" and args.sealed_dir) else args.out_dir
    ledger_path = os.path.join(ledger_dir, "sealed_ledger.jsonl")
    manifest_path = os.path.join(args.out_dir, "arm_manifest.json")
    os.makedirs(preds_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.recipient_id, revision=args.recipient_revision, local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mR = AutoModelForCausalLM.from_pretrained(args.recipient_id, revision=args.recipient_revision,
                                              dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    mD = AutoModelForCausalLM.from_pretrained(args.donor_id, revision=args.donor_revision,
                                              dtype=torch.bfloat16, local_files_only=args.local_only).to(dev).eval()
    for m in (mR, mD):
        for p in m.parameters():
            p.requires_grad_(False)

    sealed_suite = H.load_sealed_suite(args.sealed_dir, args.expected_suite_sha) if args.sealed_dir else None
    disc_suite = build_discovery_suite(args.n_eval)
    if args.mode == "sealed":
        if sealed_suite is None or not args.expected_suite_sha:
            raise H.SealViolation("sealed mode requires --sealed-dir and --expected-suite-sha")
        suite, suite_sha = sealed_suite, args.expected_suite_sha
        eval_splits = list(H.TASK_SPLITS) + list(H.RETENTION_SPLITS)
    else:
        suite, suite_sha = disc_suite, H.suite_sha256(disc_suite)
        eval_splits = ["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED",
                       "HOP1_RETENTION_SEALED", "CODE_SEALED", "PROSE_SEALED"]

    p_cal, _, _, _, _ = H.make_hop2_sealed(args.cal_n, 10, 2, seed=CAL_SEED_2HOP)
    if args.demo_mode == "fixed":
        pref = "\n".join(CAL_DEMOS_FIXED_2) + "\n"
        p_cal = [pref + p.split("\n")[-1] for p in p_cal]
    p_1hg, _, _, _, _ = H.make_hop2_sealed(16, 10, 2, seed=CAL_SEED_1HOP, one_hop=True)
    forb = H.sealed_hop_demo_lines(sealed_suite) if sealed_suite is not None else set()
    fw = assert_cal_disjoint(p_cal + p_1hg, [disc_suite, sealed_suite], forbidden_demos=forb)
    print(f"[firewall PASS] mode={args.mode} suite_sha={suite_sha[:12]}.. {fw}", flush=True)

    ret_txt, km_txt, _ = build_generic_fit_texts(32, 32, 48, extra_jsonl=args.extra_qt0_jsonl)
    corpus_sha = hashlib.sha256("\n".join(ret_txt + km_txt).encode("utf-8")).hexdigest()

    tok.padding_side = "right"
    enc_ret = tok(ret_txt, return_tensors="pt", padding=True, truncation=True, max_length=160)
    enc_km = tok(km_txt, return_tensors="pt", padding=True, truncation=True, max_length=160)
    ret_b = GN.make_batches(enc_ret, 8)
    km_batches = GN.make_batches(enc_km, 8)
    ref_km = []
    with torch.no_grad():
        for ids, am in km_batches:
            lp = F.log_softmax(mR(ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float(), dim=-1).cpu()
            ref_km.append((ids, am, lp))

    tok.padding_side = "left"
    cal_b = GN.make_batches(tok(p_cal, return_tensors="pt", padding=True), 8)
    hg_b = GN.make_batches(tok(p_1hg, return_tensors="pt", padding=True), 8)
    ret_all = ret_b + hg_b
    up_layers = range(args.up_start, 20)
    rsets = rand_head_sets(DEFAULT_RAND_SEEDS)

    # Compile GRAFT, verify ALL 12 standalone checkpoint gates BEFORE evaluating offline reload!
    print("[compile] GRAFT ...", flush=True)
    g_res = GN.compile_coupled_gn(mR, mD, cal_b, ret_all, BRIDGE7, up_layers=up_layers,
                                  gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=args.mu, lam_kl=args.lam_kl)
    target_km = mean_kl_on_batches(g_res.model, ref_km)
    rep = H.verify_standalone_checkpoint(g_res.model, mR, tok, ck_dir, expected_n_tensors=len(mR.state_dict()), overwrite=True)
    if not rep["all_pass"]:
        raise RuntimeError(f"GRAFT standalone checkpoint failed verification BEFORE evaluation: {rep['gates']}")
    del g_res
    GN.free_cache(torch.device(dev))

    m_graft = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    for p in m_graft.parameters():
        p.requires_grad_(False)
    graft_sha = H.state_dict_sha256(m_graft)
    if graft_sha != rep["edited_state_dict_sha256"]:
        raise H.SealViolation("reloaded GRAFT state_dict SHA mismatch vs verified checkpoint report")

    # Compile & strictly KL-match all controls BEFORE opening the seal (builds immutable arm_manifest)
    arm_manifest: Dict[str, str] = {"STOCK": H.state_dict_sha256(mR), "DONOR": H.state_dict_sha256(mD), "GRAFT": graft_sha}
    arm_dirs: Dict[str, str] = {"GRAFT": ck_dir}
    control_specs = [
        ("SELF-GRAFT", mR, BRIDGE7, up_layers, True, 1.8, {(l, g): (min(l + 2, mR.config.num_hidden_layers - 1), g) for l, g in BRIDGE7}, False, True),
        ("SELF-SHARP", mR, BRIDGE7, up_layers, True, 1.8, None, False, True),
        ("SHUF-TEACHER", mD, BRIDGE7, up_layers, True, None, None, True, True),
        ("ABL-QK-ONLY", mD, BRIDGE7, [], True, None, None, False, False),
        ("ABL-VOMLP-ONLY", mD, BRIDGE7, up_layers, False, None, None, False, True),
        *[(f"RAND-s{s}-KLM", mD, hs, up_layers, True, None, None, False, True) for s, hs in rsets.items()],
    ]
    ctrl_meta: Dict[str, Any] = {}
    for tag, mT, grp, upl, eqk, beta, tmap, shuf, do_klm in control_specs:
        print(f"[compile] {tag} ...", flush=True)
        r = GN.compile_coupled_gn(mR, mT, cal_b, ret_all, grp, up_layers=upl, edit_qk=eqk,
                                  gn_steps=args.gn_steps, cg_iters=args.cg_iters, mu=args.mu, lam_kl=args.lam_kl,
                                  self_sharp_beta=beta, teacher_map=tmap, shuffled_teacher=shuf)
        if do_klm:
            km_res = GN.kl_matched_alpha(mR, r.deltas, lambda m: mean_kl_on_batches(m, ref_km),
                                         target_km, rtol=args.kl_rtol, strict=True)
            mod = km_res["model"]
            ctrl_meta[tag] = {"alpha": km_res["alpha"], "km_kl": km_res["kl"], "rel_err": km_res["rel_err"]}
        else:
            mod = r.model
            ctrl_meta[tag] = {"alpha": 1.0, "km_kl": mean_kl_on_batches(mod, ref_km)}
        cdir = os.path.join(args.out_dir, f"ckpt_{tag}")
        mod.save_pretrained(cdir, safe_serialization=True)
        rel = AutoModelForCausalLM.from_pretrained(cdir, dtype=torch.bfloat16, local_files_only=True).eval()
        arm_manifest[tag] = H.state_dict_sha256(rel)
        arm_dirs[tag] = cdir
        del r, mod, rel
        GN.free_cache(torch.device(dev))

    with open(manifest_path, "x" if args.mode == "sealed" else "w") as f:
        json.dump({"suite_sha256": suite_sha, "corpus_sha256": corpus_sha, "arms": arm_manifest}, f, indent=2, sort_keys=True)

    # Evaluate every arm strictly from immutable manifest + offline reload
    def eval_and_save(tag: str, mod):
        sha = H.state_dict_sha256(mod)
        if args.mode == "sealed":
            H.open_seal(ledger_path, suite_sha, tag, sha, manifest=arm_manifest)
        P = H.evaluate_arm(mod, tok, suite, ref_mod=mR, bs=args.bs, splits=eval_splits)
        H.save_predictions(os.path.join(preds_dir, f"preds_{tag}.json"), tag, P, suite_sha, sha)
        print(f"  [eval {tag:16s}] 10KV={P['HOP2_10KV_SEALED']['correct'].mean():.4f} "
              f"Flip={P['HOP2_EDGE_FLIP_SEALED']['correct'].mean():.4f} "
              f"9KV5s={P['HOP2_9KV_5s_SEALED']['correct'].mean():.4f} "
              f"1Hop={P['HOP1_RETENTION_SEALED']['correct'].mean():.4f} "
              f"CodeKL={P['CODE_SEALED']['kl_mean']:.4f} ProseKL={P['PROSE_SEALED']['kl_mean']:.4f}", flush=True)

    eval_and_save("STOCK", mR)
    eval_and_save("DONOR", mD)
    eval_and_save("GRAFT", m_graft)
    del m_graft
    GN.free_cache(torch.device(dev))

    for tag in [c[0] for c in control_specs]:
        mod = AutoModelForCausalLM.from_pretrained(arm_dirs[tag], dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        eval_and_save(tag, mod)
        del mod
        GN.free_cache(torch.device(dev))

    paths = [os.path.join(preds_dir, f) for f in sorted(os.listdir(preds_dir)) if f.startswith("preds_")]
    P_all = H.load_predictions(paths, expected_suite_sha=suite_sha, expected_manifest=arm_manifest)
    rand_arms = [f"RAND-s{s}-KLM" for s in DEFAULT_RAND_SEEDS]
    P_all["RAND"], rand_meta = H.conservative_rand_baseline(P_all, rand_arms, H.HOP2_PRIMARY)
    verdict = H.release_verdict(P_all, rep, graft="GRAFT", graft_checkpoint_sha=graft_sha)
    abl_cmp = H.compare_arms(P_all, graft="GRAFT", baselines=("SHUF-TEACHER", "ABL-QK-ONLY", "ABL-VOMLP-ONLY"),
                             primary=H.HOP2_PRIMARY, retention=("HOP1_RETENTION_SEALED",), strict=True)
    summary = {
        "mode": args.mode, "suite_sha256": suite_sha, "corpus_sha256": corpus_sha, "firewall": fw,
        "arm_manifest": arm_manifest, "controls_meta": ctrl_meta, "rand_conservative": rand_meta,
        "checkpoint_report": rep, "release_verdict": verdict, "ablations_comparison": abl_cmp,
        "total_sec": round(time.time() - t_all, 1),
    }
    out_summary = os.path.join(args.out_dir, "run_summary.json")
    with open(out_summary, "w") as f:
        json.dump(H._jsonable(summary), f, indent=2, default=str)
    print("\n" + H.format_comparison_table(verdict["comparison"]), flush=True)
    print(f"\nRELEASE_PASS={verdict['release_pass']} gates={verdict['gates']} -> {out_summary}", flush=True)
    return 0 if verdict["release_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
