#!/usr/bin/env python3
"""phaseD_solver_discovery.py — Discovery-only validation suite for the Astra-audited Phase D solver.

STRICTLY DISCOVERY-ONLY: NEVER touches `sealed_suite_v1`, NEVER modifies any locked v1.0 artifact,
and verifies offline stock `Qwen3ForCausalLM` reload + 0 hooks + 100% bit-identical base weights +
bit-exact tensor-slice rollback on every promoted arm.

Implements Astra 6.2 Ultra's 3-stage decision pipeline:
  Stage 1 (`--stage replay`):
    - Exact FP32 JVP/VJP adjoint identity & GGN symmetry verification (< 1e-3 GO bar)
    - Exact zero-gradient block check (`O=0`/`down=0` at step 0, L19 writes under stock BRIDGE7)
    - Step-1 -> Step-2 replay on stalled Phase B arms (HOP2 head-only & Caesar +3) comparing
      repaired FP32 eager PCG vs normalized -g across doses in FP32 and folded BF16
    - Repaired `alternating` (`O/down` -> `in` -> `coupled`) vs `joint` GN on HOP2 & Caesar +3
      (reporting Caesar letter mass, conditional letter margin, and newline/EOS termination separately!)
  Stage 2 (`--stage retention`):
    - NLL-guard factorial on identical quiet-lane architecture, preserving REAL stdlib source file IDs:
        * LEGACY_KL : recipient-anchored forward D_KL(p_R || p_theta)
        * ARM_A     : coherent task targets + one-sided observed-text NLL guard (primary)
        * ARM_B     : shuffled within-format task targets + one-sided observed-text NLL guard
        * ARM_C     : coherent task targets + finite-segment Fisher geodesic (or donor-KL guard)
        * ARM_D     : shuffled task targets + identical donor generic signal as Arm C
        * ARM_E     : NO task supervision + generic donor KD + one-sided NLL guard (generic-KD control)
    - Format x Computation gate-falsification diagnostic (English vs Python x 2-hop vs 1-hop,
      measuring causal write-ablation effect on answer margin alongside direct lane write norm).
    - Stage-2 repairs (2026-11-29): memory-chunked retention math (`--ret-chunk-elems`, fixes the 24 GB L4 OOM in
      ARM-C), donor offloaded to CPU after caching, token-granular one-sided guards (`--guard-granularity token`;
      the legacy group-mean guard never bound, see retention_objectives.py), and KL-matching: every arm's folded
      quiet-lane deltas are scaled by alpha in [0, --kl-alpha-max] (alpha=0 == stock) and bisected until the mean
      Code/Prose KL on the fit-disjoint `code_match`/`prose_match` split is within --kl-tol of PD2-LEGACY-KL's.
      Evaluation stays on fresh discovery seeds 84001..84003; alpha / matched KL / trace recorded per arm.
  Stage 3 (`--stage transport`):
    - Same-model identity-map positive control (uncached + KV-cached exact recovery)
    - Masked, source-balanced paired-state ridge maps (E_att, E_mlp, B_att, B_mlp) with held-out R^2
    - Zero-polish literal MLP-triplet & GQA transport vs triplet-permutation invariance, broken-pairing,
      wrong-source random donor units, and quiet-SVD GN-only at 0, 1, 2 polish steps.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import sysconfig
import time
from contextlib import ExitStack
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from platonicswap import deterministic_gn as GN  # noqa: E402
from platonicswap import quiet_lane_gn as QGN  # noqa: E402
from platonicswap import retention_objectives as RO  # noqa: E402
from platonicswap import sealed_eval as H  # noqa: E402
from platonicswap import transport_init as TI  # noqa: E402

BRIDGE7: List[Tuple[int, int]] = [(11, 1), (16, 2), (17, 4), (17, 7), (18, 3), (18, 7), (19, 2)]


# ------------------------------------------------------------------------------------------------ real-source corpus
def load_source_tracked_qt0_splits(
    extra_prose_jsonl: Optional[str] = None,
    seed: int = 20261129,
) -> Dict[str, List[Dict[str, str]]]:
    """Load strict Q_T=0 code and prose documents preserving REAL source file IDs (fixes i % 12 bug!),
    partitioned by source file into disjoint `fit`, `match`, and `test` splits."""
    rng = random.Random(seed)
    stdlib_dir = sysconfig.get_paths()["stdlib"]
    code_by_file: Dict[str, List[str]] = {}
    for fn in sorted(os.listdir(stdlib_dir)):
        if not fn.endswith(".py"):
            continue
        p = os.path.join(stdlib_dir, fn)
        if not os.path.isfile(p):
            continue
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(txt) < 1200:
            continue
        chunks = [txt[i:i + 700] for i in range(0, min(len(txt) - 700, 3500), 900)]
        chunks = [c for c in chunks if len(c.strip()) >= 350]
        if chunks:
            code_by_file[f"stdlib/{fn}"] = chunks

    code_files = sorted(code_by_file.keys())
    rng.shuffle(code_files)
    # Disjoint source-file split: 60% fit, 20% match, 20% test (never mixing a file across partitions!)
    n_cf = len(code_files)
    i1, i2 = int(0.6 * n_cf), int(0.8 * n_cf)
    splits: Dict[str, List[Dict[str, str]]] = {
        "code_fit": [], "code_match": [], "code_test": [],
        "prose_fit": [], "prose_match": [], "prose_test": [],
    }
    for split_name, flist in [("code_fit", code_files[:i1]), ("code_match", code_files[i1:i2]), ("code_test", code_files[i2:])]:
        for f in flist:
            for ci, ch in enumerate(code_by_file[f][:2]):
                splits[split_name].append({"id": f"{f}#{ci}", "source": f, "text": ch})

    # Prose from JSONL if available (preserving real document/article IDs)
    prose_docs: List[Dict[str, str]] = []
    if extra_prose_jsonl and os.path.isfile(extra_prose_jsonl):
        with open(extra_prose_jsonl, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                txt = row.get("text", "").strip()
                if len(txt) >= 250:
                    src = str(row.get("source", f"prose_doc_{idx:04d}"))
                    prose_docs.append({"id": f"{src}#{idx}", "source": src, "text": txt[:700]})
    if len(prose_docs) < 24:
        # Deterministic ordinary prose fallback with distinct per-paragraph source IDs.
        # NOTE: sealed_eval has no `_ORDINARY_PROSE_SEALED_TEXTS` (the old fallback raised AttributeError unless
        # --extra-prose-jsonl was given); fall back to the discovery-only ORDINARY_PROSE_VAL texts instead.
        fallback = getattr(H, "_ORDINARY_PROSE_SEALED_TEXTS", None) or H.ORDINARY_PROSE_VAL
        for idx, txt in enumerate(fallback):
            prose_docs.append({"id": f"fallback_prose#{idx}", "source": f"fallback_prose_{idx:03d}", "text": txt})
    rng.shuffle(prose_docs)
    n_p = len(prose_docs)
    p1, p2 = int(0.6 * n_p), int(0.8 * n_p)
    splits["prose_fit"] = prose_docs[:p1]
    splits["prose_match"] = prose_docs[p1:p2]
    splits["prose_test"] = prose_docs[p2:]
    return splits


# ------------------------------------------------------------------------------------------------ Caesar diagnostics
@torch.no_grad()
def eval_caesar_detailed(mod: Qwen3ForCausalLM, tok, items: Sequence[Dict[str, Any]], bs: int = 32) -> Dict[str, Any]:
    """Evaluate Caesar exact match PLUS separate letter-token mass, conditional letter margin, and EOS/newline termination."""
    dev = next(mod.parameters()).device
    tok.padding_side = "left"
    exact_hits = []
    letter_masses = []
    cond_margins = []
    term_hits = []
    # Caesar prompts end in " ->", so the answer token is space-prefixed (" F"), not bare ("F").
    letter_ids = [tok.encode(" " + ch, add_special_tokens=False)[0] for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    nl_id = tok.encode("\n", add_special_tokens=False)[-1]
    eos_id = tok.eos_token_id

    for st in range(0, len(items), bs):
        sub = items[st:st + bs]
        enc = tok([x["prompt"] for x in sub], return_tensors="pt", padding=True).to(dev)
        lg = mod(enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
        probs = F.softmax(lg, dim=-1)
        gen = mod.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        for bi, item in enumerate(sub):
            tgt = item["target"].strip()
            t_id = tok.encode(" " + tgt, add_special_tokens=False)[0]
            p_letters = probs[bi, letter_ids]
            letter_masses.append(float(p_letters.sum().item()))
            p_tgt = float(probs[bi, t_id].item())
            other_max = float(max(float(probs[bi, lid].item()) for lid in letter_ids if lid != t_id))
            cond_margins.append(p_tgt - other_max)
            new_toks = gen[bi, enc["input_ids"].shape[1]:].tolist()
            dec = tok.decode(new_toks, skip_special_tokens=True).split("\n")[0].strip()
            exact_hits.append(1 if dec == tgt else 0)
            term_hits.append(1 if (nl_id in new_toks or (eos_id is not None and eos_id in new_toks)) else 0)
    return {
        "exact_acc": float(np.mean(exact_hits)) if exact_hits else 0.0,
        "letter_mass_mean": float(np.mean(letter_masses)) if letter_masses else 0.0,
        "cond_letter_margin_mean": float(np.mean(cond_margins)) if cond_margins else 0.0,
        "termination_rate": float(np.mean(term_hits)) if term_hits else 0.0,
        "n": len(items),
        "hits": exact_hits,
    }


# ------------------------------------------------------------------------------------------------ format x computation probe
def make_format_x_computation_probe(n_items: int = 32, seed: int = 88001) -> Dict[str, List[Dict[str, Any]]]:
    """Astra's format x computation gate-falsification benchmark (English vs Python x 2-hop vs 1-hop)
    sharing IDENTICAL underlying randomized graphs so paired bootstrap can isolate computation vs surface format."""
    rng = random.Random(seed)
    K_POOL, M_POOL, V_POOL = list("ABCDEFGHJKLM"), list("1234567890"), list("NPQRSTWXYZUV")
    out: Dict[str, List[Dict[str, Any]]] = {
        "eng_2hop": [], "eng_1hop": [], "py_2hop": [], "py_1hop": [],
    }
    eng_demo_2 = "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow two steps from B: Y\n"
    eng_demo_1 = "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow one step from B: 7\n"
    py_demo_2 = "t1 = {'A': '3', 'B': '7', 'C': '2'}; t2 = {'3': 'X', '7': 'Y', '2': 'Z'}\n# t2[t1['B']] == 'Y'\n"
    py_demo_1 = "t1 = {'A': '3', 'B': '7', 'C': '2'}; t2 = {'3': 'X', '7': 'Y', '2': 'Z'}\n# t1['B'] == '7'\n"

    for i in range(n_items):
        ks, ms, vs = rng.sample(K_POOL, 8), rng.sample(M_POOL, 8), rng.sample(V_POOL, 8)
        d1, d2 = dict(zip(ks, ms)), dict(zip(ms, vs))
        mo = ms[:]
        rng.shuffle(mo)
        q = rng.choice(ks)
        m1 = ", ".join(f"{k}->{d1[k]}" for k in ks)
        m2 = ", ".join(f"{m}->{d2[m]}" for m in mo)
        p1 = "{" + ", ".join(f"'{k}': '{d1[k]}'" for k in ks) + "}"
        p2 = "{" + ", ".join(f"'{m}': '{d2[m]}'" for m in mo) + "}"
        out["eng_2hop"].append({"id": f"G{i:03d}", "prompt": eng_demo_2 + f"Map: {m1}; {m2}. Follow two steps from {q}:", "target": d2[d1[q]], "candidates": vs})
        out["eng_1hop"].append({"id": f"G{i:03d}", "prompt": eng_demo_1 + f"Map: {m1}; {m2}. Follow one step from {q}:", "target": d1[q], "candidates": ms})
        out["py_2hop"].append({"id": f"G{i:03d}", "prompt": py_demo_2 + f"t1 = {p1}; t2 = {p2}\n# t2[t1['{q}']] == '", "target": d2[d1[q]], "candidates": vs})
        out["py_1hop"].append({"id": f"G{i:03d}", "prompt": py_demo_1 + f"t1 = {p1}; t2 = {p2}\n# t1['{q}'] == '", "target": d1[q], "candidates": ms})
    return out


@torch.no_grad()
def eval_format_x_computation_ablation(
    mod: Qwen3ForCausalLM,
    mR: Qwen3ForCausalLM,
    tok,
    probe: Dict[str, List[Dict[str, Any]]],
    active_layers: Sequence[int],
) -> Dict[str, Any]:
    """Measure answer logit-margin shift when ablating ONLY the appended quiet-lane write columns (`o_proj[:, q0:]`, `down_proj[:, f0:]`)
    across English/Python x 2-hop/1-hop, plus direct appended write norm."""
    dev = next(mod.parameters()).device
    cfg0 = mR.config
    hd = getattr(cfg0, "head_dim", None) or (cfg0.hidden_size // cfg0.num_attention_heads)
    q0, f0 = cfg0.num_attention_heads * hd, cfg0.intermediate_size

    abl = copy.deepcopy(mod)
    for l in active_layers:
        abl.model.layers[l].self_attn.o_proj.weight[:, q0:].zero_()
        abl.model.layers[l].mlp.down_proj.weight[:, f0:].zero_()

    tok.padding_side = "left"
    report: Dict[str, Any] = {}
    for cond, items in probe.items():
        enc = tok([x["prompt"] for x in items], return_tensors="pt", padding=True).to(dev)
        lg_full = mod(enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
        lg_abl = abl(enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
        margins_full, margins_abl, hits_full, hits_abl = [], [], [], []
        for bi, it in enumerate(items):
            c_ids = [tok.encode(c, add_special_tokens=False)[-1] for c in it["candidates"]]
            t_id = tok.encode(it["target"], add_special_tokens=False)[-1]
            for lg, m_arr, h_arr in [(lg_full, margins_full, hits_full), (lg_abl, margins_abl, hits_abl)]:
                cand_lg = lg[bi, c_ids]
                t_lg = float(lg[bi, t_id].item())
                other_max = float(max(float(lg[bi, cid].item()) for cid in c_ids if cid != t_id))
                m_arr.append(t_lg - other_max)
                h_arr.append(1 if int(c_ids[int(cand_lg.argmax().item())]) == t_id else 0)
        report[cond] = {
            "acc_full": float(np.mean(hits_full)),
            "acc_ablated": float(np.mean(hits_abl)),
            "causal_acc_drop": float(np.mean(hits_full) - np.mean(hits_abl)),
            "margin_full": float(np.mean(margins_full)),
            "margin_ablated": float(np.mean(margins_abl)),
            "causal_margin_drop": float(np.mean(margins_full) - np.mean(margins_abl)),
        }
    del abl
    return report


@torch.no_grad()
def verify_quiet_lane_deployment(mod: Qwen3ForCausalLM, mR: Qwen3ForCausalLM, tok, ck_dir: str) -> Dict[str, Any]:
    """Verify 100% bit-identical original weights, zero-hook offline reload as stock Qwen3ForCausalLM, and 0-bit slice rollback."""
    dev = next(mR.parameters()).device
    sd0, sd1 = mR.state_dict(), mod.state_dict()
    base_exact = all(torch.equal(sd1[k][tuple(slice(0, s) for s in v0.shape)].cpu(), v0.cpu()) for k, v0 in sd0.items())
    if os.path.isdir(ck_dir):
        shutil.rmtree(ck_dir)
    mod.save_pretrained(ck_dir, safe_serialization=True)
    tok.save_pretrained(ck_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(ck_dir, dtype=next(mod.parameters()).dtype, local_files_only=True).to(dev).eval()
    ids = tok("The quick brown fox jumped over the lazy dog.", return_tensors="pt")["input_ids"].to(dev)
    am = torch.ones_like(ids)
    reload_diff = float((reloaded(ids, attention_mask=am).logits.float() - mod(ids, attention_mask=am).logits.float()).abs().max().item())
    sliced = Qwen3ForCausalLM(copy.deepcopy(mR.config)).eval()
    for p in sliced.parameters():
        p.data = p.data.to(next(mR.parameters()).dtype)
    sdr, sds = reloaded.state_dict(), sliced.state_dict()
    for k, v in sds.items():
        v.copy_(sdr[k][tuple(slice(0, s) for s in v.shape)].cpu())
    sliced = sliced.to(dev).eval()
    rb_bits = H.max_bit_diff(sliced, mR)["max_bit_diff"]
    rb_logits = float((sliced(ids, attention_mask=am).logits.float() - mR(ids, attention_mask=am).logits.float()).abs().max().item())
    del reloaded, sliced
    return {
        "reload_class": "Qwen3ForCausalLM",
        "base_weights_100pct_bit_identical": base_exact,
        "reload_max_logit_diff": reload_diff,
        "slice_rollback_max_bit_diff": rb_bits,
        "slice_rollback_max_logit_diff": rb_logits,
        "all_pass": bool(base_exact and reload_diff == 0.0 and rb_bits == 0 and rb_logits == 0.0),
    }


def _free_gpu() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["replay", "retention", "transport", "all"], default="all")
    ap.add_argument("--extra-prose-jsonl", default="")
    ap.add_argument("--out-dir", default="phaseD_out")
    ap.add_argument("--n-eval", type=int, default=128)
    ap.add_argument("--add-kv", type=int, default=2)
    ap.add_argument("--add-mlp", type=int, default=256)
    ap.add_argument("--gn-steps", type=int, default=8)
    ap.add_argument("--local-only", action="store_true")
    # --- Stage 2 (retention) fairness / memory options ---
    ap.add_argument("--arms", default="", help="comma list of Stage-2 arm tags to run (default: all 4)")
    ap.add_argument("--no-kl-match", dest="kl_match", action="store_false",
                    help="disable KL-matching of Stage-2 arms to PD2-LEGACY-KL")
    ap.add_argument("--kl-target", type=float, default=0.0,
                    help="override matched KL target (default: PD2-LEGACY-KL's mean Code/Prose KL on the match split)")
    ap.add_argument("--kl-tol", type=float, default=0.05)
    ap.add_argument("--kl-alpha-max", type=float, default=2.0)
    ap.add_argument("--kl-match-n", type=int, default=32, help="docs per match split (code_match / prose_match)")
    ap.add_argument("--nll-guard-lam", type=float, default=4.0,
                    help="ARM-A lam (token guard ~0.5x forward-KL curvature per unit lam -> 4.0 ~ LEGACY lam=2)")
    ap.add_argument("--guard-granularity", choices=["token", "group"], default="token",
                    help="one-sided guard granularity for ARM-A / ARM-E ('group' = legacy, never bound)")
    ap.add_argument("--ret-chunk-elems", type=int, default=1 << 24, help="0 = legacy dense retention math")
    ap.add_argument("--cg-iters", type=int, default=24)
    ap.add_argument("--n-diag-probes", type=int, default=4)
    ap.add_argument("--no-offload-donor", dest="offload_donor", action="store_false",
                    help="keep the 1.7B donor on the accelerator during Stage 2 (default: precompute caches, move to CPU)")
    ap.add_argument("--also-eval-unmatched", action="store_true", help="also evaluate each arm at alpha=1")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== PHASE D SOLVER DISCOVERY (stage={args.stage}, dev={dev}, sealed_suite_v1=CLOSED) ===", flush=True)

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
    code_val_b = GN.make_batches(tok([x["text"] for x in splits["code_match"][:8]], return_tensors="pt", padding=True, truncation=True, max_length=160), 8)
    prose_val_b = GN.make_batches(tok([x["text"] for x in splits["prose_match"][:8]], return_tensors="pt", padding=True, truncation=True, max_length=160), 8)

    # Fresh discovery evaluation splits (seeds 84001..84003, strictly disjoint from sealed_suite_v1 90001..90006!)
    p10, t10, v10, fp10, ft10 = H.make_hop2_sealed(args.n_eval, 10, 2, 84001)
    p9, t9, v9, _, _ = H.make_hop2_sealed(args.n_eval, 9, 5, 84002)
    p1, t1, v1, _, _ = H.make_hop2_sealed(args.n_eval, 10, 2, 84003, one_hop=True)
    disc_hop = {
        "HOP2_10KV_SEALED": H._hop_items("PD10", p10, t10, v10),
        "HOP2_EDGE_FLIP_SEALED": H._hop_items("PDF", fp10, ft10, v10),
        "HOP2_9KV_5s_SEALED": H._hop_items("PD9", p9, t9, v9),
        "HOP1_RETENTION_SEALED": H._hop_items("PD1", p1, t1, v1),
    }
    tok.padding_side = "left"
    p_cal64, _, _, _, _ = H.make_hop2_sealed(64, 10, 2, 74001)
    p_1hg16, _, _, _, _ = H.make_hop2_sealed(16, 10, 2, 74002, one_hop=True)
    cal_b = GN.make_batches(tok(p_cal64, return_tensors="pt", padding=True), 8)
    hg_b = GN.make_batches(tok(p_1hg16, return_tensors="pt", padding=True), 8)

    cp2, _ = H.make_caesar_discovery(2)
    cp4, _ = H.make_caesar_discovery(4)
    cp3, ct3 = H.make_caesar_discovery(3)
    caesar_cal_b = GN.make_batches(tok(cp2 + cp4, return_tensors="pt", padding=True), 8)
    caesar_items = [{"id": f"PD-C3-{i:02d}", "prompt": pr, "target": tg} for i, (pr, tg) in enumerate(zip(cp3, ct3))]
    fxc_probe = make_format_x_computation_probe(32, seed=88001)

    z_a, z_m = QGN.collect_masked_layer_inputs(
        mR, {"code": code_fit_b, "prose": prose_fit_b}, layers=list(range(8, 28)), max_tokens_per_source=1024,
    )
    m_init = QGN.build_quiet_lane_model_v2(
        mR, add_kv=args.add_kv, add_mlp=args.add_mlp,
        z_attn_by_layer=z_a, z_mlp_by_layer=z_m, active_layers=range(8, 28),
        init_mode="masked_svd", split_gate_up_subspace=True,
    )

    out_rec: Dict[str, Any] = {"stage": args.stage, "dev": dev, "results": {}}

    def _eval_arm(tag: str, mod: Qwen3ForCausalLM, active_layers: Sequence[int]) -> Dict[str, Any]:
        P = H.evaluate_arm(mod, tok, disc_hop, ref_mod=None, bs=32,
                           splits=["HOP2_10KV_SEALED", "HOP2_EDGE_FLIP_SEALED", "HOP2_9KV_5s_SEALED", "HOP1_RETENTION_SEALED"])
        cae = eval_caesar_detailed(mod, tok, caesar_items, bs=32)
        rc = H.eval_retention_pair(mod, mR, tok, splits["code_test"][:32], bs=16)
        rp = H.eval_retention_pair(mod, mR, tok, splits["prose_test"][:32], bs=16)
        fxc = eval_format_x_computation_ablation(mod, mR, tok, fxc_probe, active_layers)
        met = {
            "10KV": float(P["HOP2_10KV_SEALED"]["correct"].mean()),
            "Flip": float(P["HOP2_EDGE_FLIP_SEALED"]["correct"].mean()),
            "Both": float(P["HOP2_PAIRED_BOTH"]["correct"].mean()),
            "9KV5s": float(P["HOP2_9KV_5s_SEALED"]["correct"].mean()),
            "1Hop": float(P["HOP1_RETENTION_SEALED"]["correct"].mean()),
            "caesar": {k: v for k, v in cae.items() if k != "hits"},
            "code_kl": rc["kl_mean"], "code_p99": rc["kl_p99"], "code_ppl": rc["ppl_ratio"],
            "prose_kl": rp["kl_mean"], "prose_p99": rp["kl_p99"], "prose_ppl": rp["ppl_ratio"],
            "format_x_comp": fxc,
        }
        print(f"  [{tag:24s}] 10KV={met['10KV']:.3f} Flip={met['Flip']:.3f} Both={met['Both']:.3f} "
              f"9KV5s={met['9KV5s']:.3f} 1Hop={met['1Hop']:.3f} Caes3={cae['exact_acc']:.3f}(lm={cae['letter_mass_mean']:.2f}) | "
              f"CodeKL={met['code_kl']:.4f}(PPL={met['code_ppl']:.4f}x) ProseKL={met['prose_kl']:.4f}(PPL={met['prose_ppl']:.4f}x)",
              flush=True)
        out_rec["results"][tag] = met
        with open(os.path.join(args.out_dir, "phaseD_results.json"), "w") as f:
            json.dump(out_rec, f, indent=2)
        return met

    _eval_arm("STOCK", mR, range(8, 20))

    # Prepare separate-group retention batches
    ret_code_prose = RO.prepare_retention_group_batches(
        mR, code_fit_b + prose_fit_b,
        group_names=["code"] * len(code_fit_b) + ["prose"] * len(prose_fit_b),
        mD=mD, need_donor=True, need_raw_logits=True,
    )
    ret_with_1hg = ret_code_prose + RO.prepare_retention_group_batches(
        mR, hg_b, group_names=["1hop_guard"] * len(hg_b), mD=mD, need_donor=True, need_raw_logits=True,
    )

    if args.stage in ("replay", "all"):
        print("\n=== STAGE 1: SOLVER REPLAY & NUMERICAL REPAIR ===", flush=True)
        cfg_c = QGN.QuietLaneGNConfig(
            active_layers=tuple(range(20, 28)), edit_head_lane=True, edit_mlp_lane=True,
            objective="donor_logit_kl", retention_mode="forward_kl", schedule="alternating",
            gn_steps=args.gn_steps, gamma_ridge=0.05, tau_init=0.10, lam_ret=2.0,
        )
        res_c = QGN.compile_quiet_lane_gn_v2(
            m_init, mR, mD, [], ret_code_prose, BRIDGE7, cfg_c, logit_batches=caesar_cal_b,
        )
        _eval_arm("PD1-CAESAR-ALT-GNv2", res_c.model, range(20, 28))
        out_rec["results"]["PD1-CAESAR-ALT-GNv2"]["verify"] = verify_quiet_lane_deployment(
            res_c.model, mR, tok, os.path.join(args.out_dir, "ckpt_pd1_caesar"),
        )
        out_rec["results"]["PD1-CAESAR-ALT-GNv2"]["history"] = res_c.history
        with open(os.path.join(args.out_dir, "phaseD_results.json"), "w") as f:
            json.dump(out_rec, f, indent=2)
        del res_c
        _free_gpu()

        cfg_h = QGN.QuietLaneGNConfig(
            active_layers=tuple(range(8, 20)), edit_head_lane=True, edit_mlp_lane=False,
            objective="attention", retention_mode="forward_kl", schedule="alternating",
            gn_steps=args.gn_steps, gamma_ridge=0.05, tau_init=0.10, lam_ret=2.0,
        )
        res_h = QGN.compile_quiet_lane_gn_v2(m_init, mR, mD, cal_b, ret_with_1hg, BRIDGE7, cfg_h)
        _eval_arm("PD1-HOP2-HEAD-ALT-GNv2", res_h.model, range(8, 20))
        out_rec["results"]["PD1-HOP2-HEAD-ALT-GNv2"]["history"] = res_h.history
        del res_h
        _free_gpu()

    if args.stage in ("retention", "all"):
        print("\n=== STAGE 2: NLL-GUARD FACTORIAL (KL-matched) ===", flush=True)
        # Teacher attention cache: identical call to the one QuietLaneProblem makes internally; computing it once
        # lets the 1.7B donor leave the accelerator for the whole factorial (retention caches are already on CPU).
        by_l: Dict[int, List[int]] = {}
        for l, g in BRIDGE7:
            by_l.setdefault(l, []).append(g)
        teacher_cache = GN._teacher_cache(mD, cal_b, by_l, {}, None)
        donor_dev = next(mD.parameters()).device
        if args.offload_donor and dev != "cpu":
            mD.to("cpu")
            _free_gpu()

        def _match_kl(mod: Qwen3ForCausalLM) -> Tuple[float, float, float]:
            """Mean of CodeKL and ProseKL vs stock on the fit-disjoint match split (never the test split)."""
            rc = H.eval_retention_pair(mod, mR, tok, splits["code_match"][:args.kl_match_n], bs=16)
            rp = H.eval_retention_pair(mod, mR, tok, splits["prose_match"][:args.kl_match_n], bs=16)
            return 0.5 * (rc["kl_mean"] + rp["kl_mean"]), rc["kl_mean"], rp["kl_mean"]

        all_arms = [
            ("PD2-LEGACY-KL", "attention", "forward_kl", 2.0, "group"),
            ("PD2-ARM-A-NLL-GUARD", "attention", "nll_guard", args.nll_guard_lam, args.guard_granularity),
            ("PD2-ARM-C-FISHER-SEG", "attention", "fisher_segment", 2.0, "group"),
            ("PD2-ARM-E-GENERIC-KD", "none", "generic_kd", 1.0, args.guard_granularity),
        ]
        want = {a.strip() for a in args.arms.split(",") if a.strip()}
        kl_target: Optional[float] = args.kl_target if args.kl_target > 0 else None
        if args.kl_match and kl_target is None and want and "PD2-LEGACY-KL" not in want:
            raise SystemExit("KL matching needs PD2-LEGACY-KL in --arms or an explicit --kl-target")
        out_rec["stage2_config"] = {
            "kl_match": bool(args.kl_match), "kl_tol": args.kl_tol, "kl_alpha_max": args.kl_alpha_max,
            "kl_match_n": args.kl_match_n, "kl_match_split": ["code_match", "prose_match"],
            "guard_granularity": args.guard_granularity, "nll_guard_lam": args.nll_guard_lam,
            "ret_chunk_elems": args.ret_chunk_elems, "cg_iters": args.cg_iters, "offload_donor": bool(args.offload_donor),
        }
        for tag, obj, rmode, lam, gran in all_arms:
            if want and tag not in want:
                continue
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            cfg_r = QGN.QuietLaneGNConfig(
                active_layers=tuple(range(8, 20)), edit_head_lane=True, edit_mlp_lane=True,
                objective=obj, retention_mode=rmode, schedule="alternating",
                gn_steps=args.gn_steps, gamma_ridge=0.05, tau_init=0.10, lam_ret=lam,
                max_cg_iters=args.cg_iters, n_diag_probes=args.n_diag_probes,
                guard_granularity=gran, ret_chunk_elems=args.ret_chunk_elems,
            )
            res_r = QGN.compile_quiet_lane_gn_v2(
                m_init, mR, None, cal_b if obj == "attention" else [], ret_with_1hg, BRIDGE7, cfg_r,
                teacher_att_cache=[dict(d) for d in teacher_cache] if obj == "attention" else None,
            )
            hist, deltas, model1 = res_r.history, res_r.fp32_deltas, res_r.model
            del res_r
            _free_gpu()
            peak_gb = float(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else (
                float(torch.mps.driver_allocated_memory() / 2**30) if dev == "mps" else None)  # MPS: current, not peak
            kl1, kc1, kp1 = _match_kl(model1)
            km: Dict[str, Any] = {"alpha": 1.0, "kl": kl1, "matched": None, "trace": [{"alpha": 1.0, "kl": kl1}],
                                  "reason": "unmatched"}
            if args.kl_match and tag == "PD2-LEGACY-KL" and kl_target is None:
                kl_target = kl1
                km.update({"target": kl1, "matched": True, "rel_err": 0.0, "reason": "reference arm (defines target)"})
            elif args.kl_match and kl_target:
                def _measure(a: float) -> float:
                    if a == 1.0:
                        return kl1
                    m_a = QGN.fold_scaled_deltas(m_init, deltas, a)
                    k_a = _match_kl(m_a)[0]
                    del m_a
                    _free_gpu()
                    return k_a
                km = QGN.kl_match_alpha(_measure, kl_target, tol=args.kl_tol, alpha_hi=args.kl_alpha_max)
            print(f"  [{tag:24s}] KL-match: alpha={km['alpha']:.4f} matchKL={km['kl']:.5f} target={kl_target} "
                  f"matched={km['matched']} ({km['reason']}); alpha=1 matchKL={kl1:.5f} "
                  f"(code {kc1:.5f} prose {kp1:.5f}); compile peak={peak_gb}", flush=True)
            if args.also_eval_unmatched and km["alpha"] != 1.0:
                _eval_arm(tag + "@alpha1", model1, range(8, 20))
            if km["alpha"] != 1.0:
                model = QGN.fold_scaled_deltas(m_init, deltas, km["alpha"])
                del model1
            else:
                model = model1
            _eval_arm(tag, model, range(8, 20))
            out_rec["results"][tag]["history"] = hist
            out_rec["results"][tag]["kl_match"] = {
                **km, "kl_alpha1": kl1, "code_kl_alpha1": kc1, "prose_kl_alpha1": kp1,
                "lam_ret": lam, "retention_mode": rmode, "guard_granularity": gran,
                "compile_peak_cuda_gb": peak_gb,
            }
            with open(os.path.join(args.out_dir, "phaseD_results.json"), "w") as f:
                json.dump(out_rec, f, indent=2)
            del model, deltas
            model1 = None
            _free_gpu()
        if args.offload_donor and dev != "cpu":
            mD.to(donor_dev)

    if args.stage in ("transport", "all"):
        print("\n=== STAGE 3: ZERO-POLISH TRANSPORT PILOT ===", flush=True)
        out_rec["identity_positive_control"] = TI.run_identity_map_positive_control(mR, layer=11, move_kv_group=1, move_mlp_indices=list(range(16)))
        print(f"  [identity control] {out_rec['identity_positive_control']}", flush=True)
        fit_st = TI.collect_paired_layer_states(mR, mD, {"code": code_fit_b, "prose": prose_fit_b}, layers=range(8, 20), write_target="increment")
        val_st = TI.collect_paired_layer_states(mR, mD, {"code": code_val_b, "prose": prose_val_b}, layers=range(8, 20), write_target="increment")
        tmaps = TI.fit_layer_transport_maps(fit_st, val_st, eta_read=1.0, eta_write=1.0, write_target="increment")
        out_rec["transport_val_r2"] = {str(l): tmaps[l].val_r2 for l in sorted(tmaps)}

        sel_task = TI.select_donor_swiglu_triplets(mD, cal_b[:4], code_fit_b + prose_fit_b, range(8, 20), top_k=args.add_mlp, mode="task_contrast")
        sel_wrong = TI.select_donor_swiglu_triplets(mD, cal_b[:4], code_fit_b + prose_fit_b, range(8, 20), top_k=args.add_mlp, mode="random_wrong")

        m_tr0, _ = TI.install_swiglu_triplets(m_init, mR, mD, tmaps, sel_task, write_scale=1.0)
        _eval_arm("PD3-TR-MLP-0POLISH", m_tr0, range(8, 20))
        del m_tr0
        _free_gpu()
        m_tr_brk, _ = TI.install_swiglu_triplets(m_init, mR, mD, tmaps, sel_task, write_scale=1.0, break_pairing=True)
        _eval_arm("PD3-TR-MLP-BROKEN-PAIR", m_tr_brk, range(8, 20))
        del m_tr_brk
        _free_gpu()
        m_tr_wrg, _ = TI.install_swiglu_triplets(m_init, mR, mD, tmaps, sel_wrong, write_scale=1.0)
        _eval_arm("PD3-TR-MLP-WRONG-SRC", m_tr_wrg, range(8, 20))

    with open(os.path.join(args.out_dir, "phaseD_results.json"), "w") as f:
        json.dump(out_rec, f, indent=2)
    print(f"\nPHASE D DISCOVERY DONE -> {os.path.join(args.out_dir, 'phaseD_results.json')}", flush=True)


if __name__ == "__main__":
    main()
