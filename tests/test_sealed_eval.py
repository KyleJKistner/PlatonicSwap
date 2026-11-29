"""CPU-only unit tests for platonicswap/sealed_eval.py (NO MPS: every tensor/model is created on CPU).

Run from the repo root:  python -m unittest tests.test_sealed_eval -v
"""
import json
import os
import random
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # repo root
from platonicswap import sealed_eval as H  # noqa: E402


# ---- Verbatim reference copies of qwen3_lab.make_hop2 / make_caesar (L249-289, L355-358) -----------------
def REF_make_hop2(n_items, n_pairs=10, n_shot=2, seed=3002, one_hop=False):
    rng = random.Random(seed)
    LETS_K = list("ABCDEFGHJKLM")
    LETS_V = list("NPQRSTWXYZUV")
    MIDS = list("1234567890")
    demos_2 = [
        "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow two steps from B: Y",
        "Map: D->5, E->1, F->9; 5->P, 1->Q, 9->R. Follow two steps from E: Q",
        "Map: G->4, H->8, J->6; 4->W, 8->T, 6->S. Follow two steps from J: S",
        "Map: K->2, L->9, M->3; 2->N, 9->V, 3->U. Follow two steps from K: N",
        "Map: A->6, C->1, E->8; 6->R, 1->Z, 8->P. Follow two steps from C: Z",
    ]
    demos_1 = [
        "Map: A->3, B->7, C->2; 3->X, 7->Y, 2->Z. Follow one step from B: 7",
        "Map: D->5, E->1, F->9; 5->P, 1->Q, 9->R. Follow one step from E: 1",
    ]
    pref = "\n".join((demos_1 if one_hop else demos_2)[:n_shot]) + "\n"
    prs, tgts, vsets, fprs, ftgts = [], [], [], [], []
    for _ in range(n_items):
        ks = rng.sample(LETS_K, n_pairs)
        ms = rng.sample(MIDS, n_pairs)
        vs = rng.sample(LETS_V, n_pairs)
        d1 = dict(zip(ks, ms))
        d2 = dict(zip(ms, vs))
        mo = ms[:]
        rng.shuffle(mo)
        q = rng.choice(ks)
        if one_hop:
            prs.append(pref + f"Map: {', '.join(f'{k}->{d1[k]}' for k in ks)}; {', '.join(f'{m}->{d2[m]}' for m in mo)}. Follow one step from {q}:")
            tgts.append(d1[q])
            vsets.append(ms)
        else:
            prs.append(pref + f"Map: {', '.join(f'{k}->{d1[k]}' for k in ks)}; {', '.join(f'{m}->{d2[m]}' for m in mo)}. Follow two steps from {q}:")
            tgts.append(d2[d1[q]])
            vsets.append(vs)
            q2 = next(k for k in ks if k != q)
            d1f = dict(d1)
            d1f[q], d1f[q2] = d1f[q2], d1f[q]
            fprs.append(pref + f"Map: {', '.join(f'{k}->{d1f[k]}' for k in ks)}; {', '.join(f'{m}->{d2[m]}' for m in mo)}. Follow two steps from {q}:")
            ftgts.append(d2[d1f[q]])
    return prs, tgts, vsets, fprs, ftgts


def REF_make_caesar(shift=3):
    prs = [f"Shift letter forward by {shift} in the alphabet.\nA -> {chr(ord('A')+shift)}\nB -> {chr(ord('A')+1+shift)}\n{chr(ord('A')+i)} ->" for i in range(2, 26)]
    tgts = [chr(ord("A") + (i + shift) % 26) for i in range(2, 26)]
    return prs, tgts


REF_SOURCE = "repo self-contained reference copy"


# =====================================================================================================
class TestGenerators(unittest.TestCase):
    def test_hop2_compat_byte_identical(self):
        for seed, (n_pairs, n_shot, one_hop) in [(3001, (10, 2, False)), (3002, (10, 2, False)), (3003, (9, 5, False)),
                                                 (3004, (10, 2, True)), (90001, (10, 2, False)), (90002, (9, 5, False))]:
            self.assertEqual(H.make_hop2_compat(64, n_pairs, n_shot, seed, one_hop), REF_make_hop2(64, n_pairs, n_shot, seed, one_hop))
        for s in (2, 3, 4):
            self.assertEqual(H.make_caesar_discovery(s), REF_make_caesar(s))

    def test_suite_sizes_and_determinism(self):
        s1, s2 = H.build_sealed_suite(), H.build_sealed_suite()
        self.assertEqual(H.suite_sha256(s1), H.suite_sha256(s2))
        for k, n in H.SEALED_SIZES.items():
            self.assertEqual(len(s1[k]), n)
        self.assertGreaterEqual(len(s1["CAESAR_MULTI_SEALED"]), 240)
        self.assertGreaterEqual(len(s1["HOP2_10KV_SEALED"]), 500)

    def test_edge_flip_pairing(self):
        s = H.build_hop_splits()
        for a, b in zip(s["HOP2_10KV_SEALED"], s["HOP2_EDGE_FLIP_SEALED"]):
            self.assertEqual(b["pair_id"], a["id"])
            self.assertNotEqual(a["target"], b["target"])       # a swapped first edge must change the answer
            self.assertEqual(a["prompt"].rsplit("from", 1)[1], b["prompt"].rsplit("from", 1)[1])
            self.assertEqual(a["prompt"].split("\n")[:-1], b["prompt"].split("\n")[:-1])   # same fresh demos
            self.assertEqual(a["candidates"], b["candidates"])

    def test_fresh_demos_no_leak(self):
        s = H.build_hop_splits()
        lines = H.sealed_hop_demo_lines(s)
        disc = set(H._HOP2_DEMOS_1 + H._HOP2_DEMOS_2)
        self.assertEqual(lines & disc, set())
        self.assertGreater(len(lines), 2000)                    # per-item demos, not a fixed prefix
        for k, n_shot, hop in (("HOP2_10KV_SEALED", 2, 2), ("HOP2_9KV_5s_SEALED", 5, 2), ("HOP1_RETENTION_SEALED", 2, 1)):
            for it in s[k][:64]:
                demos = it["prompt"].split("\n")[:-1]
                self.assertEqual(len(demos), n_shot)
                for d in demos:                                  # each demo answer is correct
                    body, ans = d.rsplit(": ", 1)
                    m1, m2 = body[len("Map: "):].split(". Follow")[0].split("; ")
                    d1 = dict(x.split("->") for x in m1.split(", ")); d2 = dict(x.split("->") for x in m2.split(", "))
                    st = body.rsplit("from ", 1)[1]
                    self.assertEqual(ans, d1[st] if hop == 1 else d2[d1[st]])
        # query lines are exactly the compat items for the sealed seed (only the demo prefix changed)
        p, _, _, _, _ = H.make_hop2_compat(512, 10, 2, 90001)
        self.assertEqual([x.rsplit("\n", 1)[1] for x in p], [it["prompt"].rsplit("\n", 1)[1] for it in s["HOP2_10KV_SEALED"]])

    def test_hop_targets_recomputed_from_prompt(self):
        s = H.build_hop_splits()
        for k, hops in (("HOP2_10KV_SEALED", 2), ("HOP2_9KV_5s_SEALED", 2), ("HOP1_RETENTION_SEALED", 1), ("HOP2_EDGE_FLIP_SEALED", 2)):
            for it in s[k][:64]:
                q = it["prompt"].rsplit("\n", 1)[1]
                m1, m2 = q[len("Map: "):].split(". Follow")[0].split("; ")
                d1 = dict(x.split("->") for x in m1.split(", "))
                d2 = dict(x.split("->") for x in m2.split(", "))
                start = q.rsplit("from ", 1)[1].rstrip(":")
                ans = d1[start] if hops == 1 else d2[d1[start]]
                self.assertEqual(ans, it["target"], k)

    def test_caesar_targets_and_balance(self):
        items = H.build_caesar_split()
        self.assertEqual(len(items), 432)
        for s in H.CAESAR_SHIFTS:
            sub = [it for it in items if it["shift"] == s]
            self.assertEqual(len(sub), 144)
            self.assertEqual({it["case"] for it in sub}, {"upper", "lower"})
            self.assertEqual({it["template"] for it in sub}, {"L_SHIFT", "L_CIPHER", "L_MOVE", "W_SHIFT", "W_CIPHER"})
        for it in items:
            q = it["prompt"].rsplit("\n", 1)[1]
            q = q.replace(" ->", "").replace(" =>", "").rstrip(":")
            exp = "".join(chr((ord(c.lower()) - 97 + it["shift"]) % 26 + 97) for c in q)
            self.assertEqual(it["target"], exp.upper() if it["case"] == "upper" else exp)
            # demos must be correct encodings too
            for line in it["prompt"].split("\n")[1:-1]:
                for sep in (" -> ", " => ", ": "):
                    if sep in line:
                        a, b = line.split(sep)
                        self.assertEqual(H.caesar_shift_text(a, it["shift"]), b)
                        break
        self.assertEqual(H.caesar_shift_text("xyz", 3), "abc")
        self.assertEqual(H.caesar_shift_text("XYZ", 4), "BCD")


# =====================================================================================================
class TestStatistics(unittest.TestCase):
    def test_mcnemar_exact_known_values(self):
        a = np.array([1] * 10 + [0] * 2 + [1] * 30 + [0] * 58, bool)
        b = np.array([0] * 10 + [1] * 2 + [1] * 30 + [0] * 58, bool)
        r = H.mcnemar_exact(a, b)
        self.assertEqual((r["n10"], r["n01"]), (10, 2))
        self.assertAlmostEqual(r["p_two_sided"], 2 * (1 + 12 + 66) / 4096, places=12)     # 0.038574...
        self.assertAlmostEqual(r["p_two_sided"], sps.binomtest(2, 12, 0.5).pvalue, places=12)
        self.assertAlmostEqual(r["p_one_sided_a_better"], sps.binomtest(10, 12, 0.5, alternative="greater").pvalue, places=12)
        self.assertEqual(H.mcnemar_exact(a, a)["p_two_sided"], 1.0)
        self.assertAlmostEqual(H.mcnemar_exact(b, a)["p_two_sided"], r["p_two_sided"], places=15)
        rng = np.random.default_rng(1)
        for _ in range(50):
            x, y = rng.random(200) < 0.4, rng.random(200) < 0.5
            r2 = H.mcnemar_exact(x, y)
            if r2["discordant"]:
                self.assertAlmostEqual(r2["p_two_sided"], sps.binomtest(r2["n10"], r2["discordant"], 0.5).pvalue, places=10)

    def test_mcnemar_type1_error_under_null(self):
        rng = np.random.default_rng(7)
        rej = 0
        for _ in range(2000):
            base = rng.random(512) < 0.35
            flip = rng.random(512) < 0.15                  # symmetric discordance
            a, b = base ^ (flip & (rng.random(512) < 0.5)), base ^ (flip & (rng.random(512) < 0.5))
            rej += H.mcnemar_exact(a, b)["p_two_sided"] <= 0.05
        self.assertLessEqual(rej / 2000, 0.06)

    def test_mcnemar_power_at_n512(self):
        # GN3 ARM-A-like vs RAND-7-like discordance (0.578 vs 0.391 at n=64): power at n=512 must be ~1
        rng = np.random.default_rng(11)
        hits = 0
        for _ in range(300):
            u = rng.random(512)
            g, r = u < 0.578, (u < 0.30) | ((u > 0.578) & (u < 0.669))   # P(g)=.578, P(r)=.391
            hits += H.mcnemar_exact(g, r)["p_two_sided"] <= 0.05 / 16
        self.assertGreater(hits / 300, 0.95)

    def test_bootstrap_identical_and_reproducible(self):
        rng = np.random.default_rng(0)
        a = rng.random(512) < 0.5
        r = H.paired_bootstrap_diff(a, a, n_boot=10000)
        self.assertEqual((r["diff"], r["ci_lo"], r["ci_hi"]), (0.0, 0.0, 0.0))
        b = rng.random(512) < 0.3
        self.assertEqual(H.paired_bootstrap_diff(a, b, seed=5), H.paired_bootstrap_diff(a, b, seed=5))
        self.assertEqual(H.paired_bootstrap_diff(a, b)["n_boot"], 10000)

    def test_bootstrap_se_matches_analytic(self):
        rng = np.random.default_rng(3)
        u = rng.random(512)
        a, b = u < 0.55, (u < 0.35) | (u > 0.9)
        r = H.paired_bootstrap_diff(a, b, n_boot=10000)
        d = a.astype(float) - b.astype(float)
        se = d.std(ddof=0) / np.sqrt(len(d))
        self.assertAlmostEqual(r["se"], se, delta=0.07 * se)
        self.assertTrue(r["ci_lo"] < r["diff"] < r["ci_hi"])
        self.assertAlmostEqual(r["ci_hi"] - r["ci_lo"], 2 * 1.96 * se, delta=0.1 * 2 * 1.96 * se)

    def test_bootstrap_coverage(self):
        rng = np.random.default_rng(4)
        cover, R = 0, 200
        for i in range(R):
            u = rng.random(512)
            a, b = u < 0.45, (u < 0.25) | (u > 0.95)            # true diff = 0.45 - 0.30 = 0.15
            r = H.paired_bootstrap_diff(a, b, n_boot=2000, seed=i)
            cover += r["ci_lo"] <= 0.15 <= r["ci_hi"]
        self.assertGreaterEqual(cover / R, 0.90)
        self.assertLessEqual(cover / R, 0.99)

    def test_wilson(self):
        for k, n in ((37, 64), (0, 64), (64, 64), (290, 512), (5, 256)):
            ref = sps.binomtest(k, n).proportion_ci(method="wilson")
            lo, hi = H.wilson_ci(k, n)
            self.assertAlmostEqual(lo, ref.low, places=10)
            self.assertAlmostEqual(hi, ref.high, places=10)
        self.assertEqual(H.wilson_ci(0, 0), (0.0, 1.0))

    def test_holm_bonferroni(self):
        res = H.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
        self.assertAlmostEqual(res["d"]["p_holm"], 0.02)
        self.assertAlmostEqual(res["a"]["p_holm"], 0.03)
        self.assertAlmostEqual(res["c"]["p_holm"], 0.06)
        self.assertAlmostEqual(res["b"]["p_holm"], 0.06)       # monotone step-down (max with previous)
        self.assertEqual([res[k]["reject"] for k in "abcd"], [True, False, False, True])
        rng = np.random.default_rng(9)
        for _ in range(100):
            p = dict(enumerate(rng.random(16) ** 3))
            r = H.holm_bonferroni(p)
            for k in p:
                self.assertGreaterEqual(r[k]["p_holm"], p[k] - 1e-15)
                self.assertLessEqual(r[k]["p_holm"], min(1.0, 16 * p[k]) + 1e-15)
            srt = sorted(p, key=p.get)
            self.assertTrue(all(r[srt[i]]["p_holm"] <= r[srt[i + 1]]["p_holm"] + 1e-15 for i in range(15)))
        self.assertTrue(H.holm_bonferroni({"x": 1.0})["x"]["p_holm"] == 1.0)

    def test_noninferiority(self):
        rng = np.random.default_rng(2)
        u = rng.random(256)
        self.assertTrue(H.noninferiority(u < 0.80, u < 0.81, margin=0.05)["noninferior"])
        self.assertFalse(H.noninferiority(u < 0.60, u < 0.81, margin=0.05)["noninferior"])

    def test_compare_arms_mock(self):
        rng = np.random.default_rng(20261128)
        sizes = {t: H.SEALED_SIZES[t] for t in H.DEFAULT_PRIMARY}
        sizes["HOP1_RETENTION_SEALED"] = 256
        rates = {"GRAFT": 0.58, "STOCK": 0.23, "SELF-SHARP": 0.34, "RAND": 0.39}
        preds = {a: {} for a in list(rates) + ["SELF-GRAFT"]}
        for t, n in sizes.items():
            u = rng.random(n)
            for a, p in rates.items():
                preds[a][t] = u < (p if t != "HOP1_RETENTION_SEALED" else 0.85)
            preds["SELF-GRAFT"][t] = u < (0.57 if t != "HOP1_RETENTION_SEALED" else 0.85)   # a null control
        res = H.compare_arms(preds, n_boot=10000)
        self.assertEqual(res["family_size"], 16)
        self.assertTrue(res["decisive_by_baseline"]["STOCK"])
        self.assertTrue(res["decisive_by_baseline"]["SELF-SHARP"])
        self.assertTrue(res["decisive_by_baseline"]["RAND"])
        self.assertFalse(res["decisive_by_baseline"]["SELF-GRAFT"])
        self.assertFalse(res["all_decisive"])
        self.assertTrue(res["noninferiority_vs_STOCK"]["HOP1_RETENTION_SEALED"]["noninferior"])
        txt = H.format_comparison_table(res)
        self.assertIn("SELF-GRAFT", txt)
        # prediction file round trip
        d = tempfile.mkdtemp()
        try:
            for a in preds:
                H.save_predictions(os.path.join(d, f"{a}.json"), a, {t: {"correct": v} for t, v in preds[a].items()}, "abc")
            back = H.load_predictions([os.path.join(d, f"{a}.json") for a in preds], expected_suite_sha="abc")
            np.testing.assert_array_equal(back["GRAFT"]["HOP2_10KV_SEALED"]["correct"], preds["GRAFT"]["HOP2_10KV_SEALED"])
            with self.assertRaises(H.SealViolation):
                H.load_predictions([os.path.join(d, "GRAFT.json")], expected_suite_sha="zzz")
        finally:
            shutil.rmtree(d)

    def test_required_n(self):
        n = H.required_n_mcnemar(0.25, 0.06)      # Connor 1987 closed form -> 65
        self.assertEqual(n, 65)
        self.assertGreater(H.required_n_mcnemar(0.20, 0.13), 500)   # stock-vs-SELF-SHARP-sized gaps need n>=500


# =====================================================================================================
class TestFirewall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = H.build_sealed_suite()

    def test_firewall_passes(self):
        fw = H.firewall_report(self.suite)
        self.assertTrue(fw["all_pass"], fw)
        self.assertGreaterEqual(fw["code_n_distinct_files"], 10)

    def test_firewall_detects_leaks(self):
        bad = json.loads(json.dumps(self.suite))
        p, t, v, _, _ = H.make_hop2_compat(64, 10, 2, 3002)
        bad["HOP2_10KV_SEALED"][7]["prompt"] = p[5]
        self.assertFalse(H.firewall_report(bad, check_fit_substring=False)["all_pass"])
        bad = json.loads(json.dumps(self.suite))
        bad["PROSE_SEALED"][0]["text"] = H.ORDINARY_PROSE_VAL[3]
        fw = H.firewall_report(bad, check_fit_substring=False)
        self.assertFalse(fw["all_pass"]); self.assertEqual(fw["prose_exact_overlap"], 1)
        bad = json.loads(json.dumps(self.suite))
        bad["CAESAR_MULTI_SEALED"][0]["prompt"] = H.make_caesar_discovery(3)[0][4]
        self.assertFalse(H.firewall_report(bad, check_fit_substring=False)["all_pass"])
        bad = json.loads(json.dumps(self.suite))
        bad["CODE_SEALED"][0]["source"] = "random.py"
        self.assertFalse(H.firewall_report(bad, check_fit_substring=False)["all_pass"])
        bad = json.loads(json.dumps(self.suite))
        bad["PROSE_SEALED"][1]["text"] = "Follow two steps from B to reach the answer."
        self.assertFalse(H.firewall_report(bad, check_fit_substring=False)["all_pass"])

    def test_freeze_load_and_tamper(self):
        d = tempfile.mkdtemp()
        try:
            man = H.write_sealed_suite(d, self.suite)
            self.assertEqual(man["suite_sha256"], H.suite_sha256(self.suite))
            self.assertEqual(man["generator_sha256"], H.sha256_file(H.__file__))
            s = H.load_sealed_suite(d, expected_suite_sha256=man["suite_sha256"])
            self.assertEqual(H.suite_sha256(s), man["suite_sha256"])
            with self.assertRaises(H.SealViolation):
                H.load_sealed_suite(d, expected_suite_sha256="0" * 64)
            sp = os.path.join(d, "sealed_suite.json")
            raw = open(sp, "rb").read().replace(b'"target":"N"', b'"target":"P"', 1)
            open(sp, "wb").write(raw)
            with self.assertRaises(H.SealViolation):
                H.load_sealed_suite(d)
        finally:
            shutil.rmtree(d)

    def test_seal_ledger_zero_retry(self):
        d = tempfile.mkdtemp()
        try:
            lp = os.path.join(d, "ledger.jsonl")
            manifest = {"GRAFT": "ckptA", "STOCK": "ckptS"}
            H.open_seal(lp, "suiteX", "GRAFT", "ckptA", manifest=manifest)
            H.open_seal(lp, "suiteX", "GRAFT", "ckptA", manifest=manifest)  # idempotent re-open with same checkpoint
            H.open_seal(lp, "suiteX", "STOCK", "ckptS", manifest=manifest)
            with self.assertRaises(H.SealViolation):
                H.open_seal(lp, "suiteX", "GRAFT", "ckptB")                 # retry-until-win blocked
            with self.assertRaises(H.SealViolation):
                H.open_seal(lp, "suiteX", "run2:GRAFT", "ckptB")            # run_tag bypass blocked
            with self.assertRaises(H.SealViolation):
                H.open_seal(lp, "suiteX", "UNDECLARED", "ckptU", manifest=manifest)
            with open(lp) as f:
                self.assertEqual(len(f.read().strip().splitlines()), 2)
        finally:
            shutil.rmtree(d)

    def test_compare_arms_full_retention_dicts_and_strict_family(self):
        rng = np.random.default_rng(123)
        u_map = {ep: rng.random(256) for ep in H.HOP2_PRIMARY + ("HOP1_RETENTION_SEALED",)}
        preds = {}
        for arm, acc in (("GRAFT", 0.65), ("STOCK", 0.25), ("SELF-GRAFT", 0.20), ("SELF-SHARP", 0.30), ("RAND", 0.38)):
            preds[arm] = {
                "HOP2_10KV_SEALED": {"correct": u_map["HOP2_10KV_SEALED"] < acc},
                "HOP2_EDGE_FLIP_SEALED": {"correct": u_map["HOP2_EDGE_FLIP_SEALED"] < acc},
                "HOP2_PAIRED_BOTH": {"correct": u_map["HOP2_PAIRED_BOTH"] < acc * 0.8},
                "HOP2_9KV_5s_SEALED": {"correct": u_map["HOP2_9KV_5s_SEALED"] < acc},
                "HOP1_RETENTION_SEALED": {"correct": u_map["HOP1_RETENTION_SEALED"] < 0.90},
                # Real full retention dicts WITHOUT 'correct' key must NOT crash compare_arms!
                "CODE_SEALED": {
                    "kl_mean": 0.007, "kl_p95": 0.03, "kl_p99": 0.05, "ppl_ratio": 1.008,
                    "doc_kl": np.full(64, 0.007), "doc_nll_mod": np.full(64, 100.8),
                    "doc_nll_ref": np.full(64, 100.0), "doc_ntok": np.full(64, 100.0),
                    "doc_sources": [f"file_{i % 24}.py" for i in range(64)], "n_tokens": 6400,
                },
                "PROSE_SEALED": {
                    "kl_mean": 0.008, "kl_p95": 0.03, "kl_p99": 0.06, "ppl_ratio": 1.009,
                    "doc_kl": np.full(64, 0.008), "doc_nll_mod": np.full(64, 100.9),
                    "doc_nll_ref": np.full(64, 100.0), "doc_ntok": np.full(64, 100.0),
                    "doc_sources": ["handwritten-v1"] * 64, "n_tokens": 6400,
                },
            }
        res = H.compare_arms(preds, primary=H.HOP2_PRIMARY, n_boot=2000, strict=True)
        self.assertEqual(res["family_size"], 16)
        self.assertTrue(res["all_decisive"])
        # Missing baseline must fail loudly under strict=True (no silent family shrinkage)
        bad_missing = {k: v for k, v in preds.items() if k != "SELF-GRAFT"}
        with self.assertRaises(H.SealViolation):
            H.compare_arms(bad_missing, primary=H.HOP2_PRIMARY, n_boot=500, strict=True)
        # Duplicate arm across prediction files must raise SealViolation
        d = tempfile.mkdtemp()
        try:
            p1 = os.path.join(d, "a.json"); p2 = os.path.join(d, "b.json")
            H.save_predictions(p1, "GRAFT", preds["GRAFT"], "s1")
            H.save_predictions(p2, "GRAFT", preds["GRAFT"], "s1")
            with self.assertRaises(H.SealViolation):
                H.load_predictions([p1, p2], expected_suite_sha="s1")
        finally:
            shutil.rmtree(d)

    def test_release_verdict_combined_and_file_clustered_code_bootstrap(self):
        rng = np.random.default_rng(77)
        u_map = {ep: rng.random(256) for ep in H.HOP2_PRIMARY + ("HOP1_RETENTION_SEALED",)}
        preds = {}
        for arm, acc in (("GRAFT", 0.66), ("STOCK", 0.25), ("SELF-GRAFT", 0.18), ("SELF-SHARP", 0.30)):
            preds[arm] = {
                "HOP2_10KV_SEALED": {"correct": u_map["HOP2_10KV_SEALED"] < acc},
                "HOP2_EDGE_FLIP_SEALED": {"correct": u_map["HOP2_EDGE_FLIP_SEALED"] < acc},
                "HOP2_PAIRED_BOTH": {"correct": u_map["HOP2_PAIRED_BOTH"] < acc * 0.8},
                "HOP2_9KV_5s_SEALED": {"correct": u_map["HOP2_9KV_5s_SEALED"] < acc},
                "HOP1_RETENTION_SEALED": {"correct": u_map["HOP1_RETENTION_SEALED"] < 0.92},
                "CODE_SEALED": {
                    "kl_mean": 0.007, "kl_p95": 0.03, "kl_p99": 0.05, "ppl_ratio": 1.008,
                    "doc_kl": np.full(64, 0.007), "doc_nll_mod": np.full(64, 100.8),
                    "doc_nll_ref": np.full(64, 100.0), "doc_ntok": np.full(64, 100.0),
                    "doc_sources": [f"file_{i % 24}.py" for i in range(64)], "n_tokens": 6400,
                },
                "PROSE_SEALED": {
                    "kl_mean": 0.008, "kl_p95": 0.03, "kl_p99": 0.06, "ppl_ratio": 1.009,
                    "doc_kl": np.full(64, 0.008), "doc_nll_mod": np.full(64, 100.9),
                    "doc_nll_ref": np.full(64, 100.0), "doc_ntok": np.full(64, 100.0),
                    "doc_sources": ["handwritten-v1"] * 64, "n_tokens": 6400,
                },
            }
        # Conservative RAND across 2 seeds where s101 wins 10KV and s102 wins Flip (never 10KV-only!)
        preds["RAND-s101"] = {
            "HOP2_10KV_SEALED": {"correct": u_map["HOP2_10KV_SEALED"] < 0.40},
            "HOP2_EDGE_FLIP_SEALED": {"correct": u_map["HOP2_EDGE_FLIP_SEALED"] < 0.25},
            "HOP2_PAIRED_BOTH": {"correct": u_map["HOP2_PAIRED_BOTH"] < 0.20},
            "HOP2_9KV_5s_SEALED": {"correct": u_map["HOP2_9KV_5s_SEALED"] < 0.30},
        }
        preds["RAND-s102"] = {
            "HOP2_10KV_SEALED": {"correct": u_map["HOP2_10KV_SEALED"] < 0.25},
            "HOP2_EDGE_FLIP_SEALED": {"correct": u_map["HOP2_EDGE_FLIP_SEALED"] < 0.42},
            "HOP2_PAIRED_BOTH": {"correct": u_map["HOP2_PAIRED_BOTH"] < 0.20},
            "HOP2_9KV_5s_SEALED": {"correct": u_map["HOP2_9KV_5s_SEALED"] < 0.30},
        }
        preds["RAND"], rmeta = H.conservative_rand_baseline(preds, ["RAND-s101", "RAND-s102"], H.HOP2_PRIMARY, mode="per_endpoint_max")
        self.assertEqual(rmeta["selected_by_endpoint"]["HOP2_10KV_SEALED"]["arm"], "RAND-s101")
        self.assertEqual(rmeta["selected_by_endpoint"]["HOP2_EDGE_FLIP_SEALED"]["arm"], "RAND-s102")
        r_ov, rmeta_ov = H.conservative_rand_baseline(preds, ["RAND-s101", "RAND-s102"], H.HOP2_PRIMARY, mode="strongest_overall")
        self.assertEqual(rmeta_ov["strongest_overall_arm"], "RAND-s102")
        self.assertIn("HOP2_10KV_SEALED", r_ov)

        ok_rep = {"all_pass": True, "edited_state_dict_sha256": "deadbeef"}
        v_ok = H.release_verdict(preds, ok_rep, graft_checkpoint_sha="deadbeef", n_boot=1000)
        self.assertTrue(v_ok["release_pass"], v_ok["gates"])
        self.assertEqual(v_ok["generic_retention"]["CODE_SEALED"]["n_clusters"], 24)
        self.assertEqual(v_ok["generic_retention"]["CODE_SEALED"]["cluster_mode"], "by_source_file")
        self.assertEqual(v_ok["generic_retention"]["PROSE_SEALED"]["n_clusters"], 64)
        self.assertEqual(v_ok["generic_retention"]["PROSE_SEALED"]["cluster_mode"], "per_item")

        # Flipping generic retention KL above 0.02 MUST fail release_pass
        bad_kl = json.loads(json.dumps(H._jsonable(preds)))
        bad_kl["GRAFT"]["CODE_SEALED"]["kl_mean"] = 0.05
        v_bad_kl = H.release_verdict(bad_kl, ok_rep, graft_checkpoint_sha="deadbeef", n_boot=1000)
        self.assertFalse(v_bad_kl["release_pass"])
        self.assertFalse(v_bad_kl["gates"]["generic_retention"])

        # Mismatched evaluated checkpoint SHA MUST fail release_pass
        v_bad_sha = H.release_verdict(preds, ok_rep, graft_checkpoint_sha="wrongsha", n_boot=1000)
        self.assertFalse(v_bad_sha["release_pass"])
        self.assertFalse(v_bad_sha["gates"]["checkpoint_sha_matches_evaluated"])

        # Empty one-hop dict MUST raise SealViolation (never silently return empty NI pass)
        bad_1h = json.loads(json.dumps(H._jsonable(preds)))
        bad_1h["GRAFT"]["HOP1_RETENTION_SEALED"] = {}
        with self.assertRaises(H.SealViolation):
            H.release_verdict(bad_1h, ok_rep, graft_checkpoint_sha="deadbeef", n_boot=500)

        # Stripped CODE_SEALED doc_sources MUST raise SealViolation (never silently fall back to 64 chunks)
        bad_src = json.loads(json.dumps(H._jsonable(preds)))
        bad_src["GRAFT"]["CODE_SEALED"].pop("doc_sources", None)
        with self.assertRaises(H.SealViolation):
            H.release_verdict(bad_src, ok_rep, graft_checkpoint_sha="deadbeef", n_boot=500)

        # load_predictions with expected_manifest MUST reject mismatched checkpoint SHA
        d = tempfile.mkdtemp()
        try:
            p1 = os.path.join(d, "g.json")
            H.save_predictions(p1, "GRAFT", preds["GRAFT"], "s1", checkpoint_sha="sha_real")
            H.load_predictions([p1], expected_suite_sha="s1", expected_manifest={"GRAFT": "sha_real"})
            with self.assertRaises(H.SealViolation):
                H.load_predictions([p1], expected_suite_sha="s1", expected_manifest={"GRAFT": "sha_other"})
        finally:
            shutil.rmtree(d)


# =====================================================================================================
def _toy_qwen3(seed=0, layers=28, vocab=151936, tie=True, raw=False):
    """Tiny 28-layer Qwen3 (311 state_dict tensors like Qwen3-0.6B). Unless raw=True it is round-tripped through
    save_pretrained/from_pretrained(dtype=bf16) so its fp32 rotary buffers match the real lab loader."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=tie, rms_norm_eps=1e-6)
    m = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    if not raw:
        d = tempfile.mkdtemp()
        m.save_pretrained(d)
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, local_files_only=True).eval()
        shutil.rmtree(d)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _edit(model, seed=1):
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        L = model.model.layers
        w = L[11].self_attn.q_proj.weight                       # sparse rows
        w[:16] += (0.01 * torch.randn(w[:16].shape, generator=g)).to(w.dtype)
        w = L[15].mlp.down_proj.weight                          # dense full-matrix GN-style update
        w += (0.002 * torch.randn(w.shape, generator=g)).to(w.dtype)
        L[19].self_attn.k_norm.weight.mul_(1.03)               # dense small vector
        e = model.model.embed_tokens.weight                     # tied with lm_head
        e[1000:1010] += (0.05 * torch.randn(e[1000:1010].shape, generator=g)).to(e.dtype)
        model.model.norm.weight.mul_(0.99)


class TestCheckpointRollback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import copy
        import torch
        from transformers import AutoTokenizer
        torch.set_num_threads(4)
        cls.stock = _toy_qwen3()
        cls.edited = copy.deepcopy(cls.stock)
        _edit(cls.edited)
        try:
            cls.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        except Exception:
            cls.tok = None
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_device_is_cpu(self):
        self.assertEqual(str(next(self.stock.parameters()).device), "cpu")
        self.assertEqual(len(self.stock.state_dict()), 311)     # 28*11 + embed + norm + lm_head == Qwen3-0.6B

    def test_full_verifier_pass(self):
        out = os.path.join(self.tmp, "ckpt_ok")
        t0 = time.time()
        rep = H.verify_standalone_checkpoint(self.edited, self.stock, self.tok, out, expected_n_tensors=311)
        self.assertTrue(rep["all_pass"], json.dumps(H._jsonable(rep["gates"]), indent=1))
        C = rep["checks"]
        self.assertEqual(C["reload_class"], "Qwen3ForCausalLM")
        self.assertEqual(C["rollback_vs_stock_bits"]["n_tensors"], 311)
        self.assertEqual(C["rollback_vs_stock_bits"]["max_bit_diff"], 0)
        self.assertEqual(C["rollback_vs_stock_max_abs_logit_diff"], 0.0)
        self.assertEqual(C["reload_vs_inmemory_max_abs_logit_diff"], 0.0)
        self.assertEqual(rep["delta"]["n_changed"], 5)            # q_proj, down_proj, k_norm, embed(=lm_head), norm
        man = json.load(open(os.path.join(out, "rollback", "delta_manifest.json")))
        self.assertIn("lm_head.weight", man["aliases"])
        self.assertEqual(man["tensors"]["model.layers.11.self_attn.q_proj.weight"]["mode"], "sparse")
        self.assertEqual(man["tensors"]["model.layers.15.mlp.down_proj.weight"]["mode"], "dense")
        self.assertTrue(os.path.isfile(os.path.join(out, "rollback", "verify_report.json")))
        self.assertFalse(any(f.endswith(".py") for f in os.listdir(out)))
        print(f"\n  [verifier] all_pass={rep['all_pass']} delta={rep['delta']} ({time.time()-t0:.1f}s)")

    def test_bf16_cast_rotary_buffer_detected(self):
        # Regression for a real failure mode: model.to(bfloat16) casts the non-persistent fp32 rotary inv_freq,
        # so in-memory logits != shipped checkpoint even though all 311 weight tensors are bit-identical.
        import copy
        import torch
        bad = copy.deepcopy(self.edited)
        bad.model.rotary_emb.inv_freq = bad.model.rotary_emb.inv_freq.to(torch.bfloat16)
        rep = H.verify_standalone_checkpoint(bad, self.stock, self.tok, os.path.join(self.tmp, "ckpt_bufcast"))
        self.assertTrue(rep["gates"]["reload_bit_exact"])
        self.assertFalse(rep["gates"]["buffers_match"])
        self.assertFalse(rep["gates"]["reload_logits_exact"])
        self.assertFalse(rep["all_pass"])

    def test_hook_detected(self):
        h = self.edited.model.layers[3].mlp.register_forward_hook(lambda m, i, o: None)
        try:
            rep = H.verify_standalone_checkpoint(self.edited, self.stock, self.tok, os.path.join(self.tmp, "ckpt_hook"))
        finally:
            h.remove()
        self.assertFalse(rep["gates"]["zero_hooks"])
        self.assertFalse(rep["all_pass"])

    def test_hook_that_changes_logits_detected(self):
        import torch
        h = self.edited.model.layers[5].register_forward_hook(lambda m, i, o: (o[0] * 1.5,) + tuple(o[1:]) if isinstance(o, tuple) else o * 1.5)
        try:
            rep = H.verify_standalone_checkpoint(self.edited, self.stock, self.tok, os.path.join(self.tmp, "ckpt_hook2"))
        finally:
            h.remove()
        self.assertFalse(rep["gates"]["reload_logits_exact"])     # saved weights cannot reproduce a runtime hook
        self.assertFalse(rep["all_pass"])

    def test_delta_tamper_and_wrong_base(self):
        import copy
        import torch
        out = os.path.join(self.tmp, "ckpt_tamper")
        rep = H.verify_standalone_checkpoint(self.edited, self.stock, self.tok, out)
        self.assertTrue(rep["all_pass"])
        rb = os.path.join(out, "rollback")
        dt, man = H.load_delta(rb)
        # (a) in-memory corruption of one delta value -> SHA chain + bit diff must fail
        k = "model.layers.11.self_attn.q_proj.weight::val"
        dt2 = dict(dt); v = dt2[k].view(torch.int16).clone(); v[0] += 1; dt2[k] = v.view(torch.uint16)
        m = copy.deepcopy(self.edited)
        r = H.apply_delta_(m, dt2, man, sign=-1)
        self.assertFalse(r["ok"])
        self.assertGreater(H.max_bit_diff(m, self.stock)["max_bit_diff"], 0)
        # (b) rollback applied to the wrong base (stock instead of edited) -> pre-SHA mismatch
        m2 = copy.deepcopy(self.stock)
        self.assertFalse(H.apply_delta_(m2, dt, man, sign=-1)["ok"])
        # (c) on-disk corruption of the safetensors file -> load_delta refuses
        fp = os.path.join(rb, "delta_u16.safetensors")
        raw = bytearray(open(fp, "rb").read()); raw[-1] ^= 0xFF; open(fp, "wb").write(bytes(raw))
        with self.assertRaises(H.SealViolation):
            H.load_delta(rb)

    def test_refuses_overwrite(self):
        out = os.path.join(self.tmp, "ckpt_once")
        H.verify_standalone_checkpoint(self.edited, self.stock, self.tok, out)
        with self.assertRaises(FileExistsError):
            H.verify_standalone_checkpoint(self.edited, self.stock, self.tok, out)

    def test_u16_mod_wraparound(self):
        import torch
        a = torch.tensor([65535, 0, 32768, 1], dtype=torch.int64)
        t = H._from_bits(a, 16, torch.zeros(4, dtype=torch.bfloat16))
        u, w = H._bits(t)
        self.assertEqual(u.tolist(), [65535, 0, 32768, 1])
        d = (torch.tensor([0, 65535, 1, 32767]) - u) & 0xFFFF
        self.assertEqual(((u + d) & 0xFFFF).tolist(), [0, 65535, 1, 32767])

    @unittest.skipIf(os.environ.get("SKIP_EVAL_SMOKE") == "1", "eval smoke skipped")
    def test_eval_smoke_cpu(self):
        if self.tok is None:
            self.skipTest("Qwen3 tokenizer not cached")
        suite = H.build_sealed_suite()
        sub = {k: v[:8] for k, v in suite.items()}
        out = H.evaluate_arm(self.edited, self.tok, sub, ref_mod=self.stock, bs=4)
        for k in H.TASK_SPLITS:
            self.assertEqual(out[k]["correct"].shape, (8,))
        self.assertEqual(out["HOP2_10KV_SEALED"]["margin"].shape, (8,))
        self.assertIn("HOP2_PAIRED_BOTH", out)
        self.assertIn("CAESAR_P3_SEALED", out)
        r = out["CODE_SEALED"]
        self.assertGreater(r["kl_mean"], 0.0)
        self.assertGreaterEqual(r["kl_p99"], r["kl_p95"])
        ci = H.retention_bootstrap(r, n_boot=2000)
        self.assertLessEqual(ci["kl_mean_ci"][0], r["kl_mean"] + 1e-9)
        same = H.eval_retention_pair(self.stock, self.stock, self.tok, sub["PROSE_SEALED"], bs=4)
        self.assertLess(abs(same["kl_mean"]), 1e-6)
        self.assertAlmostEqual(same["ppl_ratio"], 1.0, places=6)


if __name__ == "__main__":
    print(f"[reference generators: {REF_SOURCE}]")
    unittest.main(verbosity=2)
