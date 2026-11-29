# PlatonicSwap `v2.1` release audit

## 1. Verdict: **FAIL** (as submitted)

The numbers and the checkpoint are real and reproduce independently. The release fails on provenance and protocol honesty: the seal was opened before this "one-shot" run, and the primary RAND rule was changed after discovery showed the original rule failing. Both are undisclosed. All fixes are documentation edits (no GPU re-run), but the "untouched / one-shot" claim cannot be restored, only disclosed.

## 2. Independent checks performed

No files were modified. I had no numpy or torch locally, so everything below is pure-Python recomputation from raw bytes.

- **Statistics:** I recomputed exact McNemar, Holm (family 16) and a 10k paired bootstrap from `preds_*.json`. All 16 rows match `run_summary.json` exactly on b/c counts, p and p_holm; bootstrap CIs agree to ±0.002 with a different RNG.
- **Retention:** I recomputed token-weighted KL, PPL and the cluster bootstrap. Code uses 24 file clusters, CI [0.0060, 0.0071]; prose uses 64 items; both match.
- **Hash chain:** `arm_manifest` ↔ ledger ↔ `run_summary` ↔ all 16 prediction files agree on suite SHA and checkpoint SHA. Each arm was opened once, and the manifest was written before the first opening.
- **Checkpoint:** I recomputed the GRAFT state-dict SHA from `model.safetensors` bytes and got `41f8b650…`, as claimed. The STOCK and DONOR SHAs match the local HF snapshots (`c1899de2`, `70d244cc`).
- **Rollback:** I applied the inverse `uint16` delta myself. All 46 changed tensors return byte-exactly to stock, and the other 264 are byte-identical.
- **Edit scope:** The 46 tensors are exactly q/k on L11, 16–19 plus v/o/down_proj on L8–19. No q/k row outside BRIDGE7 was touched; nnz is 19,917,709.
- **Suite:** `suite_sha256` recomputed from `sealed_suite.json` is `e02bd379…`.
- **Code provenance:** The tarball shipped to Colab is byte-identical to `HEAD 916bf95`. The four `v1.0` locks match and are unchanged.
- **Not done:** I could not re-run the unit tests or dry-run. I relied on the recorded log (43 tests OK plus dry-run pass at 17:26). I did not read the parallel Astra audit log.

## 3. Strengths and confirmed claims

- **Standalone checkpoint and rollback:** Fully confirmed, including by my own byte-level rollback.
- **Astra's engineering blockers:** Fixed in code — full retention dicts, strict non-shrinking Holm, combined `release_verdict`, file-clustered bootstrap, strict KL matching (max rel. error 4.7% against a 5% limit), and 12/12 verification before scoring the reload.
- **Donor provenance:** Strongly supported. GRAFT beats STOCK, SELF-GRAFT and SELF-SHARP by 28–50 pp on every endpoint (p_holm ≤ 1e-21).
- **Donor-prompt correspondence:** Strongly supported. SHUF-TEACHER falls to 0.174 on 10KV, below STOCK at 0.270.
- **Retention:** All gates hold. 1-hop improves by 5.5 pp; code KL is 0.0065 and prose KL 0.0102.
- **Framing:** `DEAD_ENDS.md` and the `Q_T = 0` hypothesis framing are appropriately bounded.

## 4. Caveats and required edits

### Release blockers

**A. The seal was opened before the "one-shot" run, and that ledger was deleted.**
- `task-8250.log` (15:51) shows `a100_sealed_v1_run.py` scoring STOCK and DONOR on the same suite SHA. The numbers are identical to the v2.1 ones.
- That run was aborted during GRAFT's first GN step. No GRAFT or control arm was scored.
- The next script deleted `/content/work/sealed_v1_out`, including its ledger, and printed "seal stays CLOSED".
- The frozen candidate then changed from `cal_96` to `cal_64`.
- `EXPERIMENTS_LOG.md:3` says discovery kept the suite "strictly closed", and the charter says "untouched". Neither is true.
- Statistical contamination is small, because STOCK and DONOR are fixed models. The problem is the false claim and the missing ledger entry.
- Root cause: the ledger lives in `--out-dir`, so zero-retry cannot be enforced across runs.

**B. The primary RAND rule was changed after discovery showed it failing.**
- The committed rule at 16:02 (`fffcc75`) was per-endpoint max.
- Discovery results landed at 17:22–17:23 and showed RAND-s105 beating GRAFT on 9KV_5s (0.539 vs 0.535).
- At 17:26 (`206ce13`) the rule became "strongest overall by macro-mean". The sealed run launched about three minutes later.
- Under the original rule the sealed verdict is 15/16: on 9KV_5s, GRAFT trails s105 by 3.5 pp (b/c 10/19, p = 0.136).
- The change is pre-seal and defensible on its merits, but it is not disclosed as an amendment.
- Stale "per-endpoint" wording remains in `REPRODUCE.md:19`, `run_hop2_gn.py:14` and `docs/archive/INDEX.md:9`.
- The log says "ALL PRE-SEAL GATES PASS", while the discovery output recorded `all_decisive=False` (Edge-Flip vs RAND, p_holm = 0.060).

**C. Site/head localization is overstated.**
- Seven of eight random head sets beat STOCK by 10–30 pp on 10KV.
- The best one (s106) recovers 84% of GRAFT's 10KV gain; the 8-seed mean recovers 47%.
- s105 beats GRAFT on 9KV_5s in both discovery and sealed.
- What is supported: BRIDGE7 is the best of nine head sets on 10KV, Flip and Both, by 5–7 pp over the best random set. It is not site-specific on 9KV_5s.
- The log reports s105 candidly; the charter's "site-specific" and the README's bare "16/16" do not.

### Required framing edits

- **Mechanism:** ABL-VOMLP-ONLY is statistically indistinguishable from GRAFT on all four endpoints (differences 0.4–1.4 pp, p ≥ 0.28). The BRIDGE7 Q/K edits add nothing detectable, and discovery's small Q/K effect did not replicate. Say the effect is carried by the dense upstream V/O/MLP edits.
- **ABL-QK-ONLY:** It is not KL-matched (0.0022 against about 0.0069), yet the log lists it under "KL-matched controls".
- **Frozen recipe, not frozen checkpoint:** The sealed GRAFT (`41f8b650`) is a fresh recompile, not the discovery-verified checkpoint (`9a645491`). The runner's sealed path first executed on the seal itself, one minute after a bug fix that no test covers.
- **Reproduction:** `REPRODUCE.md` gives `--cal-n 96`; the release used 64 plus an `--extra-qt0-jsonl` corpus that is not in the repo. HF revisions were not pinned, the sealed suite is not tracked, and the sealed artifacts are uncommitted.
- **Wording:**
  - "Disjoint" RAND sets share up to four heads with each other.
  - "Exact Fisher-vector products" omits the finite-difference Jacobian.
  - The 1-hop "95% CI" is a 90% two-sided interval.
  - "Proves demo diversity is causal" rests on one discovery contrast.
  - Control tuples in the log switch column order between rows.
- **Bounds to state:**
  - Caesar "non-interference" has no margin (−1.9 pp, CI lower bound −4.2 pp).
  - GRAFT trails DONOR by 14.8 pp on 9KV_5s.
  - Prose retention comes from a single handwritten source.

### What would move this to PASS WITH MINOR CAVEATS

1. Disclose the 15:51 opening in the log and charter.
2. Record the RAND-rule amendment and report the verdict under both rules.
3. Narrow the site-specificity claim to what C supports.
4. Apply the framing edits above.
