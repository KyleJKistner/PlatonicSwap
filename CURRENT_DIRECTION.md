# PlatonicSwap — Active Research Charter (`v2.1`)

> **Single Source of Truth (Updated 2026-11-28, Charter `v2.1` — Post-Astra Diligence Alignment).**
> Earlier roadmaps and memos ([`V2_ROADMAP.md`](V2_ROADMAP.md), [`docs/archive/INDEX.md`](docs/archive/INDEX.md)) are retained strictly as historical records. Failed Qwen3 paths and explicit reopening conditions are tracked in [`DEAD_ENDS.md`](DEAD_ENDS.md); run-level discovery/sealed records live in [`results/EXPERIMENTS_LOG.md`](results/EXPERIMENTS_LOG.md).

---

## 1. Primary Objective: Big → Small Standalone Routing Organ via Deterministic Coupled Gauss-Newton

Transfer a genuinely missing multi-hop attention-routing capability (`HOP2` key-value chain following) from a **larger donor model** into a **smaller recipient model** in the same lineage, compiling it into a **standalone vanilla HuggingFace checkpoint** (`Qwen3ForCausalLM`) with **zero runtime hooks, zero gating/trigger switches, zero AdamW/SGD, zero random solver seeds, and bit-exact `uint16` rollback**.

- **Primary Model Pair:**
  - **Donor:** `Qwen/Qwen3-1.7B` (`28L`, `d = 2048`, `d_ff = 6144`, `16Q / 8KV`, `head_dim = 128`, QK-norm, RoPE, vocab `151,936`)
  - **Recipient:** `Qwen/Qwen3-0.6B` (`28L`, `d = 1024`, `d_ff = 3072`, `16Q / 8KV`, `head_dim = 128`, QK-norm, RoPE, vocab `151,936`)
- **Compatibility Note on Future Second Pairs:** Scaling to a second pair (e.g., `Qwen3-4B`, which has `36L / 32Q` vs. `28L / 16Q`) requires an explicit layer/head correspondence map and oracle validation before fitting (`platonicswap/deterministic_gn.py` enforces matched head geometry unless a cross-geometry map is defined).

---

## 2. Method Scope & Honest Calibration Accounting (`Q_T` vs. Strict `Q_T = 0`)

1. **Deterministic Coupled Damped Gauss-Newton (`platonicswap/deterministic_gn.py`):**
   - **Optimizer:** Seed-free, deterministic Levenberg-Marquardt damped Gauss-Newton with Conjugate Gradients (`GGN-CG`), finite-difference Jacobian-vector products (`eps = 0.05 / ||v||`) paired with exact softmax Fisher-vector products (verified `max|diff| <= 1.4e-17` against exact logit HVP under left-padding), per-row `bos_idx = attention_mask.argmax(1)` left-padding-safe sink masking, and Armijo backtracking from exact `ΔW = 0`. Black-box stochastic `AdamW` / LoRA distillation is prohibited in the publishable method.
   - **Supervision vs. Edited Weights (Strict Precision):**
     - *Donor supervision is attention-pattern-only (zero query answer labels):* the objective matches donor softmax attention distributions on the 7 localized `BRIDGE7` KV-head groups (`(11,1), (16,2), (17,4), (17,7), (18,3), (18,7), (19,2)`) plus next-token KL retention against the unedited recipient on strict `Q_T = 0` generic text and 1-hop retention guard prompts.
     - *Edited weights are coupled across upstream & target layers:* row-masked `q_proj` and `k_proj` on `BRIDGE7` **plus** dense `v_proj`, `o_proj`, and `mlp.down_proj` across upstream layers (`L8..L19`). Sealed ablations (`ABL-VOMLP-ONLY = 0.611/0.598/0.428/0.594` vs. `GRAFT = 0.625/0.604/0.441/0.598`, all `p >= 0.28`) show that the measured gain is carried primarily by the donor-attention-supervised dense upstream `L8..L19` `V/O/MLP` edits, while the incremental benefit of editing `BRIDGE7` Q/K remains unresolved on `n = 512`.
   - **Explicit Task-Exposure Accounting (`Q_T`):** For the sealed `v2.1` recipe (`G2_64_var_s1`), exposure is reported separately as:
     1. Task-informed localization (discovery-only attribution using gold targets on discovery seed `3002` to identify `BRIDGE7`),
     2. **64 two-hop fitting prompts** containing **128 unique worked demonstrations** (`seed = 70001`; demos contain worked answers even though the GN objective never supervises the query answer),
     3. **16 one-hop retention guard prompts** containing **32 unique worked demonstrations** (`seed = 70002`), and
     4. Discovery model-selection grid (`C1..C6` + Gate 2 `2×2` + Gate 3 specificity). Minimality remains open because `32`-prompt varied arms also cleared `> 0.61` on discovery.
2. **Strict `Q_T = 0` Research Question (Separately Gated):**
   - All tested generic / task-adjacent `Q_T = 0` calibrations on `HOP2` (`B0..B4`) failed under the exact same working GN solver, and implemented strict-`Q_T = 0` late-MLP Caesar gates (`G2`, `G3`) failed (see [`DEAD_ENDS.md`](DEAD_ENDS.md)).
   - The **excitation × alignment hypothesis** explains why generic text fails when target routing roles are unexcited or misaligned; it remains a *hypothesis* (not a law) until validated prospectively on an independent task or model pair meeting three pre-fit gates: dev donor–stock gap `>= 20 pp`, task-informed routing oracle recovering `>= 50%` of that gap within retention budget, and a frozen pre-fit predictor.
3. **Zero Gating Policy:** Sparse gates, trigger switches, squelch circuits, deadzone biases, and runtime hooks are permanently banned.

---

## 3. Release Verdict Protocol & Sealed `v2.1` Provenance Disclosures

All sealed gates are enforced atomically by `platonicswap.sealed_eval.release_verdict` and [`experiments/run_hop2_gn.py`](experiments/run_hop2_gn.py):

> **Transparent Provenance Disclosures for Sealed Run `sealed_v21` (`results/hop2_sealed_v21/`):**
> 1. **Earlier aborted opening (`task-8250`, 15:51 PT):** An earlier run (`a100_sealed_v1_run.py`) scored fixed `STOCK` (`Qwen3-0.6B`) and `DONOR` (`Qwen3-1.7B`) on `sealed_suite_v1` before being aborted during `GRAFT` GN step 1/7 following Astra's pre-seal diligence handoff. Zero candidate or control arms were scored, and that partial output directory/ledger was deleted before discovery Gates 2 & 3 ran. Accordingly, we do **not** claim `sealed_suite_v1` was strictly unopened prior to `sealed_v21` or that a suite-wide zero-retry ledger prevented that abort; `experiments/run_hop2_gn.py` has now been hardened to bind future ledgers to `sealed_dir` and enforce exclusive manifest creation (`"x"`).
> 2. **Pre-seal `RAND` rule amendment (`206ce13`):** Commit `fffcc75` specified per-endpoint max across the 8 non-Bridge `RAND` head sets. After discovery Gate 3 showed `RAND-s105-KLM` edging `GRAFT` on `9KV_5s` (`0.539` vs `0.535`), commit `206ce13` amended the primary rule pre-seal to the single strongest real `RAND` checkpoint by 4-endpoint macro-mean (`RAND-s106-KLM`). Both sealed outcomes are reported side-by-side: **16/16 decisive `YES`** under the final macro-mean rule (`RAND-s106-KLM`, max `p_holm = 0.00904`) vs. **15/16** under the earlier per-endpoint max rule (`RAND-s105-KLM` leads on `9KV_5s`: `162/256` vs `153/256`, `-3.52 pp`, `b/c = 10/19`, `p = 0.136`). Note also that the 8 non-Bridge `RAND` sets exclude `BRIDGE7` but overlap with one another (`33` distinct sites across `56` selections).
> 3. **Frozen recipe vs. frozen checkpoint:** Sealed `GRAFT` (`41f8b650...`, `19,917,709` changed entries) was freshly compiled from the frozen `G2_64_var_s1` recipe via `experiments/run_hop2_gn.py` (whose repo generic corpus loader differs from scratch `qwen3_lab`), and is therefore distinct from the Gate 3 scratch checkpoint (`9a645491...`, `19,724,312` entries). Both checkpoints independently passed all 12 standalone verification gates.
> 4. **Independent Read-Team Audit Status:** Both **Astra 6.2 Ultra** ([`audits/v2_1_astra_redteam.md`](audits/v2_1_astra_redteam.md)) and **Fable 5.2** ([`audits/v2_1_fable_redteam.md`](audits/v2_1_fable_redteam.md)) independently confirmed all 16/16 primary statistics, retention metrics, and byte-exact `0.0`-diff `uint16` rollback from raw safetensors and prediction files, while issuing **`FAIL`** verdicts on the pre-fix submission due to the undisclosed 15:51 opening, undisclosed `RAND`-rule amendment, overbroad site-specificity/mechanism wording, and harness enforcement gaps — all of which are now disclosed and fixed in code/tests/docs here.

1. **Standalone Offline-Reloaded Checkpoint (12/12 Gates):** Verified by `verify_standalone_checkpoint` *before* sealed scoring (never catching/swallowing failures): stock `Qwen3ForCausalLM`, clean `config.json`, zero custom modules, zero hooks, exact `311` tensors, bit-exact reload, exact `fp32` rotary `inv_freq` buffer parity, `0.0` reload logit diff, sparse `uint16` delta SHA chain, `0` bit / `0.0` logit rollback to stock, and `0` bit reapply. **All sealed metrics are scored strictly on the offline-reloaded checkpoint.**
2. **Suite-Bound Ledger & Immutable Arm Manifest:** `open_seal` locks the suite-bound ledger via `fcntl.flock`, requires bare canonical arm names (blocking `run_tag:` bypasses), checks every arm against an exclusively created (`"x"`) `arm_manifest.json`, and `load_predictions` validates every prediction file's `checkpoint_sha256` against the manifest.
3. **Predeclared Endpoint Family (`HOP2_PRIMARY`, 16-Test Holm-Bonferroni, No Family Shrinkage):**
   - **Primary endpoints (4):** `HOP2_10KV_SEALED` (`n=512`), paired `HOP2_EDGE_FLIP_SEALED` (`n=512`), `HOP2_PAIRED_BOTH` (`n=512`), and OOD 5-shot `HOP2_9KV_5s_SEALED` (`n=256`).
   - **Required baselines (4):** `STOCK`, KL-matched `SELF-GRAFT`, KL-matched `SELF-SHARP`, and **conservative overall `RAND`** across **8 seeded non-Bridge head-sets (`s101..s108`)** (selecting the single strongest real KL-matched `RAND` checkpoint by macro-mean accuracy across all 4 primary endpoints, while also reporting all 8 seeds, 8-seed means, and per-endpoint maxima). Missing any arm or endpoint raises `SealViolation`.
   - **Superiority bar:** Every one of the 16 `(endpoint, baseline)` pairs must pass exact McNemar `p_holm < 0.05` AND 10,000-resample paired bootstrap `diff > 0` with `95% CI lower bound > 0`.
   - **Absolute bars:** `HOP2_10KV_SEALED >= 0.50` and `HOP2_EDGE_FLIP_SEALED >= 0.50`.
   - **Causal specificity controls (reported alongside primary verdict):** KL-matched `SHUF-TEACHER` (donor attention patterns cyclically permuted across prompts), un-matched `ABL-QK-ONLY` (`KL = 0.0022`), and KL-matched `ABL-VOMLP-ONLY`.
4. **Retention & Out-of-Domain Reporting:**
   - **1-Hop retention (`HOP1_RETENTION_SEALED`, `n=256`):** One-sided 95% paired-bootstrap lower bound (5th percentile) vs. `STOCK` must exceed `-5.0 pp`; empty/missing 1-hop vectors raise `SealViolation`.
   - **Generic retention (`CODE_SEALED` `n=64` across 24 stdlib files, `PROSE_SEALED` `n=64` from a single handwritten source):** `kl_mean <= 0.02`, `ppl_ratio <= 1.05`, `kl_p99 <= 0.15`, with enforced file-clustered bootstrap (`n_clusters >= 10` on `CODE_SEALED`; stripping `doc_sources` raises `SealViolation`).
   - **Out-of-domain descriptive check (`CAESAR_MULTI_SEALED`, `n=432`):** Excluded from HOP2 superiority and reported descriptively without a predeclared noninferiority margin (`GRAFT 73/432 = 0.169` vs `STOCK 81/432 = 0.188`, `-1.9 pp`, `95% CI lo -4.2 pp`).

---

## 4. Active Next Phase: Phase D (Astra 6.2 Ultra Audited Solver Roadmap)

Following Phase A–C discovery probes (`results/phaseA_donor_mined_qt0.json`, `results/phaseB_quiet_lane_v1.json`, `results/phaseB_quiet_lane_v2.json`, `results/phaseC_datafree_dreaming.json`) and Astra 6.2 Ultra's independent review of the quiet-lane solver ([`audits/phaseD_astra_solver_review.md`](audits/phaseD_astra_solver_review.md)), discovery continues strictly outside `sealed_suite_v1` in three gated stages driven by [`experiments/phaseD_solver_discovery.py`](experiments/phaseD_solver_discovery.py):

1. **Stage 1 — Solver Replay & Numerical Repair ([`platonicswap/quiet_lane_gn.py`](platonicswap/quiet_lane_gn.py)):**
   - Replace BF16 finite-difference JVPs and conflated ridge/damping with compact active-slice parameterization (`ActiveSliceLinear`), FP32 eager forward-AD JVPs paired with exact VJPs (`exact_ggn_vp`), separated fixed ridge $\gamma$ vs. positive LM damping $\tau$, block-Jacobi PCG, trust-region $\rho$-ratio acceptance with folded-BF16 feasibility verification, masked/source-balanced SVD initialization (`collect_masked_layer_inputs`), and alternating `O/down` → `in` → `coupled` scheduling.
   - Replay step 1 → step 2 on the stalled Phase B arms (`PB-HOP2-HEAD-ONLY` and `PB-CAESAR-SIMULTANEOUS`), reporting Caesar letter mass, conditional letter margin, and newline/EOS termination separately.
2. **Stage 2 — One-Sided NLL-Guard Factorial & Format×Computation Ablation ([`platonicswap/retention_objectives.py`](platonicswap/retention_objectives.py)):**
   - Replace symmetric/recipient-anchored KL penalty with a one-sided per-group observed-text NLL regression guard (`nll_guard`, keeping real stdlib source-file clusters separate from prose and `1hop_guard`), plus exact PSD curvatures for `donor_kl_guard`, finite-segment `fisher_segment`, and `generic_kd`.
   - Run the 5-arm factorial (`ARM_A` coherent + NLL guard, `ARM_B` shuffled + NLL guard, `ARM_C` coherent + donor guard/segment, `ARM_D` shuffled + donor signal, `ARM_E` no task supervision + generic donor KD) alongside a **format × computation** write-ablation diagnostic across English and Python 2-hop vs. 1-hop probes.
3. **Stage 3 — Zero-Polish SwiGLU-Triplet & GQA Transport Pilot ([`platonicswap/transport_init.py`](platonicswap/transport_init.py)):**
   - Fit masked, source-balanced paired-state ridge read maps ($E_{\text{att}}, E_{\text{mlp}}$) and independent write maps ($B_{\text{att}}, B_{\text{mlp}}$, never assuming $B = E^T$), validate held-out $R^2$ on selected reads/writes, verify same-model identity-map recovery (uncached and KV-cached), and score literal zero-polish SwiGLU-triplet and intact RoPE GQA-group transplants against triplet-permutation, broken-pairing, wrong-source, and quiet-SVD GN-only controls.

Every promoted Phase D arm must pass stock `Qwen3ForCausalLM` offline reload, zero runtime hooks, 100% bit-identical original base slices/buffers, and bit-exact tensor-slice rollback (`tests/test_phaseD_solver.py`).

### Phase D outcome (2026-11-29, Colab L4, discovery `disc_128`; details in [`results/EXPERIMENTS_LOG.md`](results/EXPERIMENTS_LOG.md))

| Stage | Verdict | Key numbers |
| --- | --- | --- |
| 1. Solver replay | **Pass.** The repaired GN v2 solver converges where Phase B stalled. | Head-only HOP2 lane `0.508/0.523/0.344/0.508` (`10KV/Flip/Both/9KV5s`) at `CodeKL 0.0030`; late-layer Caesar lane `0.167 → 0.375` at `CodeKL 0.0014`, `all_pass=True`. |
| 2. Retention factorial | **Incomplete (2/4 arms, OOM on 24 GB).** NLL guard not shown to help. | Forward KL `0.562` `10KV` at `CodeKL 0.0027`; NLL guard `0.625` but `CodeKL 0.0355` (13×) and its guard never bound. Fisher-segment and generic-KD arms still need a ≥40 GB GPU. |
| 3. Zero-polish transport | **Fail** (see [`DEAD_ENDS.md`](DEAD_ENDS.md) §8). | Held-out map `R² < 0` on nearly all layers; installed triplets push `CodePPL` to `7.5×`. |

**Next:** (a) rerun Stage 2 on an A100/H100 with all 4 arms KL-matched to forward KL; (b) combine the GN v2 solver with the Phase B v2 `+MLP` lane (the strongest HOP2 arm so far, `Both 68/128`); (c) revisit attention-gap dreaming v2 (code/structure-seeded) only after (a)–(b).

## 4b. Live Roadmap: Phase E Outcomes & Phase F Discovery Suite (Updated 2026-11-29)

All Phase E and Phase F work is strictly discovery-only; `sealed_suite_v1` stays closed.

### Phase E Outcomes (`3a3122a`, `1ba90ec`; details in [`results/EXPERIMENTS_LOG.md`](results/EXPERIMENTS_LOG.md))
1. **Path 3 — Multi-organ composability ([`experiments/phaseE_stacking.py`](experiments/phaseE_stacking.py), `results/phaseE_stacking.json`):** **Pass.** One stock `Qwen3ForCausalLM` carrying a `L8..L19` HOP2 lane and a `L20..L27` Caesar lane (`100%` frozen base) preserved both single-organ scores (`PE-STACK-MERGED`: `10KV 0.633 / Flip 0.688 / Both 0.508 / 9KV5s 0.594` at `CodeKL 0.0023 / ProseKL 0.0022`; `PE-STACK-SEQ` `all_pass = True`). Also confirmed GN v2 `+MLP` matches Phase B v2 (`Both 0.531` on Phase B seeds at `CodeKL 0.0020`).
2. **Path 2 v1 — Raw single-token outcome-gap mining ([`experiments/phaseE_outcome_gap.py`](experiments/phaseE_outcome_gap.py), `results/phaseE_outcome_gap.json`):** **Fail / Closed ([`DEAD_ENDS.md`](DEAD_ENDS.md) §10).** Ranking by raw `NLL_0.6B - NLL_1.7B` mined the `11.65`-nat extreme-surprise memorization tail (`p_R = 1.9e-5`, `0%` math), breaching retention (`CodeKL 0.0472`, `ProseKL 0.0285`) and worsening held-out NLL. Replaced by Path 2 v2 ([`experiments/phaseE2_grokking_cluster_miner.py`](experiments/phaseE2_grokking_cluster_miner.py): moderate confusion band `[1, 5]`, alpha-renaming / literal-perturbation survival, and exact multi-position gradient-coherence clustering).
3. **Phase D Stage 2 completion & dreaming v2:** Streaming `fisher_segment` / KL-matched retention factorial and code/structure-seeded attention-gap dreaming v2 remain deferred behind higher-priority Phase F gates.

### Phase F Discovery Suite (Council specs in [`audits/phaseF_council_astra_ultra.md`](audits/phaseF_council_astra_ultra.md), [`audits/phaseF_council_fable_max.md`](audits/phaseF_council_fable_max.md))
1. **Exp F1 — Caesar Seam Healing × Shift Diversity (`2×2`, [`experiments/phaseF1_caesar_2x2.py`](experiments/phaseF1_caesar_2x2.py), `results/phaseF1_caesar_2x2.json`):** **Decisive NO-GO / Closed ([`DEAD_ENDS.md`](DEAD_ENDS.md) §9).** On `n = 520` fresh 3-demo items, native rank-8 `L26–L27` seams survived bf16 folding (`17,754` / `32,055` changed entries, exact `0`-bit `uint16` rollback) yet gave `-0.38 pp` (`p = 0.688`) and `-0.58 pp`; best diverse-shift frozen cell reached only `0.267` (`+3.1 pp`, `p = 0.076`). Keep base weights `100%` frozen in quiet-lane compilation and retire Caesar as a showcase.
2. **Exp F2 — Fair 3-Way Optimizer Comparator ([`experiments/phaseF2_optimizer_comparator.py`](experiments/phaseF2_optimizer_comparator.py)):** Active (`--task hop2` only; do not use the retired `caesar_f1` hook). Compares deterministic GN v2 quiet lane vs. external full-batch AdamW on the identical lane vs. stock-shape rank-64 LoRA (`experiments/baselines/`, never imported by `platonicswap/`) at matched parameter budget (`9,437,184` scalars), objective, ridge, GPU-seconds, and per-domain KL (`n = 1024`).
3. **Exp F3 — Non-Twin `Qwen3-4B -> Qwen3-0.6B` Supervision Ladder ([`experiments/phaseF3_nontwin_4b.py`](experiments/phaseF3_nontwin_4b.py)):** Active. Output-distribution answer-span KL only (zero donor layer/head correspondence; strict tokenizer/vocab parity check) across `F3a` HOP2, `F3b` RULER-style variable tracking (`1k/2k/4k`), and `F3c` GSM8K + SVAMP, gated by `>= 20 pp` pre-fit donor–stock gap and `1.7B-SOFT / SHUF-4B / LABEL-ONLY` controls.
4. **Exp F4 — Fold Quiet Lane Back Into Stock Shape ([`experiments/phaseF4_fold_to_stock.py`](experiments/phaseF4_fold_to_stock.py)):** **HALTED FOR REDESIGN ([`DEAD_ENDS.md`](DEAD_ENDS.md) §11).** The initial Step A closed-form covariance-weighted ridge projection (`B_mix (A_mix + ρ S + ε I)^{-1}`) and L2-metric GPTQ rounding are rejected because they suppress heavy-tailed task outliers and hijack unobserved generic columns; dead-neuron eviction is likewise banned. F4 execution waits for an outlier-preserving, non-evicting, bf16-surviving folding design.

### Working Principle: Grokking Capacity vs. Expression Capacity (Quiet Lanes as Scaffolding)

Large models often need their extra width primarily to **discover (grok)** clean, generalizable circuits during SGD pretraining — not because the resulting algorithm itself requires that many neurons to **express** once discovered. Our `HOP2` results already illustrate this: `Qwen3-0.6B` fails out of the box (`~22%`), yet `sealed_v21` fits `1.7B`'s `HOP2` capability inside stock `0.6B` width (`62.5%`).

This frames quiet-lane expansion as **temporary acquisition scaffolding** rather than permanent per-skill bloat:
1. Acquire a donor's already-grokked circuit cleanly inside an isolated quiet lane (`100%` frozen base, avoiding optimization damage).
2. Fold/compress the acquired lane back into stock base weights via an **outlier-preserving, non-evicting, bf16-surviving** mechanism (redesigned `Phase F4`, strictly excluding L2/covariance-weighted ridge projection and dead-neuron eviction per [`DEAD_ENDS.md`](DEAD_ENDS.md) §11), retaining width expansion only where the smaller model's superposition budget is genuinely saturated.

---

## 5. Archival Provenance Lock (`v1.0`)

The archival verifier [`experiments/verify_audit_fixes.py`](experiments/verify_audit_fixes.py) enforces byte-exact SHA-256 locks on **4 frozen `v1.0` files** (`experiments/platonic_organ_engine.py`, `experiments/bio_ripple_sealed.py`, `results/results_cap1_channel_pushforward.json`, `results/results_bio_ripple_sealed.json`) plus the existence check for [`results/socket_manifest.json`](results/socket_manifest.json) (5 checks total). Never modify or relocate those archival files.
