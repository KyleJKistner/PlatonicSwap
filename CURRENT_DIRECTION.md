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
   - **Optimizer:** Seed-free, deterministic Levenberg-Marquardt damped Gauss-Newton with Conjugate Gradients (`GGN-CG`), exact softmax Fisher-vector products (verified `max|diff| <= 1.4e-17` against exact HVP under left-padding), per-row `bos_idx = attention_mask.argmax(1)` left-padding-safe sink masking, and Armijo backtracking from exact `ΔW = 0`. Black-box stochastic `AdamW` / LoRA distillation is prohibited in the publishable method.
   - **Supervision vs. Edited Weights (Strict Precision):**
     - *Donor supervision is attention-pattern-only (zero query answer labels):* the objective matches donor softmax attention distributions on the 7 localized `BRIDGE7` KV-head groups (`(11,1), (16,2), (17,4), (17,7), (18,3), (18,7), (19,2)`) plus next-token KL retention against the unedited recipient on strict `Q_T = 0` generic text (and optional 1-hop retention guard prompts).
     - *Edited weights are coupled across upstream & target layers:* row-masked `q_proj` and `k_proj` on `BRIDGE7` **plus** dense `v_proj`, `o_proj`, and `mlp.down_proj` across upstream layers (`L8..L19` or `L10..L19`), all folded directly into standard `Qwen3DecoderLayer` weights.
   - **Explicit Task-Exposure Accounting (`Q_T`):** Every run reports separately:
     1. Localization prompts/seeds used to identify `BRIDGE7` (discovery only),
     2. Fitting prompts (`N_cal`, e.g., `32 / 64 / 96`),
     3. Unique worked demonstrations inside those prompts (`2` for fixed demos vs. `2 * N_cal` for per-item varied demos; note demos contain worked examples even though the objective never supervises the query answer),
     4. Optional 1-hop retention guard prompts (`16`), and
     5. Discovery model-selection grid size.
     *Primary question:* what is the smallest demonstrated task-calibration budget that yields a reproducible, donor-specific, site-specific, persistent improvement on an untouched sealed holdout?
2. **Strict `Q_T = 0` Research Question (Separately Gated):**
   - All tested generic / task-adjacent `Q_T = 0` calibrations on `HOP2` (`B0..B4`) failed under the exact same working GN solver, and implemented strict-`Q_T = 0` late-MLP Caesar gates (`G2`, `G3`) failed (see [`DEAD_ENDS.md`](DEAD_ENDS.md)).
   - The **excitation × alignment hypothesis** explains why generic text fails when target routing roles are unexcited or misaligned; it remains a *hypothesis* (not a law) until validated prospectively on an independent task or model pair meeting three pre-fit gates: dev donor–stock gap `>= 20 pp`, task-informed routing oracle recovering `>= 50%` of that gap within retention budget, and a frozen pre-fit predictor.
3. **Zero Gating Policy:** Sparse gates, trigger switches, squelch circuits, deadzone biases, and runtime hooks are permanently banned.

---

## 3. Predeclared Release Verdict Protocol (Frozen Before Opening `sealed_suite_v1`)

All sealed gates are enforced atomically by `platonicswap.sealed_eval.release_verdict` and [`experiments/run_hop2_gn.py`](experiments/run_hop2_gn.py):

1. **Standalone Offline-Reloaded Checkpoint (12/12 Gates):** Verified by `verify_standalone_checkpoint` *before* sealed scoring (never catching/swallowing failures): stock `Qwen3ForCausalLM`, clean `config.json`, zero custom modules, zero hooks, exact `311` tensors, bit-exact reload, exact `fp32` rotary `inv_freq` buffer parity, `0.0` reload logit diff, sparse `uint16` delta SHA chain, `0` bit / `0.0` logit rollback to stock, and `0` bit reapply. **All sealed metrics are scored strictly on the offline-reloaded checkpoint.**
2. **Immutable Arm Manifest & Atomic Zero-Retry Ledger:** `open_seal` locks the ledger via `fcntl.flock`, requires bare canonical arm names (blocking `run_tag:` bypasses), checks every arm against a pre-seal immutable `arm_manifest.json`, and forbids re-opening any arm with a second checkpoint SHA on the same `suite_sha256`.
3. **Predeclared Endpoint Family (`HOP2_PRIMARY`, 16-Test Holm-Bonferroni, No Family Shrinkage):**
   - **Primary endpoints (4):** `HOP2_10KV_SEALED` (`n=512`), paired `HOP2_EDGE_FLIP_SEALED` (`n=512`), `HOP2_PAIRED_BOTH` (`n=512`), and OOD 5-shot `HOP2_9KV_5s_SEALED` (`n=256`).
   - **Required baselines (4):** `STOCK`, KL-matched `SELF-GRAFT`, KL-matched `SELF-SHARP`, and **conservative overall `RAND`** across **8 seeded disjoint non-Bridge head-sets (`s101..s108`)** (selecting the single strongest real KL-matched `RAND` checkpoint by macro-mean accuracy across all 4 primary endpoints — never `10KV`-only — while also reporting all 8 seeds, 8-seed means, and per-endpoint maxima). Missing any arm or endpoint raises `SealViolation`.
   - **Superiority bar:** Every one of the 16 `(endpoint, baseline)` pairs must pass exact McNemar `p_holm < 0.05` AND 10,000-resample paired bootstrap `diff > 0` with `95% CI lower bound > 0`.
   - **Absolute bars:** `HOP2_10KV_SEALED >= 0.50` and `HOP2_EDGE_FLIP_SEALED >= 0.50`.
   - **Causal specificity controls (reported alongside primary verdict):** KL-matched `SHUF-TEACHER` (donor attention patterns cyclically permuted across prompts), `ABL-QK-ONLY`, and `ABL-VOMLP-ONLY`.
4. **Retention & Out-of-Domain Non-Interference:**
   - **1-Hop retention (`HOP1_RETENTION_SEALED`, `n=256`):** One-sided 95% paired-bootstrap lower bound vs. `STOCK` must exceed `-5.0 pp`.
   - **Generic retention (`CODE_SEALED` `n=64` across 24 stdlib files, `PROSE_SEALED` `n=64`):** `kl_mean <= 0.02`, `ppl_ratio <= 1.05`, `kl_p99 <= 0.15`, with file-clustered 10,000-resample bootstrap 95% CIs (`n_clusters = 24` for code, `64` for prose).
   - **Out-of-domain specificity (`CAESAR_MULTI_SEALED`, `n=432`):** Excluded from HOP2 superiority and reported as OOD non-interference.
5. **Independent Dual Read-Only Sign-Off:** Fresh `PASS / PASS` verification from **Astra 6.2 Ultra** and **Fable 5.2** on the offline-reloaded checkpoint and sealed artifacts.

---

## 4. Archival Provenance Lock (`v1.0`)

The archival verifier [`experiments/verify_audit_fixes.py`](experiments/verify_audit_fixes.py) enforces byte-exact SHA-256 locks on **4 frozen `v1.0` files** (`experiments/platonic_organ_engine.py`, `experiments/bio_ripple_sealed.py`, `results/results_cap1_channel_pushforward.json`, `results/results_bio_ripple_sealed.json`) plus the existence check for [`results/socket_manifest.json`](results/socket_manifest.json) (5 checks total). Never modify or relocate those archival files.
