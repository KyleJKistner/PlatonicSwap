# Qwen3 Dead-Ends & Negative-Proof Register

This file records every ruled-out or retired Qwen3 (`1.7B -> 0.6B`) mechanism and calibration regime so future agents do not repeat failed experiments. Each entry states the exact hypothesis, model pair, measured result, control, disposition, and explicit reopening condition.

---

### 1. Sparse Gates, Trigger Switches, Squelch Circuits & Deadzone Biases
- **Hypothesis:** Gate a donor side-module or activation patch so it fires only on target prompts while remaining silent on generic text.
- **Model Pair:** All pairs (historical `v1.0`–`v5.1` and `Qwen3-1.7B -> 0.6B`).
- **Disposition:** **Banned by design charter** ([`CURRENT_DIRECTION.md`](CURRENT_DIRECTION.md), [`V2_ROADMAP.md`](V2_ROADMAP.md)). Historical `platonicswap/gated_side_module.py` is retained strictly as an archived comparison foil (see [`docs/archive/INDEX.md`](docs/archive/INDEX.md)).
- **Reopening Condition:** None for v1/v2 standalone vanilla organs.

---

### 2. Repeated Rank-1024 Residual Compression & `HEX2DEC` Direct Slot Transplant
- **Hypothesis:** Compress `Qwen3-1.7B` (`d = 2048`) residual streams linearly into `d = 1024` across layers, or directly transplant donor `HEX2DEC` MLP/head slots into `Qwen3-0.6B`.
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result:** Repeated rank-1024 projections inside the donor collapsed all three benchmarks: **`HEX2DEC = 0/64`**, **`Caesar +3 = 0/24`**, **`HOP2 = 0/64`**. For `HEX2DEC`, the measured donor subcircuit budget was ~`1,024` neurons/layer and `64/152` groups against ~`256` releasable neurons and `~1` group/layer in `0.6B` at already material KL cost.
- **Disposition:** **Retired** (hard linear-channel compression wall for arbitrary lossless `2048 -> 1024` transport; capacity-budget mismatch for direct `HEX2DEC` slot transplant).
- **Reopening Condition:** Only if a forward-only oracle first demonstrates a task-sufficient subspace strictly within `0.6B`'s measured releasable budget at acceptable KL. (Does not rule out a different `1024`-wide algorithm.)

---

### 3. Whole-Donor-MLP Replacement (`M_out @ MLP_D`)
- **Hypothesis:** Replace late `0.6B` MLP layers (`L21..L27`) directly with linearly mapped `1.7B` MLP blocks to transfer `Caesar +3`.
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result:** Replacing just the top 2 layers yielded `Caesar +3 = 0.292` at **`CodeKL = 0.332` / `ProseKL = 0.431`** (far above the `<= 0.05` ceiling); replacing additional layers degraded KL past `1.0` without closing the task gap.
- **Disposition:** **Killed at the retention budget.**
- **Reopening Condition:** Only with a provably interference-cancelled, KL-safe differential write operator that passes a pre-fit functional oracle at `CodeKL, ProseKL <= 0.05`.

---

### 4. Generic 14-Layer `AdamW` Harmonization
- **Hypothesis:** Harmonize 14 recipient layers with stochastic `AdamW` on generic text to align `0.6B` to `1.7B` for `HOP2`.
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result:** **`10KV = 0.266`** vs. **`RAND-6` control = `0.250`** (null vs. control). Separately, task-calibrated `AdamW` LoRA was used strictly as an offline expressivity upper-bound diagnostic and is banned from the publishable method by the deterministic-solver charter.
- **Disposition:** **Killed by control** (and `AdamW` excluded from publishable v1/v2 compiler).
- **Reopening Condition:** None for v1/v2 (deterministic solvers only).

---

### 5. Inverse-Gain `1/γ` Pre-QK Normalization Target
- **Hypothesis:** Invert Qwen3's per-head `q_norm` / `k_norm` gain (`W_Q' = diag(1/γ_R) ...`) in closed form to match donor pre-RoPE queries/keys.
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result:** `cos(γ_R, γ_D) = 0.998`, with negative entries (`min(γ_R) = -0.077`). Clamping `γ_R` positive before division flipped signs and collapsed logits. Fixing the bug with a direct pre-QK target without clamping still failed to deliver usable generic-text `HOP2` transfer.
- **Disposition:** **Retired** (implementation bug documented and corrected; corrected generic pre-QK fit still failed).
- **Reopening Condition:** Never clamp signed RMSNorm gains; operate directly on post-norm Q/K or softmax attention scores as in `platonicswap/deterministic_gn.py`.

---

### 6. `HOP2` Strict `Q_T = 0` & Task-Adjacent Calibration Ladder (`B0..B4`)
- **Hypothesis:** Compile `1.7B`'s `Bridge-7` routing circuit into `0.6B` using generic or task-adjacent corpora without `HOP2` prompts, under the exact same working deterministic coupled Gauss-Newton solver (`GN3`) where task-calibrated `ARM-A` succeeded.
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result (`scr_64`, `10KV` accuracy, same `GN3` solver):**
  - `B0` (High-Load 1-Hop Words): `0.203`
  - `B1` (High-Load 2-Hop Words — excited a *larger* L16 attention gap than `HOP2` itself, yet moved `HOP2` `L16` mass only `0.14 -> 0.20` vs. `0.45` for `ARM-A`): `0.297`
  - `B2` (Random-ID Chains): `0.266`
  - `B3` (WikiText + Code): `0.156`
  - Executed `B4` (Multi-delimiter Word Chains, run with `GN4` / 4 steps in `task-8038`): `0.188`
  - *(Note: Council v5 also proposed a distinct single-token, colon-free `B4` arm that was not executed; do not attribute the executed word-arm `0.188` outcome to that unexecuted proposal.)*
  - Earlier linear/Procrustes/Olsson/Python-dict/English-entity `Q_T = 0` fits also stayed at `0.04–0.31`.
- **Disposition:** **Closed for `HOP2` in this cycle.** Supports the *excitation × alignment hypothesis* (generic corpora can fail via both excitation gap and Jacobian/role misalignment).
- **Reopening Condition:** Only on a new task/pair passing all three pre-fit gates in [`CURRENT_DIRECTION.md`](CURRENT_DIRECTION.md) §2 (dev gap `>= 20 pp`, routing oracle recovering `>= 50%` within KL budget, and a frozen pre-fit excitation + alignment predictor).

---

### 7. `Caesar +3` Strict `Q_T = 0` Late-MLP Differential Transfer (`G1` / `G2` / `G3`)
- **Hypothesis:** Align `L21..L27` MLPs on strict `Q_T = 0` generic text using cross-model CCA / context-differential hooks to transfer `Caesar +3` (`Donor` `~0.56` vs. `Stock` `~0.23`).
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result:**
  - `G1` (linear subspace alignment screen) passed (`0.488`), while held-out `R^2_c` at `L22..L26` MLPs was only `0.063–0.219` (`0–1` CCA dims `r >= 0.90`).
  - Implemented `G2` (note: ranked recipient PCs by held-out correlation and took top-`k`, including dims below `0.90`): best KL-safe pooled accuracy was **`0.208`** vs. `Stock = 0.229` (failed `>= 0.40` gate).
  - Implemented `G3` (context-differential hook; omitted a document-paired bound): even the smallest dose *worsened* donor-to-recipient KL by **`+3.9%`** on Code and **`+21.4%`** on Prose (up to `+208%` at larger doses).
- **Disposition:** **Stopped / closed for this implementation.**
- **Reopening Condition:** Only if a true cross-validated CCA oracle or a materially different late-MLP mechanism first passes a task-informed positive control within `CodeKL, ProseKL <= 0.05`.

---

### 8. Zero-Polish SwiGLU-Triplet Transport via Paired-State Ridge Maps (Phase D Stage 3)
- **Hypothesis:** Fit linear read/write maps between donor (`Qwen3-1.7B`, `d=2048`) and recipient (`Qwen3-0.6B`, `d=1024`) residual streams on paired `Q_T = 0` text, then copy the donor's most task-contrastive SwiGLU neurons into the recipient's frozen-base quiet lane with no further optimization.
- **Measured Result (`results/phaseD_stage3_transport.json`):**
  - Held-out `R²` of the maps was negative on nearly every layer `L8..L19` (`E_att −0.33..+0.18`, `E_mlp −0.47..+0.01`, `B_att −4.1..−1.6`, `B_mlp −25..−5`). The maps were fit on only `~2k` tokens (`16` code + `16` prose sequences) for `~2M`-parameter maps.
  - Installing `256` transported triplets per layer collapsed the model: HOP2 `0.000`, `1-Hop 0.023`, `CodePPL 7.5×`, `ProsePPL 5.4×`. Broken-pairing control was worse (`167×`); wrong-source control less bad (`2.9×`).
  - The same-model identity positive control showed max logit diff `0.25`, not exactly `0`.
- **Disposition:** **Closed for this implementation.** The quiet-lane GN solver (Stage 1) remains the working path.
- **Reopening Condition:** Only if (1) the identity control reaches `0.0` (or is proven to be pure bf16 rounding), and (2) maps fit on `≥ 50k` paired tokens (or a low-rank / CCA-restricted map) reach held-out `R² ≥ 0.5` on the selected reads and writes *before* any triplet install is scored.

---

### 9. Native Seam Healing on Caesar & Caesar as a Late-Layer Showcase (Phase F1, `n=520`)
- **Hypothesis:** Allowing a rank-8 native `L26–L27` `o_proj/down_proj` seam (`100×` ridge) to co-adapt with the `L20..L27` quiet lane — and/or training on 6 diverse shifts `{1,2,4,5,6,8}` instead of `{2,4}` — would lift held-out Caesar `+3` accuracy (`>= +8 pp`, `p < 0.01`, `>= 0.60` showcase bar) by overcoming frozen-base override or two-shift under-determination.
- **Measured Result (`results/phaseF1_caesar_2x2.json`, `n=520` per unseen shift `+3/+7/+9`, 3 random demos):**
  - `DONOR (1.7B)` scored `0.969` on `+3` vs `STOCK 0.238` (`+73.1 pp` gap), but only `0.317 / 0.319` on `+7/+9`.
  - Narrow `{2,4}` frozen Cell `A` memorized the seen shifts (`+2: 0.362 -> 0.635`, `+4: 0.196 -> 0.454`) with zero `+3` interpolation (`0.237`), emitting `x+2`/`x+4` on `37.0%` of `+3` errors.
  - Direct logit attribution showed the lane pointed at the right letter on only `4.79%` of failing `+3` items, and scaling lane writes up (`0.5× -> 3×`) degraded `+3` monotonically (`0.262 -> 0.050`).
  - Native seam edits **genuinely survived bf16 folding** (`17,754` entries in Cell `B`, `32,055` in Cell `D`, exact `0`-bit `uint16` rollback, `all_pass=True`), yet gave **`-0.38 pp`** (`B-KLM - A`, McNemar `p = 0.688`) and **`-0.58 pp`** (`D-KLM - C`). Diverse 6-shift Cell `C-KLM` reached only `0.267` (`+3.1 pp`, `p = 0.076`).
- **Disposition:** **Closed.** Keep base weights `100%` frozen in quiet-lane compilation, and retire Caesar `+3` as a late-layer transfer showcase (the prior `n=24` `37.5%` observation did not generalize to `n=520` fresh 3-demo draws).
- **Reopening Condition:** Only on a genuinely new multi-step task with verified donor-stock gap `>= 20 pp` at `n >= 512` (such as Phase F3's `Qwen3-4B -> 0.6B` ladder) where forward-only DLA first demonstrates `>= 20%` lane-correct-but-base-outvoted failures.

---

### 10. Raw Single-Token Extreme-Tail Outcome-Gap Mining (Phase E Path 2 v1)
- **Hypothesis:** Rank real-corpus tokens by raw single-token surprisal gap (`NLL_0.6B(y) - NLL_1.7B(y)` with `p_1.7B(y) >= 0.5`), take the top-`64` windows, and compile a frozen-base quiet-lane organ via donor last-token logit KL (`experiments/phaseE_outcome_gap.py`) to transfer general missing computation.
- **Model Pair:** `Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`.
- **Measured Result (`results/phaseE_outcome_gap.json`):**
  - Raw gap ranking selected the extreme-surprise memorization tail (`mean_gap = 11.65 nats`, `mean_pR = 1.9e-5`; `67.2%` code, `20.3%` trace, `12.5%` prose, `0%` math; `12/64 = 18.8%` license/header tokens).
  - Fitting memorized the 64 windows (`loss 10.5 -> 0.35`) while **breaching the retention budget** by `> 2×` (`PE-GAP-L8-19`: `CodeKL = 0.0472`, `ProseKL = 0.0285`; `PE-GAP-L14-27`: `CodeKL = 0.0439`, `ProseKL = 0.0275` vs. `<= 0.02` cap).
  - Held-out transfer failed: `HARDtop = 0.035` on both bands (trailed KL-matched `PE-RAND-WINDOWS = 0.066`), and held-out NLL worsened vs. stock (`1.055× / 1.045×` on `L8..L19`; `1.035× / 1.028×` on `L14..L27`).
- **Disposition:** **Closed for raw extreme-tail single-token gap ranking.**
- **Reopening Condition:** Only via moderate-band filtering + identifier/literal perturbation survival + multi-position gradient-coherence clustering (`experiments/phaseE2_grokking_cluster_miner.py`), subject to strict `CodeKL, ProseKL <= 0.02` and beating KL-matched `OUTLIER-GAP`, `SHUF-TEACHER`, and `RAND-WINDOWS` controls on held-out perturbed tokens.

---

### 11. Quiet-Lane Folding via Covariance-Weighted Ridge / L2 Projection or Dead-Neuron Eviction (Pre-Run User Exclusion)
- **Hypothesis:** Fold a trained quiet-lane organ (`+256` SwiGLU / `+2` KV) back into stock-shape `Qwen3-0.6B` weights via (a) per-layer covariance-weighted ridge / L2 projection (`ΔD = argmin E_mix||ΔD h - y||^2 + ρ tr(ΔD Σ_gen ΔD^T)` and/or L2-metric GPTQ rounding in `M = A_mix + ρ Σ_gen + ε I`, as originally scripted in `experiments/phaseF4_fold_to_stock.py` Step A), or (b) evicting / overwriting "low-RMS" or "dead" base neurons.
- **Model Pair:** `Qwen/Qwen3-0.6B` (stock-shape folding target, `16Q/8KV, d_ff = 3072`).
- **Why Excluded (Theoretical & Prior-Evidence Rejection):**
  - **Dual-tail failure of L2 / covariance-weighted ridge:** Bulk second-moment shrinkage crushes rare, heavy-tailed outlier directions that carry the exact skill signal (consistent with `README.md` Pillar 1's `84–95%` Causal Fisher Tail), while inverting empirical `Σ_gen` dumps large weights and GPTQ rounding error into low-variance generic columns (unobserved rare-token neurons — a soft form of dead-neuron hijack).
  - **Dead-neuron eviction hazard:** Neurons with low RMS on a small generic corpus still carry rare-token and tail knowledge on the base model; overwriting or pruning them silently degrades tail recall.
- **Disposition:** **Banned / excluded prior to execution.** `experiments/phaseF4_fold_to_stock.py` Step A (`arm_closed_form`) and L2-metric GPTQ rounding are halted and must NOT be run as written.
- **Reopening Condition:** Only with a mathematically vetted, outlier-preserving, non-evicting, bf16-surviving folding mechanism (zero ridge-in-disguise, zero gating/hooks/AdamW, exact `uint16` rollback) that passes falsifiable pre-fit checks and holds `CodeKL, ProseKL <= 0.01`.
