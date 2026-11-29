**I would fund the matched LoRA comparison first and the Caesar seam experiment second. Keep literal transport closed unless it passes a forward-only screen.**

Freezing the base served a specific purpose. It made the lane’s contribution identifiable and let tensor slicing recover the original recipient exactly. GN can optimize any permitted weights. In Phase D it optimized only the appended slices, so it learned how the lane should read and write around a fixed recipient. Sealed v2.1 already demonstrated that GN can edit native weights. The missing experiment is whether a **small native edit improves an already trained lane at the same retention cost**. [Active-slice implementation](/tmp/PlatonicSwap/platonicswap/quiet_lane_gn.py:394) · [Sealed edit scope](/tmp/PlatonicSwap/CURRENT_DIRECTION.md:21)

Two findings from the read-only inspection change the plan. **Stacking already ran.** On the A100, MLP-only GN v2 scored `Both=0.500` on the D seeds and `0.531` on the B seeds at Code/Prose KL `0.0020/0.0021`. The merged stack preserved both single-organ scores closely. Its JSON was reconstructed from console output after the checkpoints were lost. **Caesar’s 37.5% is a discovery observation, not an established ceiling.** The L4 scored 9/24 against stock’s 4/24. The A100 scored 6/24 against 2/24, despite reaching an even lower training KL, `0.0286`. The existing fit uses one template, fixed A/B demonstrations, and only the next-token donor distribution. [Stacking results and provenance](/tmp/PlatonicSwap/results/EXPERIMENTS_LOG.md:27) · [A100 training trace](/tmp/PlatonicSwap/results/phaseE_stacking_log.txt:25) · [Caesar generator](/tmp/PlatonicSwap/platonicswap/sealed_eval.py:183)

### Decision rules for all five

These are proposed preregistration thresholds. Use fresh discovery data, separate fit, selection, KL-match, and final evaluation sets, and save item-level predictions. For **matched KL**, require each domain separately within 10% of the reference arm on the match set. Report both values again on held-out sources. If the methods have no overlapping operating point, report the accuracy–KL curves and leave the matched comparison unresolved. Phase E outcome-gap currently matches the *mean* of the domains. [Phase E matching rule](/tmp/PlatonicSwap/experiments/phaseE_outcome_gap.py:39)

For promotion, retain the project’s outer limits in **each** domain: mean KL ≤0.02, p99 token KL ≤0.15, PPL ratio ≤1.05, and a one-sided 95% lower bound on 1-hop change above −5 percentage points (pp). Pair task comparisons by underlying problem and cluster generic metrics by actual file or article. Score offline-reloaded vanilla `Qwen3ForCausalLM` checkpoints. A healed model needs an allowlist of edited native slices, exact parity everywhere else, and a verified `uint16` rollback of those edits **plus** slicing of the lane. The existing lane verifier assumes every native weight is unchanged. All proposed work uses new discovery assets and leaves the seal and archival locks closed. [Retention criteria](/tmp/PlatonicSwap/CURRENT_DIRECTION.md:55) · [Current verifier](/tmp/PlatonicSwap/experiments/phaseD_solver_discovery.py:260)

### 1. Put GN v2 against a fair optimizer baseline

Run three HOP2 arms on `L8..L19`. The third arm makes the result interpretable.

| Arm | Trainable weights | Scalars |
|---|---|---:|
| GN v2, MLP-only quiet lane | 256 appended units in `gate/up/down` | \(12\times3\times256\times1024=9{,}437{,}184\) |
| External AdamW, identical lane | Same slices, same masked-SVD initialization | 9,437,184 |
| External AdamW, stock-shape LoRA | Rank 64 on the same three projections in all 12 layers | \(12\times3\times64\times(1024+3072)=9{,}437{,}184\) |

Use the **same 64 prompts** from seed `74001`, 16 one-hop guards from `74002`, cached BRIDGE7 donor attention targets, generic batches, masks, batch weights, and \(\lambda_{\rm ret}=2\). Give every arm the same effective-weight ridge, \(0.025\|\Delta W\|_F^2\). For LoRA, apply it to \(BA\), initialize \(B=0\), use scale 1, and disable additional AdamW weight decay. Merge LoRA before scoring. AdamW stays external to the compiler. [Training inputs and objective](/tmp/PlatonicSwap/experiments/phaseE_stacking.py:121) · [Ridge implementation](/tmp/PlatonicSwap/platonicswap/quiet_lane_gn.py:540)

**Budget and verdict.** Measure one GN8 run on the same GPU and give each optimizer that many GPU-seconds per candidate, with equal total tuning allowance. Allow AdamW a preregistered learning-rate grid, e.g. \(10^{-4},10^{-3},10^{-2}\). Report performance at equal data passes as a second view. Eight GN iterations consumed 11–24 CG iterations *each*. Use 1,024 fresh original/edge-flip pairs, with `Both` primary. Call GN superior if it gains ≥3 pp over LoRA with paired 95% lower bound above zero at matched KL and compute. Call it noninferior if the lower bound exceeds −3 pp. If LoRA leads by ≥3 pp with its lower bound above zero, retire the GN-superiority claim. The identical-lane AdamW comparison tells you how much of the difference belongs to the solver. [Measured CG counts](/tmp/PlatonicSwap/results/phaseE_stacking_log.txt:5)

### 2. Diagnose Caesar with a crossed seam × shift experiment

Use the same `L20..L27` lane throughout. Train **two six-step prefixes**, one per data condition. Clone each prefix and spend exactly two more joint GN steps on each branch.

| Calibration, 48 prompts per row | Lane only, steps 7–8 | Lane + native seam, steps 7–8 |
|---|---|---|
| Narrow: shifts `{2,4}`, 24 per shift | A | B |
| Diverse: shifts `{1,2,4,5,6,8}`, 8 per shift | C | D |

Pair the 48 underlying query letters, demonstration-letter draws, and wordings across rows. Balance wraparound and token counts. Only the assigned shift and its consequent demonstration answers should change. Keep `+3`, `+7`, and `+9` out of all fitting and selection. Replay the historical 24 examples as a descriptive check.

**Define the seam before fitting.** For example, allow rank-8 native updates to the original `o_proj` and `down_proj` in layers 26–27. Write \(\Delta W_b=UV^\top\), with \(V\) a fixed orthonormal input basis estimated on fit data and only \(U\) learned. This adds **32,768** seam coefficients. Keep the existing lane ridge and set the native ridge 100× higher:

\[
L=L_{\rm donor}+2L_{\rm retention}
+\tfrac{0.05}{2}\|\Delta W_{\rm lane}\|_F^2
+\tfrac{5}{2}\|\Delta W_b\|_F^2 .
\]

Keep lane displacements anchored to their original initialization across the fork. Apply both ridges in the gradient, GGN operator, and folded-BF16 acceptance loss. Keep LM damping separate. Verify that native edits survive BF16 folding before interpreting a null. [GN objective and folded loss](/tmp/PlatonicSwap/platonicswap/quiet_lane_gn.py:500)

**Read the four cells directly.** Use ≥512 fresh `+3` prompts across independent demo/wording blocks, plus fresh seen-shift prompts and the other unseen shifts. Score greedy exact first line **with newline/EOS**. Also record teacher agreement, correct-letter versus strongest-rival log-odds, and termination separately. The Stage D scorer counted a matching line without requiring termination. [Stage D diagnostic](/tmp/PlatonicSwap/experiments/phaseD_solver_discovery.py:139) · [Exact-match rule](/tmp/PlatonicSwap/platonicswap/sealed_eval.py:1016)

- **Coverage:** \(C-A\) measures the benefit of broader shift exposure with the base frozen.
- **Healing:** \(B-A\) and \(D-C\) measure the benefit of permitting the seam under identical calibration. \((D-C)-(B-A)\) measures whether the seam’s usefulness depends on diversity.
- **Mechanism:** From the same healed checkpoint, evaluate stock, lane alone, seam alone, and both by restoring saved tensors. Require the joint model to beat both components before crediting cooperation. For the stronger claim that the frozen base *overrides* the lane, show on corrected items that downstream native writes erased positive lane evidence against a stock-fixed rival and that healing reduced that cancellation. A seam accuracy gain alone establishes that native adaptation helped.

**GO** on a factor for ≥8 pp improvement on `+3`, a positive multiplicity-adjusted paired lower bound, and a positive gain pooled over the other unseen shifts. Both factors can pass. If neither passes and fitted/held-out seen-shift fidelity is good, allow **one** capacity test: double the frozen late lane to `+4KV/+512MLP` under diverse calibration, at matched KL and comparable solve convergence. Apply the same bar. If intervals remain wide, report an unresolved mechanism. The historical A100 Caesar solve hit its CG cap every step. [Solver trace](/tmp/PlatonicSwap/results/phaseE_stacking_log.txt:26)

### 3. Test 4B → 0.6B on programs that must execute

Start with **Qwen3-4B**. It already changes depth, width, and query-head count (`36L`, width `2560`, `32Q/8KV`). Run stock and donor first on the MBPP validation split with identical prompts, decoding, and generation limits. **Kill before fitting** if the donor’s greedy execution pass@1 advantage is below 20 pp. [Official 4B config](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) · [Official MBPP splits](https://github.com/google-research/google-research/tree/master/mbpp)

Use 64 deduplicated **training** programs and eight fixed teacher-forced prefix positions per reference solution, spread through the body and ending. Cache donor distributions at those 512 positions. The existing last-position `donor_logit_kl` can consume each prefix as a window. Verify tokenizer ID semantics and special tokens, fix one recipient band, and pass no head targets. This is task-supervised output distillation across geometries. A claim about mapped donor heads would require the charter’s separate correspondence and oracle checks. [Logit-target code path](/tmp/PlatonicSwap/platonicswap/quiet_lane_gn.py:441) · [Geometry requirement](/tmp/PlatonicSwap/CURRENT_DIRECTION.md:12)

Compare **4B soft targets**, **1.7B soft targets**, **shuffled 4B targets**, and **one-hot reference tokens**, using identical prefixes, recipient capacity, and budgets. The one-hot arm tests whether ordinary supervision explains the gain. Evaluate complete greedy generations against hidden execution tests on deduplicated MBPP test IDs, using MBPP+ tests where available. Use untouched HumanEval+ as a cross-benchmark check. Count timeouts, syntax errors, and partial solutions as failures. [EvalPlus execution benchmarks](https://github.com/evalplus/evalplus)

**GO** if the 4B arm gains ≥5 pp over stock, closes ≥25% of the donor–stock execution gap, and has positive paired lower bounds over shuffled and one-hot controls. Require a positive paired lower bound on HumanEval+ before claiming cross-benchmark transfer. A tie with 1.7B still demonstrates that non-twin supervision works. Paying for the larger donor requires an incremental benefit. Even two positive code benchmarks support a **programming-skill** claim; broader generality needs another domain.

### 4. Distill one successful lane back into stock shape

Reuse the HOP2 checkpoint produced in experiment 1. The current builder expands the vanilla config **globally**. `+2KV/+256MLP` allocates **66,060,288 additional weights across 28 layers**, even when only 9,437,184 MLP weights participate in the fit. Measure serialized bytes and inference latency alongside active parameter count. [Expansion code](/tmp/PlatonicSwap/platonicswap/quiet_lane_gn.py:213)

Use the expanded checkpoint as teacher. Start a fresh stock-shape recipient and fit native MLP writes with deterministic GN on the same 64 prompts and guards. Run a direct `1.7B → stock-shape` control with the same output objective, native parameterization, and GN8 budget. Fold the edits and verify exact `uint16` rollback.

**GO** if the stock-shape model retains ≥90% of the expanded organ’s `Both` gain over stock, its paired lower bound versus the organ exceeds −5 pp, and retention stays within budget. If direct fitting matches it, use the cheaper direct route. If neither passes, report the measured storage–accuracy tradeoff and defer multi-skill compression.

### 5. Give transport one gated falsifier

**Keep the full-dose linear transplant retired.** Every tested MLP write map had negative held-out \(R^2\), approximately −5 to −25. Intact triplets drove code PPL to `7.52×`; broken pairing to `167×`; random donor units to `2.9×`. Those unequal disruption levels cannot establish a beneficial donor initialization. The cached and uncached identity controls both missed by `0.25` logits. The result rules out this implementation and leaves a low-rank, task-local initialization testable. [Stage 3 results](/tmp/PlatonicSwap/results/phaseD_stage3_transport.json:59) · [Recorded reopening criteria](/tmp/PlatonicSwap/DEAD_ENDS.md:79)

1. **Before any install**, resolve the identity discrepancy to zero or demonstrate pure BF16 rounding against an FP32 reference and a matched reordering control. Choose one upstream MLP block and at most 32 triplets on fit data. Fit independent low-rank read and write maps on ≥50k paired tokens. Require source-held-out \(R^2\ge0.5\) on **both selected reads and writes**, measured against observed held-out activations/increments. The existing code reports whole-layer metrics. **Stop at either failed gate.** [Current map validation](/tmp/PlatonicSwap/platonicswap/transport_init.py:175)
2. Compare **intact transport, deranged down columns, norm-matched random features, and quiet-SVD**. Match the initial generic disruption of the nonzero installs and retain the genuine zero-write quiet-SVD baseline. Freeze input directions. Give *every* arm the same trainable down-write correction and the same small native seam, so quiet-SVD can learn from zero. Score after **0, 1, and 2** joint GN steps with identical prompts, matvec caps, and final Code/Prose KL.
3. **GO** only if intact transport beats the strongest control by ≥5 pp on fresh HOP2 `Both` after step 2, with a positive adjusted paired lower bound. A step-0 advantage is evidence for the copied weights themselves. An advantage emerging after polishing supports a useful initialization. If quiet-SVD catches up within two steps, close the transport branch and spend the next GPU-hour on execution-level transfer.