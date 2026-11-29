# Next-wave plan: seam healing, transport, LoRA comparator, non-twin transfer

## Short answers to the two questions

**Why is the base frozen?** It wasn't always: sealed v2.1 edited base weights densely (V/O/MLP, L8–19). Quiet lanes froze the base on purpose, for zero drift at init, slice rollback and organs that detach exactly, and they got comparable HOP2 at about a third of the CodeKL. "Healing" presumes foreign tissue, but lane weights are grown in place against the recipient's own activations, so there is no transplant seam. What a frozen base cannot do is suppress its own competing answer or change how it reads the lane. That is testable (Experiment 1), but nothing in your logs points there yet.

**What is actually holding you back.** Four findings from the repo reshape the plan:

1. **Caesar is not yet a result.** At n=24 the L4 run went 4→9 correct (best-case exact McNemar p = 0.0625) and the A100 run went 2→6 (p = 0.125). Stock itself flips 2 items between GPUs. The A100 replicate reached a lower train loss (0.029 vs 0.054) and a lower held-out score (0.250 vs 0.375).
2. **Both organs already fit their targets; every shortfall is held-out.**
   - Caesar train KL is ~0.03–0.05 with retention flat at ~0.0008 against a 0.02 budget. The solver ran out of training signal, not authority.
   - The HOP2 lane is at the donor's own level across discovery sets: 10KV 0.64–0.66 vs donor 0.62–0.69, Both 0.50–0.53 vs 0.50–0.53.
   - Only `9KV_5s` has headroom (0.61–0.66 vs 0.75–0.78), so HOP2 with the 1.7B donor can no longer separate methods on accuracy.
3. **Stage 3's negative R² is an estimator artifact.** The maps were fit on 2,048 tokens (`experiments/phaseD_solver_discovery.py:558`): read maps at n/p = 2, write maps at n/p = 1, the interpolation threshold. It says nothing either way about whether a linear map exists.
4. **The size tax is ~11% once, not ~5% per organ.** A vanilla config widens all 28 layers (`platonicswap/quiet_lane_gn.py:217`): 2.36M × 28 = 66M parameters, of which the active 12-layer band is 28M. Further organs in other bands are free.

## Ranked plan

| # | Experiment | Answers | A100-hours |
|---|---|---|---|
| 1 | Caesar diagnosis + seam healing | your Q1, catch 5 | ~3.5 |
| 2 | Fair LoRA/AdamW comparator | catch 1 | ~10 |
| 3 | Non-twin ladder to a real benchmark | catches 2, 3 | 2 → 6 → 25, gated |
| 4 | Transport as read-initialisation | catch 6 | 0.3 to first kill, ≤3 |
| 5 | Fold the lane back into the base | catch 4 | ~2 |

Experiment 1 is cheapest per decisive answer; Experiment 2 is the most consequential in absolute terms. They can run in parallel.

### 1. Caesar: frozen-base ceiling vs two-shift under-determination

**1a. Fix the measurement (~0.3 h).**
- Build a discovery set of 520 items per shift (26 queries × 20 demo draws), shifts 1–12, same header, with **three** random demos. Every sealed Caesar item has exactly two demo lines, so collision is impossible without reading the suite.
- Make first-token top-1 the primary metric. The current metric is 4-token greedy generation with exact string match (`experiments/phaseD_solver_discovery.py:157`), and termination fell 1.00 → 0.92.
- Keep only shifts where donor ≥ 0.80 and donor − stock ≥ 0.20. The 95.8% donor figure is for the 24-item template; the pooled multi-template donor in Dead End §7 was ~0.56.

**1b. Forward-only diagnostics on the recompiled baseline (~0.4 h; save `fp32_deltas` this time).** First read accuracy on +2/+4 with unseen demos, which tells you whether it memorised prompts or learned two tables. Then:

| Diagnostic | Ceiling predicts | Under-determination predicts |
|---|---|---|
| Wrong answers on +3 | stock's answer | the X+2 or X+4 answer |
| Scale lane write columns only, α ∈ {0.5, 1, 1.5, 2, 3} | +3 rises ≥ 10 pp within KL ≤ 0.02 | flat or falls |
| Direct logit attribution of lane writes on failing +3 items | points at the correct letter, base outvotes it | points at a wrong letter |

**1c. The separating factorial (6 compiles, ~2.5 h), 48 prompts unless noted.**

| Cell | Train shifts | Base | Band |
|---|---|---|---|
| A | {2, 4} | frozen | L20–27 |
| B | {2, 4} | seam-healed | L20–27 |
| C | {1, 2, 4, 5, 6, 7, 8, 9} | frozen | L20–27 |
| D | same 8 | seam-healed | L20–27 |
| E | same 8 | frozen | L12–27 |
| F | same 8, 192 prompts | frozen | L20–27 |

C−A is the data effect, B−A and D−C the base effect, E−C the band, F−C the prompt count. Read out +3 (interpolation), +10 (extrapolation) and train shifts on unseen demos.

**Seam definition.** The Caesar band ends at L27, so there is no downstream layer to heal; the seam is in-band.

```
min  L_task + λ·L_ret + (γ_L/2)·‖δ_lane‖² + (γ_B/2)·Σ_{W∈S} tr(ΔW Σ_W ΔWᵀ)
Σ_W = E_generic[x xᵀ], scaled to unit mean eigenvalue
grad_W += γ_B·ΔW·Σ_W        H·V += γ_B·V·Σ_W        (exact, PSD)
```

- The penalty equals E‖ΔW·x‖² on generic inputs: stiff where the base is used, soft in its generic null space.
- Primary S is base `o_proj[:, :q0]` and `down_proj[:, :f0]`; the minimal arm is RMSNorm gains plus final norm; the maximal arm is the full band.
- Sweep γ_B/γ_L ∈ {10³, 10², 10}, with plain ridge (Σ = I) as an ablation.
- Code changes needed: `gamma_ridge` is a scalar applied at `quiet_lane_gn.py:552`, `:560`, `:667` and `:750`; `ActiveSliceLinear` only covers appended slices; verification must move to the uint16-delta path.

**The bf16 trap.** Base entries carry ~8 significant bits, so any change below roughly 0.2–0.4% of |w| rounds away at fold, and a heavy base ridge produces exactly such deltas. v2.1 is the precedent: 19.9M changed entries out of ~78M addressable (my shape arithmetic), about a quarter. Score every seam arm after folding, and report changed-entry count and fold gap.

**Criteria.**
- **GO seam healing:** the seam cell beats its frozen twin by ≥ 8 pp on held-out-shift accuracy (paired McNemar p < 0.01), post-fold, KL-matched within 5%, Code/Prose KL ≤ 0.02.
- **NO-GO:** under 4 pp, or the gain is lost at fold. The base stays frozen and this goes in `DEAD_ENDS.md`.
- **Kill early:** if 1b shows the under-determination pattern, drop cell B and keep D as the single confirmatory cell.
- **GO data rule:** C ≥ A + 20 pp and ≥ 0.70 on +3. Adopt "≥ 8 values per skill parameter", the analogue of your Gate 2 result (fixed demos 0.469/0.465, varied 0.613/0.680).
- **Kill Caesar as a showcase:** best cell under 0.60 on +3 with donor ≥ 0.90.

My prior is ~70% data diversity and ~10% each for ceiling, band and measurement artifact. Extra freedom has not bought held-out accuracy three times already: Q/K on top of V/O/MLP (n.s.), head+MLP vs MLP-only (0.547 vs 0.641), and the NLL guard (+6 pp at 13× KL).

### 2. Fair LoRA/AdamW comparator

| Arm | Parameters | Optimizer | Isolates |
|---|---|---|---|
| Lane-GN | quiet lane | GN v2 | current method |
| Lane-AdamW | same lane, same init | AdamW | the optimizer |
| LoRA-AdamW | rank-matched LoRA, merged | AdamW | the parameterization, at zero size growth |
| LoRA-gold | same LoRA, gold answer-token CE | AdamW | what a practitioner would run |
| Lane-GN-logit | lane, donor answer-logit KL | GN v2 | never run on HOP2 |

- **Matched parameters:** the +256 MLP lane is 786,432 per layer, exactly LoRA rank 64 on gate/up/down. The +2KV head lane is rank ~154 on q/k/v/o; the full lane is rank ~105 on all seven.
- **Same objective:** wrap `QuietLaneProblem.eval_loss_and_grad` in an AdamW loop. That gives identical loss, batches, FP32 graph, explicit ridge (weight decay 0) and bf16 fold. Keep it under `experiments/baselines/`, never imported by `platonicswap/`.
- **Matched compute:** one GN8 compile is ~230 matvecs, roughly 400 full-batch AdamW steps (take the exact figure from `total_matvecs`). Score AdamW at 50/100/200/400 steps, plus one 4× run at the best learning rate.
- **Matched KL:** the baseline picks its best (lr ∈ {3e-4, 1e-3, 3e-3}, steps, λ) on validation seeds subject to match-split KL ≤ GN's. Also report the α-scaled match for continuity.
- **Test set:** fresh seeds, n=512 per endpoint.
- **Determinism:** full-batch AdamW from the same deterministic init is also seed-free. Determinism only separates GN from randomly initialised LoRA, so run 3 seeds there.
- **Where to read it:** Caesar on Experiment 1's recipe is the accuracy battleground. On HOP2, read KL at equal accuracy and `9KV_5s`.

**Criteria.**
- **GN wins:** ≥ +5 pp over the best AdamW arm at equal-or-lower KL and equal compute, with the paired-bootstrap 95% CI excluding 0.
- **Tie:** under 5 pp with the CI spanning 0. The claim shrinks to "deterministic, no learning-rate tuning, label-free, reversible", and solver work stops being the priority.
- **Lose:** ≤ −5 pp. Same consequence, and the README says so.
- **Kill:** if Lane-AdamW at the first learning rate is within 2 pp at ≤ ¼ compute, stop the grid and record a tie.

Expect a tie on accuracy, possibly a GN edge on KL per point, and LoRA-gold beating everything on HOP2, because labels are not capped by a 65% teacher.

### 3. Non-twin ladder (4B, optionally 8B → 0.6B)

**Recipe: logits only.** Nothing references donor layers or heads, so depth 36 and 32 Q-heads are irrelevant. The one requirement is an identical tokenizer; assert it.

```
L_task = (1/N) Σ_n (1/|S_n|) Σ_{t∈S_n} KL( p_D(· | x_n, ŷ_<t) ‖ p_θ(· | x_n, ŷ_<t) )
```

- ŷ is the donor's greedy solution and S_n the answer span.
- Keep items where the donor is right and stock is wrong; labels filter but never appear as targets.
- Curvature is the existing softmax Fisher, and the all-position JVP already exists (`slice_mode="shifted"`).
- Choose the band from the recipient alone: put lanes in all 28 layers at δ=0, score each layer by predicted reduction ½·gᵀ(H+τS)⁻¹g, and take the best contiguous 12.
- Attention matching needs a `teacher_map` and a 4→2 Q-head collapse (`quiet_lane_gn.py:449` passes an empty map). Don't build it until the logit path passes.

**Arms at every stage:** 1.7B-taught, 4B-taught, LABEL-ONLY (smoothed gold, no donor), SHUF-TEACHER, and LoRA-AdamW on the same loss.

| Stage | Task | GO | Kill |
|---|---|---|---|
| 3a (2 h) | HOP2, answer-logit KL from 4B | ≥ 0.60 10KV at KL ≤ 0.005; headline if it exceeds the 1.7B donor's ~0.65 | under 0.45 |
| 3b (6 h) | RULER-style variable tracking, generated in-repo: 3–5 hops, multi-token answers, train ≤ 1k tokens, test 1k/2k/4k | gap ≥ 20 pp first; then ≥ 50% gap recovery, ≥ SHUF + 15 pp, KL ≤ 0.02 | under 25% recovery |
| 3c (25 h) | GSM8K, N ∈ {64, 256, 1024}, test n=1319, SVAMP as cross-dataset | ≥ +5 pp and ≥ 25% of gap (p < 0.01), ≥ +3 pp SVAMP, within 2 pp of LoRA-KD, donor-taught ≥ LABEL-ONLY − 3 pp | N=64 and N=256 both under +2 pp |

- This is distillation. "Transfer from the donor" rests on LABEL-ONLY and on 4B-taught beating 1.7B-taught, and neither control has been run for any logit-KL arm.
- My odds are roughly 65% for 3a, 50% for 3b and 20% for 3c.
- Skip MBPP as a primary: n=500 gives ±2.2 pp and needs a sandbox.

### 4. Transport: keep zero-polish dead, run one sound falsifier, then close

**Why literal copying is a mirage at a 2:1 width ratio.**
- The read map has rank ≤ 1024 of 2048.
- What matters is per-neuron error, not whole-state R²:

  ```
  1 − R²_i = (g_iᵀ Σ_ε g_i) / (g_iᵀ Σ_D g_i),    ε = E·x_R − x_D
  ```

  Task-contrastive neurons read exactly the low-variance directions a generic-text map does not cover.
- SwiGLU multiplies two noisy reads. At a whole-state R² of 0.4, each read correlates ~0.63, the product ~0.4, so R² is ~0.16 per neuron before the write map and before 12 layers compound.
- Your own Qwen2.5 7B→1.5B record agrees. Whole-state R² was 0.27–0.44 with position 0 excluded. Donor-init plus polish against random-init plus polish gave 60.0 vs 60.0, 58.4 vs 65.7 and 28.9 vs 26.6.

**Why Stage 3 still proved nothing.** Expected held-out R² for least squares is about 1 − (1−ρ)(1 + p/(n−p−1)), which is 2ρ − 1 at n/p = 2. The observed −0.47 to +0.18 then implies a true ρ of roughly 0.27–0.59. The fit also has no intercept while R² is mean-centred (`platonicswap/transport_init.py:59`, `:80`).

**The test: a zero-drift read-init race.** Install donor-derived read rows only and leave write columns at exactly 0, so the model is stock at init. Then run identical GN on Caesar. The arms are:
- quiet-SVD (current);
- spectrum-matched random (exists);
- donor reads for task-contrast neurons;
- wrong-source donor neurons through the same map;
- recipient-native task-contrast directions with no donor weights, which is the decisive control.

**Gates.**
- **Gate 0:** identity control in FP32 ≤ 1e-3.
- **Gate 1 (0.3 h):** fit the map on ≥ 100k tokens including task prompts, with an intercept and cross-validated ridge. Median per-neuron pre-activation R² must be ≥ 0.5 on held-out task tokens. Otherwise stop.
- **Gate 2:** donor reads must beat both quiet-SVD and recipient-native by ≥ 5 pp at step 2 and ≥ 3 pp at step 8, and beat wrong-source. Otherwise close permanently.

My prior for GO is ≤ 15%.

### 5. Fold the lane back into the base

- **Closed form, no solver:** per layer, solve ΔD = argmin E‖ΔD·h(x) − D_lane·a_lane(x)‖² + ρ·tr(ΔD Σ_h ΔDᵀ) over task and generic tokens, where h is the base MLP hidden activation. This yields a standard-shape checkpoint.
- **If the fit is poor:** run two GN steps of self-distillation into the base band, with your own lane model as teacher. This is the one place seam healing is clearly the right tool.
- **GO:** retains ≥ 90% of the lane's gain at CodeKL ≤ 0.01 post-fold. Otherwise keep lanes and state the 11%.

## Caveats

- I took the Qwen3-4B/8B geometry and shared vocabulary from the charter, not from the configs.
- GPU-hours are extrapolated from Phase E's ~25 minutes per compile.
- Parameter counts and the 25% changed-entry figure are my shape arithmetic.
- Priors are judgment.
- Phase E's checkpoints were lost with the Colab session, so Experiment 1b needs one recompile. Persist `fp32_deltas` and JSON after every arm from now on.
