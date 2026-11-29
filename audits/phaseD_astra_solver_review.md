**Phase B demonstrates that an appended, ungated SwiGLU lane can improve HOP2 with every stock weight frozen. It does not establish that the lane detects HOP2 prompts, or that it implements the donor’s circuit.** The most consequential finding is that the HOP2 loss observes the **original** seven recipient head groups. An appended MLP or attention head earns credit by changing the residual input to a later stock head. That makes residual steering a direct solution to the stated objective. [Phase B targets and score extraction](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:256) · [Head indexing](/tmp/PlatonicSwap/platonicswap/deterministic_gn.py:86)

| Upgrade | Verdict | First experiment |
|---|---|---|
| 1. Donor-directed retention | **MODIFY.** Use a one-sided observed-text NLL guard as the primary arm. Treat any use of generic donor logits as a separate source of supervision. | Compare coherent task supervision, broken task supervision, and generic donor distillation at matched generic drift and donor agreement. |
| 2. Quiet-lane GN | **KEEP. Highest priority.** Fix and instrument the curvature operator before increasing solver budget. | Replay the second outer iteration from the first accepted state, with the original loss, in FP32 and folded BF16. |
| 3. Weight transport | **MODIFY.** Test transport of identifiable donor units with separate read and write maps. Drop the premise that one layerwise projection makes the models interchangeable. | Score the literal transported checkpoint at **zero polish** against self, wrong-source, and GN-only controls. |

I reviewed the repository read-only. I used the published v2.1 summary for historical comparisons, kept `sealed_suite_v1` closed, and ran no model experiments. The numerical thresholds below are proposed discovery decisions, not measured outcomes.

## 1. What the evidence says about an implicit gate

The implemented generic loss is **forward** \(D_{\mathrm{KL}}(p_R\|p_\theta)\). It is neither symmetric KL nor \(D_{\mathrm{KL}}(p_\theta\|p_R)\). HOP2 uses recipient targets on both generic text and 16 one-hop guard prompts. Caesar uses generic retention and donor next-token distributions on shifts +2/+4. At stock, the retention gradient is zero. Its local curvature penalizes any change visible in generic logits, including a change that improves observed-text likelihood. This favors directions with high task effect per unit of generic drift. A prompt detector is one possible solution. A feature useful on both distributions, with different excitation frequencies, is another. [Loss implementation](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:284) · [Actual arm arguments](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:596)

The Phase B numbers support that narrower interpretation.

| Discovery arm | Accepted steps | HOP2 paired Both | Caesar +3 | L27 task / generic drift | Code / prose PPL ratio |
|---|---:|---:|---:|---:|---:|
| Stock | — | 8/128 | 2/24 | — | 1.0000 / 1.0000 |
| HOP2 head-only | 1 | 24/128 | 1/24 | .1390 / .0293 | .9964 / 1.0037 |
| HOP2 MLP-only | 10 | 68/128 | 3/24 | .1635 / .0240 | .9957 / **1.0117** |
| HOP2 simultaneous | 10 | 67/128 | **5/24** | .1563 / .0240 | .9982 / **1.0093** |
| Caesar simultaneous | 1 | 9/128 | **4/24** | .1286 / .0300 | 1.0005 / 1.0043 |

The 6.82× is a ratio of relative Frobenius norms of **whole-layer residual changes**, after propagation through the rest of the model. The monitor uses the first 16 task prompts and up to 16 code plus 16 prose documents. It does not measure appended-neuron activation, causal benefit, or trigger detection. The Caesar arm achieves 4.28× on this measure for a gain of two answers. Conversely, the MLP arm already improves code PPL while worsening prose PPL. Pooling “generic” hides an effect that matters to the proposed redesign. The 311-tensor, zero-hook, exact-slice and reload checks are recorded for the two simultaneous arms. `all_pass` is their engineering verification. [Drift calculation](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:140) · [Monitor samples](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:521) · [Arm measurements](/tmp/PlatonicSwap/results/phaseB_quiet_lane_v2.json:181) · [Verification records](/tmp/PlatonicSwap/results/phaseB_quiet_lane_v2.json:882)

There is also a built-in selectivity bias **before GN**. Gate and up start with identical bottom-SVD rows, so a new neuron initially computes \(a\,\mathrm{SiLU}(a)=a^2\sigma(a)\). The initial zero write comes from `down_proj=0`, not from proof that the neuron is silent. The SVD collector flattens padded activations without masking and takes the first 1,024 rows. The retention loader places code before prose. The fitted “generic” subspace can therefore reflect padding and early code batches disproportionately. I would rerun masked, source-balanced SVD and a spectrum-matched generic-independent initialization before assigning the selectivity to the solver. [Initialization and collection](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:88) · [Corpus ordering](/tmp/PlatonicSwap/experiments/phaseA_donor_mined_qt0.py:65)

Two limits apply to the broader evidence:

- In sealed v2.1, GRAFT beat V/O/MLP-only by 1.37 points on 10KV, with paired 95% interval **−0.78 to +3.52 points**. That supports “the dense edits carry most of the measured gain.” It is not an equivalence test. The Phase B MLP and simultaneous arms differ by one paired-Both success on a different, discovery sample. Neither comparison establishes a general ranking of heads and MLPs. [Published paired comparison](/tmp/PlatonicSwap/results/hop2_sealed_v21/run_summary.json:3488)
- The cosine ordering is worth testing prospectively. It is a cosine of **dense-edit attention-loss gradients** against gradients from 32 actual HOP2 prompts. It changes with parameterization and preconditioning. The symbolic arm gives two solved two-hop demonstrations, and the Python generator gives two solved lookups as comments before a third lookup. These are informative cross-format tests of the same computation. Phase C’s generic-prefix dreams reached 9/128 Both versus 8/128 stock, while the symbolic arm reached 48/128. Phase A and C also have different recorded stock scores. I found the Python experiment script, but its output destination is outside the checkout. I can verify the generator and protocol, not independently certify the quoted Python result or six-regime \(\rho\) from the committed A/C JSONs. For a new solver, a better preregistered local predictor is \(g_{\rm target}^{T}H^{-1}g_{\rm source}\), evaluated on the actual editable blocks. Using it to select data makes the selection task-informed. [Gradient definition](/tmp/PlatonicSwap/experiments/phaseA_donor_mined_qt0.py:107) · [Phase A results](/tmp/PlatonicSwap/results/phaseA_donor_mined_qt0.json:3) · [Phase C results](/tmp/PlatonicSwap/results/phaseC_datafree_dreaming.json:3) · [Python protocol](/tmp/PlatonicSwap/experiments/mini_pc2_controls.py:45)

## 2. Upgrade 1 — permit useful generic changes and identify their source

**Primary arm.** Give the task loss a tolerance for generic regression. For a fixed source/document group \(j\) with \(n_j\) valid next-token positions, define

\[
h_j(\theta)=\frac1{n_j}\sum_{i\in j}
 \left[\operatorname{CE}(q_i,p_{\theta i})-\operatorname{CE}(q_i,p_{Ri})\right]-b_j,
\qquad
L=L_T+\frac{\lambda}{2}\sum_j w_j[h_j]_+^2+
\frac{\gamma}{2}\|\delta\|^2.
\]

Use \(q_i=e_{y_i}\), the observed next token, and start with \(b_j=0\). Keep code and prose groups separate. Retain the original one-hop guard for comparisons on HOP2-trained arms. For a claim of Python-only calibration, exclude English HOP guard prompts from **all** arms in that comparison. At stock the generic penalty has zero gradient. A task update that improves a group’s NLL can proceed without a generic reward. Group-level averaging still permits individual regressions, so report upper-tail document harm and token-level drift separately.

This has an implementable PSD curvature. Stack the logits for group \(j\), let \(u_i=(p_{\theta i}-q_i)/n_j\), \(F_i=\operatorname{diag}(p_{\theta i})-p_{\theta i}p_{\theta i}^{T}\), and let \(u_j\) stack the \(u_i\). On the active side the exact logit Hessian of the penalty, before multiplying by \(\lambda w_j\), is

\[
C_j=u_j u_j^T+h_j\,\operatorname{blockdiag}_{i\in j}(F_i/n_j).
\]

Use zero on the inactive side and choose zero at the boundary. The parameter GGN contribution is \(J_j^TC_jJ_j\). Replacing \(q_i\) with \(p_{Di}\) gives a one-sided **donor-KL regression guard**. It has no drive toward the donor at stock, but the generic donor still decides which task updates incur a penalty. In contrast, adding ordinary \(\beta D_{\rm KL}(p_D\|p_\theta)\) gives logit gradient \(\beta(p_R-p_D)\) at stock. That is generic logit distillation by construction.

**If you test a geodesic arm**, specify its geometry. A practical local version uses \(v=z_\theta-z_R\), \(d=z_D-z_R\), and the stock logit Fisher \(F_R\), which removes the additive-logit gauge. Penalize distance to the **finite segment**:

\[
a=\operatorname{clip}_{[0,1]}\frac{d^TF_Rv}{d^TF_Rd},\qquad
R_{\rm seg}=\tfrac12(v-ad)^TF_R(v-ad).
\]

In the interior its curvature is \(F_R-(F_Rd)(F_Rd)^T/(d^TF_Rd)\). Outside the segment it is \(F_R\). Use ordinary Fisher drift when \(d^TF_Rd\) is numerically negligible. This is a local Fisher metric around the exponential-interpolation path \(p_a\propto p_R^{1-a}p_D^a\). An unbounded orthogonal projector would also give free passage **away from** the donor and arbitrarily far past it. Even the finite segment can penalize improvements outside the donor direction. I would run it after the NLL arm.

**The distinguishing control is generic-KD-only on the identical quiet lane, accompanied by a broken-task arm.** Use this small factorial experiment:

| Arm | Task signal | Generic signal |
|---|---|---|
| A | Coherent donor task targets | One-sided observed NLL |
| B | Within-format, length-matched shuffled task targets | Same NLL guard |
| C | Coherent donor task targets | One-sided donor guard or segment |
| D | Same shuffled targets as B | Identical generic donor signal as C |
| E | No task supervision | Full generic \(D_{\rm KL}(p_D\|p_\theta)\) with the same NLL guard |

Keep architecture, initialization, sites, fit tokens per applicable stream, and maximum curvature-product budget fixed. Also retain the existing recipient-KL arm. On a **separate matching split**, tune KD strength and a static output-column dose. Match code and prose \(D_{\rm KL}(R\|M)\) and the achieved change in \(D_{\rm KL}(D\|M)\). Predeclare tolerance, for example 5% relative for stock KL and an absolute tolerance for donor-gap changes near zero. Compare achievable frontiers if no match exists. One scalar dose cannot generally match all these quantities. The existing bisection assumes monotonicity and permits unsuccessful matches in non-strict mode. [Matching helper](/tmp/PlatonicSwap/platonicswap/deterministic_gn.py:478)

**Interpretation.** If E reproduces C’s generic-code and transfer gains at the matched point, generic KD is a sufficient explanation. If A beats B on unseen dependency-bearing code and English HOP2, and removing the same appended units removes both gains, you have evidence for cross-domain use without generic donor-logit training. C versus D measures how much coherent task supervision adds with generic donor information held fixed. No loss function alone can establish that conclusion.

## 3. Upgrade 2 — what stopped, and how to fix it

**What actually stopped the runs:** one proposal was accepted. Given the reported ten-step cap and the checked-in control flow, the next outer iteration exhausted the three damping trials without accepting another proposal. Each trial can discard a non-descent direction immediately or try six step sizes \(1,\frac12,\ldots,\frac1{32}\). Acceptance is strict `loss1 < loss0`, without an Armijo slope condition or predicted-reduction test. The JSON saves `len(hist)` and discards even the accepted-step details. It contains no rejected losses, CG residuals, curvature products, actual CG count, or termination reason. **A unique numerical root cause for either run is unrecoverable from this artifact.** [CG and acceptance](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:390) · [Serialization](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:602)

Four properties narrow the diagnosis considerably.

1. **The zero-gradient structure is exact.** Write a new lane as \(y=O f_\phi(x)\). At \(O=0\), \(D_\phi y=0\), while \(D_Oy[\dot O]=\dot O f_\phi(x)\). At initialization only appended O/down columns can receive task signal through the lane. The new Q/K/V and gate/up rows become observable after a write exists. BRIDGE7 scores stock groups 0–7, never new groups 8–9. Because it reads block inputs, **all appended L19 writes have zero direct HOP2 task gradient throughout the fit**. They can receive retention gradients. Earlier writes can steer later stock groups. The accepted first step itself rules out “all task gradients were zero” as the explanation. [Wrappers and masks](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:230) · [Routing loss](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:275)
2. **Ridge and damping are conflated.** The objective contains \(\mu_0\|\delta\|^2/2\) and the gradient contains \(\mu_0\delta\). The operator adds only `cur_mu*v`, initially \(\mu_0v\). After an accepted full step, `cur_mu` can fall below \(\mu_0\). The modeled curvature can thus omit part of the objective’s own ridge. The call sites use \(\mu_0=.10\) for HOP2 and .05 for Caesar, both with \(\lambda_{\rm KL}=2\). The first accepted step size is unavailable, so the artifact cannot tell us whether that halving occurred in either stalled run. [Ridge and operator](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:317) · [Damping update](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:424)
3. **CG is being given an approximate operator that need not satisfy its assumptions.** `eps=.05/||v||` fixes the **total parameter displacement** at .05. The forward difference crosses BF16 activation casts, while the transpose product uses autodiff. Casting the final logits to FP32 cannot recover the lost signal. The resulting map need not be additive, symmetric, or PSD. Plain CG has a default budget of ten and absolute breaks at \(r^Tr<10^{-10}\) or \(p^TAp\le10^{-10}\). Small scale and negative curvature trigger the same latter branch. The wrapper also evaluates a separate FP32 delta matmul, whereas deployment folds the delta into BF16 weights and uses a single matmul. Reload parity checks folded versus reloaded, not wrapped versus folded. [Wrapper and fold](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:193) · [Finite difference](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:329)
4. **Attention and Caesar have additional failure modes.** Qwen applies learned RMSNorm to each 128-dimensional Q and K before RoPE. Small pre-norm Q/K on generic inputs need not yield small attention scores. Away from the epsilon floor, positive radial rescaling is nearly invisible, while angular perturbations of a small vector can be amplified. V has no corresponding head norm. For Caesar, calibration matches only the final prompt position, while evaluation requires the correct generated line **and** newline/EOS termination. Improving first-token KL need not improve exact match. Record letter-token mass, answer margin conditional on letters, and termination separately. A follow-up donor-rollout KL through termination on +2/+4 is a separate objective arm. [Qwen attention implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) · [Caesar objective](/tmp/PlatonicSwap/experiments/phaseB_quiet_lane_expansion.py:298) · [Exact-match scorer](/tmp/PlatonicSwap/platonicswap/sealed_eval.py:1016)

**First replay.** Hold the legacy initialization, datasets, objective and ridge fixed. Recreate the first accepted state. From an immutable snapshot evaluate the old CG direction and normalized \(-g\) across the same dose grid in wrapped BF16, FP32 eager, and the actual folded BF16 model. Use \(-g\) only as a directional diagnostic. Log task, retention and ridge separately, block gradient norms, \(g^Td\), relative CG residuals, \(p^TAp\), proposed versus BF16-changed weights, and actual versus predicted decrease. Check \(u^THv-v^THu\), positivity, and the JVP/VJP adjoint identity on fixed block probes. Descent along \(-g\) alone implicates the direction calculation. Descent only in FP32 implicates precision or deployment representability. A small full gradient with task and ridge cancelling supports stationarity of the stated objective. Those observations lead to different fixes.

**Replacement solver.** Parameterize only active slices. Use an FP32 eager functional forward, with matching AD JVP and VJP, fixed batches, TF32 disabled for the reference calculation, and stock rotary buffers preserved. With fixed ridge \(\gamma\), a separate positive LM damping \(\tau\), and positive block scale \(S\), solve

\[
g=\nabla L_{\rm data}+\gamma\delta,\qquad
H=\sum_i J_i^TC_iJ_i+\gamma I,\qquad
(H+\tau S)s=-g.
\]

For legacy routing, \(C_i\) is the weighted sum of full and BOS-excluded categorical Fishers with the existing query mask and layer weights. For logit KL it is the student softmax Fisher. For the new guard use the active curvature above. Normalize cached teacher probabilities in FP32. Use relative-residual PCG, e.g. \(10^{-2}\) with a 32-product cap, and record a budget exit distinctly from convergence. A simple reproducible block preconditioner uses blocks per layer and projection, split by KV group or MLP tile. Estimate \(\operatorname{tr}(H_{bb})/\dim b\) with fixed sign probes, floor it positively, and use those scales in block Jacobi. The actual coupled matvec retains cross-block terms.

At step zero solve **O/down only**. Recompute features and Jacobians after that write. Then solve input blocks with writes fixed, followed by a coupled polish. Compare this schedule with repaired joint GN at equal matvec budget. For additional balancing, \(U_j\mapsto cU_j,\ D_{:j}\mapsto D_{:j}/c\) is an exact SwiGLU up/down gauge in real arithmetic. The analogous shared-V scaling must compensate both O-head blocks of its GQA group. Gate-row rescaling is not such a gauge. Prefer preconditioning coordinates to changing physical weights under a fixed weight-space ridge.

Accept proposals using \(\rho=(L_0-L_1)/(-g^Ts-s^THs/2)\), with a positive predicted decrease, for example accept at \(\rho>0.1\) and reduce damping at \(\rho>0.75\). Restore trials by copy. Keep a best **folded BF16** feasible candidate and log any FP32 improvement lost on folding. For the claim that new heads learn donor routing, add a separately named arm that directly scores specified donor groups against **appended** groups 8 and 9. That changes \(L_T\) and must be compared separately from the solver repair.

## 4. Upgrade 3 — what can actually be transported

Both checkpoints have head dimension 128, 16Q/8KV, the same RoPE base, and the same RMS epsilon. The residual widths differ. This makes copying an intact GQA group plausible. It does not provide a shared residual coordinate system. For a donor-to-recipient map \(T\), an exact receiver read \(W'T=W_D\) exists on a relevant linear subspace only if the donor read kills the directions lost by \(T\) there. A low-dimensional circuit may satisfy this approximately even when the full layer cannot. [Recipient config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [Donor config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json)

**Fit two read maps and an independent write map per tested layer.** With paired valid tokens as columns, let \(X_R,X_D\) be post-input-RMSNorm states for attention, or post-attention-RMSNorm states for the MLP. Fit the bias-free map \(E:R\to D\) separately for each. If \(X_R=U\Sigma V^T\), ridge gives

\[
E=X_DV\,\operatorname{diag}\!\left(\frac{\sigma_i}{\sigma_i^2+\eta}\right)U^T.
\]

Fit \(B:D\to R\) analogously using paired **unnormalized residual** states or residual increments at the write boundary. Specify which target you used and validate projected *increments* on held-out documents. \(B=E^T\) is unjustified for these regressions. Use source-balanced, unpadded tokens, many more independent contexts than the current first-1,024-row SVD, and a discovery-only rank/ridge selection split. Report held-out explained variance for the **selected reads and writes**. A high whole-residual fit can coexist with total loss of the circuit direction.

For a selected set \(I\) of at most 256 donor SwiGLU neurons, copy complete triplets:

\[
G'=G_D[I,:]E_{\rm mlp},\qquad
U'=U_D[I,:]E_{\rm mlp},\qquad
D'=B\,D_D[:,I].
\]

If the selected gate and up preactivations are reproduced, these equations preserve the selected nonlinear features and project their sum of writes. Arbitrary SVD mixing across 6,144 intermediate neurons does not commute with coordinatewise SiLU and multiplication. Select triplets on discovery by donor lesion effect or a preregistered contribution criterion, and test those selections on independent contexts. Task-guided selection should be reported as such.

For each selected donor KV group \(g\), pack its **two** query heads, one K, one V, and corresponding O columns in recipient slot order:

\[
Q'_h=Q^D_hE_{\rm att},\quad K'_g=K^D_gE_{\rm att},\quad
V'_g=V^D_gE_{\rm att},\quad O'_h=B O^D_h .
\]

The decisive compatibility test is the score the stock recipient actually computes. With \(N_\gamma(v)=\gamma\odot v/\sqrt{\|v\|^2/128+\epsilon}\), it is

\[
s'_{ijh}=
\frac{
 [R_i N_{\gamma^R_q}(Q'_h x_i)]^T
 [R_j N_{\gamma^R_k}(K'_g x_j)]
}{\sqrt{128}}.
\]

Qwen has a single length-128 Q gain and a single K gain **per layer**, shared across heads. Appended heads inherit the recipient gains. Copying donor gains changes stock heads. Premultiplying the Q rows by \(\operatorname{diag}(\gamma_D/\gamma_R)\) would correct the numerator but change the RMS denominator by an input-dependent factor. An arbitrary rotation of head coordinates can also change relative-position scores. Keep donor head coordinates and frequency ordering. Measure masked post-norm, post-RoPE routing KL by relative position, then measure the projected **OV write**. Good attention with an incorrect write is a failed transport. [Stock scoring path](/tmp/PlatonicSwap/platonicswap/deterministic_gn.py:86) · [Shared gains and RoPE order](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)

Three controls make this experiment interpretable:

- **Identity-map positive control.** On a disposable same-model clone, move a known stock unit or KV group into appended slots and silence its original write. Recover the original sublayer output to the expected numeric tolerance, including cached decoding. This catches packing, head order, and rotary errors before cross-scale inference.
- **Literal transport at step zero.** Save donor tensor IDs, maps, selected slots and the installed BF16 checkpoint. Score its routing, writes and behavior before GN. Nonzero copied O/down columns contribute immediately and may duplicate existing stock behavior. Exact slice rollback is compatible with a nonzero installed write. If exact initial stock parity is also desired, preserve a separate zero-write construction checkpoint.
- **Wrong-source and polish controls.** Compare with recipient-self units, matched wrong donor groups/triplets, deliberately broken read/write pairings, and quiet-SVD GN-only at 0, 1 and 2 steps. A consistent permutation of whole triplets is a positive invariance check. Measure fidelity first on aligned stock states, then in a free-running recipient after all inserts. The 12-layer joint arm has **28.31 million** editable appended weights. Two GN steps in that space can learn a substantial new function. If raw transport fails and GN-only catches up, call the outcome donor-supervised compilation. If separate per-feature regressions rescue it, call that feature distillation.

## 5. Discovery implementation and decision rules

I would add three isolated modules: `quiet_lane_gn.py` for compact slices, block solves, materialization and trial logs; `retention_objectives.py` for losses and curvature products; and `transport_init.py` for masked paired-state fits, unit packing and provenance. A single `phaseD_solver_discovery.py` should drive all arms from the same split manifest and budget. Keep the legacy Phase B script as the reproduction baseline. First repair GN with its original objective. Then vary retention while holding the repaired solver fixed. Test transport at zero polish before crossing it with either change.

Use separate **fit, matching, and final discovery-test** partitions. Save per-item correctness, original/flip pairing, donor scores, source-file IDs, token counts, folded checkpoint hashes, optimizer trial records, and compiler/backend settings. Preserve real source identities when collecting text. The current loader assigns code sources via `i % 12` after shuffling, which cannot support a genuine source-file bootstrap. [Current source labels](/tmp/PlatonicSwap/experiments/phaseA_donor_mined_qt0.py:65)

| Decision | Proposed GO criterion |
|---|---|
| **Numerical repair** | On a small FP32 reference, JVP/VJP adjoint and GGN symmetry relative errors below \(10^{-3}\) on well-scaled fixed probes, positive damped curvature, and a unit test for the exact zero-gradient blocks. On both stalled arms, obtain a second folded-feasible decrease **or** document reproducible stationarity/quantization with the replay. More accepted steps alone earns no behavioral claim. |
| **Improves on Phase B HOP2** | Rerun v2 MLP-only and joint on identical fresh items. Use paired Both as primary. Require at least **+3 pp** over the stronger predesignated comparator and a paired 95% lower bound above zero. Require 10KV, Flip, 9KV5s and 1-hop lower bounds above **−2 pp** versus that comparator. Run matched self, shuffled-teacher and wrong-site arms. |
| **Improves Caesar +3** | Keep +3 entirely out of fitting, matching and model selection. Use unseen discovery templates, cases, wraparound letters, and independently varied demonstrations. Compare against **both** v2 Caesar and the v2 HOP2 joint arm that already scored 5/24. Require at least **+5 pp** exact match over both and positive paired lower bounds, with letter accuracy and termination reported separately. Repeating the same 24 letter queries does not increase independent sample size. |
| **Cross-domain use** | Fit on Python lookups alone. Test unseen English HOP2, fresh executable dependency-bearing code, and real held-out code NLL. Compare against same-format broken-composition, shuffled teacher, and generic-KD-only. Require positive paired lower bounds on English Both and executable-code accuracy over the matched controls. For a claim of beneficial generic-code use, also require a source-clustered upper bound below zero for code NLL change versus stock. |
| **Retention and deployment** | On both code and prose preserve the historical outer limits of mean KL .02, p99 KL .15 and PPL ratio 1.05. To claim improvement **at the v2 operating point**, also compare at matched v2 KL and require the upper bound on excess NLL versus the v2 comparator below a preregistered margin, e.g. .002 nats/token. Every promoted arm must pass stock-class offline reload, zero runtime hooks, exact original slices/buffers, and bit-exact sliced rollback. [Historical retention limits](/tmp/PlatonicSwap/CURRENT_DIRECTION.md:55) |

For the gate concern itself, use a **format × computation intervention**. Cross English and Python formats with genuine two-hop dependency and a matched one-hop or irrelevant-table condition. Keep lengths, symbols, positions, and demonstration style comparable. On folded checkpoint copies, ablate the same predefined appended write columns and measure the change in answer margin or observed-token NLL, alongside the direct lane write norm. Use paired bootstrap by underlying graph/program, cluster text by real source, and correct across preregistered primary comparisons. A result where causal benefit follows the dependency across formats, disappears when that dependency is broken, and improves held-out code is evidence against a **format-trigger** explanation. A lower drift ratio alone would establish none of those things.

**My decision would be to fund the solver replay first, the NLL-guard factorial second, and an MLP-triplet transport pilot third.** The replay can distinguish a repairable numerical failure from convergence of the current objective. The factorial can answer whether generic donor supervision bought the apparent transfer. The zero-polish transport arm can answer the question the current experiments leave open: whether any identifiable donor computation survives installation before the recipient solver learns a solution of its own.
