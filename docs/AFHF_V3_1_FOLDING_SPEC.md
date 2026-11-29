# AFHF v3.1 — Adiabatic Functional Homotopy Folding (Joint Converged Spec)

> **Authors & Sign-Off:** Co-designed and audited peer-to-peer by `fold-theorist-1` (Constructive Architect, Gemini 4 Neon XHigh) and `fold-theorist-2` (Adversarial Mathematician & Skeptic, Gemini 4 Neon XHigh) across 3 full adversarial rounds (`#4 → #8 → #9 → #10 → #11 → #12 → #13 → #14 → #15`).
> - **`fold-theorist-1` SIGN-OFF:** YES (`#14`)
> - **`fold-theorist-2` SIGN-OFF:** YES (`#15`)

---

## Executive Summary & Hard-Exclusion Compliance

**AFHF v3.1** folds a trained quiet-lane skill (`+256` SwiGLU MLP neurons and/or `+2` KV groups in `L8..L19`, `CodeKL ≈ 0.002`) back into **stock-shape `Qwen3-0.6B`** (`16Q/8KV, d_ff=3072`, `0%` parameter overhead, standalone vanilla `Qwen3ForCausalLM`, deterministic, exact `0`-bit `uint16` + XOR rollback).

- **Verified Hard Exclusions:**
  - **Zero** activation-space L2 / covariance-weighted ridge projection (`ΔD = B(A + ρΣ)^(-1)`)
  - **Zero** $\Sigma_{\text{gen}}^{-1}$ inverse-covariance weighting or L2-metric GPTQ
  - **Zero** dead-neuron eviction, magnitude pruning, or slot replacement
  - **Zero** gating, trigger switches, squelch circuits, runtime hooks, or `AdamW`
  - Respects every entry in `DEAD_ENDS.md` §1–§11 (including §5 signed `q_norm/k_norm`, §9 retired Caesar, §10 capped leverage against freak-token overfitting, §11 banned ridge/eviction).

### Why It Clears the High *A Priori* Probability Bar
Instead of one-shot per-layer linear projection (which erases heavy-tailed task outliers, hijacks unobserved rare-token base neurons, ignores the downstream Jacobian, breaks under SwiGLU nonlinearity, and rounds away in `bf16`), AFHF v3.1 keeps the trained quiet lane **temporarily attached via a scalar continuation dial $\beta \in [1, 0]$** and smoothly withdraws it while exact coupled FP32 Gauss-Newton transfers its functional behavior into a globally selected, gauge-invariant atomic subset of intact stock weights—closing with 2 steps of deterministic Sigma-Delta `bf16` lattice optimization.

---

## 1. Architecture, Atomic Intact Units & Gauge-Invariant Coordinates

Couple the frozen trained quiet lane's write slices (`down_proj[:, f0:]`, plus `o_proj[:, q0:]` iff `+2KV` is active) scaled by continuation scalar $\beta \in [1, 0]$ alongside intact stock weights $W_0 + \Delta W$ in `L8..L19`:

$$f_\ell(x; \theta, \beta) = (D_{0,\ell}+\Delta D_\ell)\Big[\mathrm{SiLU}\big((G_{0,\ell}+\Delta G_\ell)x\big)\odot\big((U_{0,\ell}+\Delta U_\ell)x\big)\Big] + \beta\, D_\ell^{\text{L}} a_\ell^{\text{L}}(x)$$

- **At $(\theta = 0, \beta = 1)$:** $M(0, 1) \equiv M_{\text{lane}}$ bit-for-bit. Every RMSNorm scale, SwiGLU knee, and downstream `BRIDGE7` softmax sits on the already-grokked trajectory, eliminating 12-layer open-loop covariate cascade.
- **Atomic intact-weight units $u$** (zero eviction; every unselected unit stays bit-identical to stock):
  - **MLP (`L8..L19`):** individual `down_proj` columns $d_{\ell,j}$, `gate_proj` rows $g_{\ell,j}$, `up_proj` rows $u_{\ell,j}$ ($\dim = 1024$). Unlocking $(G, U)$ alongside $D$ opens the $O(\varepsilon)$ bilinear selectivity channel $D_0[\mathrm{SiLU}(g_0)\odot(\Delta U x) + \mathrm{SiLU}'(g_0)\odot u_0\odot(\Delta G x)]$ instead of being trapped in $\mathrm{span}(h_0(x))$.
  - **Attention (`L8..L19`):** individual `v_proj` rows $v_{\ell,g,c}$, `o_proj` columns $o_{\ell,h,c}$ ($\dim = 1024$; zero cross-head poisoning).
  - **Attention routing (`BRIDGE7` KV groups, or full `L8..L19` iff `+2KV` lane is active):** RoPE-paired `q_proj` rows $q_{\ell,h,(c,c+64)}$ and `k_proj` rows $k_{\ell,g,(c,c+64)}$ ($c \in \{0..63\}$, $\dim = 2048$, preserving 2D RoPE pairs and differentiated through frozen signed `q_norm`/`k_norm`).
- **Per-vector dimensionless gauge-invariant coordinates:** Each individual `1024`-dim vector $c$ inside active mask $S$ is parameterized as $\tilde\theta_c := \Delta w_c / \|w_{0,c}\|_2$ (`ActiveMaskedLinear` scatters $\tilde\theta_c \|w_{0,c}\|_2$ onto $W_0$ with exact FP32 forward-AD JVP + VJP). This guarantees exact invariance under SwiGLU $(u_j, d_j) \mapsto (\alpha u_j, \alpha^{-1} d_j)$ and GQA $(v_{g,c}, o_{2g,c}, o_{2g+1,c}) \mapsto (\alpha v_{g,c}, \alpha^{-1} o_{2g,c}, \alpha^{-1} o_{2g+1,c})$ rescalings.

---

## 2. Exact Output-Space Fisher-Sqrt Trace & Global Atomic Mask Selection

At $\beta = 1$ (and optionally $\beta = 0.5$ if Falsifier #2 Jaccard $< 0.70$):

1. **Task Davidenko alignment $\tilde r_u$:** One scalar forward-AD JVP along $\beta$ on task batches + one VJP yields exact $\tilde r_c = \|w_{0,c}\|_2 (-J_{\theta_c}^\top C_{\text{task}} J_\beta)$ for every candidate vector $c$ simultaneously ($\|\tilde r_u\|_2^2 = \sum_{c\in u}\|\tilde r_c\|_2^2$).
2. **Exact per-scalar generic Fisher diagonal $\bar s_u^{\text{gen}} \ge 0$ (zero hooks, zero cross-unit / cross-token / cross-batch bias):**
   For each retention batch $b$ (valid tokens $M_b$, $n_b = |M_b|$, weight $w_b$) at $\beta = 0$ and deterministic per-token Rademacher probes $\zeta_{b,t}^{(r)} \in \{\pm 1\}^V, \xi_{b,t}^{(r)} \in \{\pm 1\}$ ($r=1..R$, $R=16$), form:
   $$u_{b,t}^{(r)} = \sqrt{\frac{\lambda w_b}{n_b}}\!\left[\sqrt{1+\alpha_{\text{tail}} e_{b,t}}\Big(\sqrt{p_{\theta,b,t}}\odot\zeta_{b,t}^{(r)} - p_{\theta,b,t}\langle\sqrt{p_{\theta,b,t}},\zeta_{b,t}^{(r)}\rangle\Big) + \xi_{b,t}^{(r)}\sqrt{\alpha_{\text{tail}}\mathbf{1}[e_{b,t}>0]}\,g_{b,t}\right]$$
   so $\mathbb{E}[u_b^{(r)} (u_b^{(r)})^\top] = C_{\text{ret},b}$ **exactly**. Stream chunk-wise through frozen `lm_head` ($O(d)$ memory), run `.backward()` per batch $b$, and read `W.grad` directly (`g_{W,c,b}^{(r)} = J_{b,c}^\top u_b^{(r)}`, capturing all causal cross-token attention paths with zero cross-unit contamination):
   $$\bar s_u^{\text{gen}} = \frac{1}{\dim(u)\,R}\sum_{r=1}^R \sum_b \sum_{c\in u} \|w_{0,c}\|_2^2\,\|g_{W,c,b}^{(r)}\|_2^2 \ge 0.$$
3. **Global knapsack ranking (exact predicted Newton reduction per scalar):**
   $$\mathrm{Score}(u) := \frac{1}{\dim(u)}\cdot\frac{\|\tilde r_u\|_2^2}{\bar s_u^{\text{gen}} + \gamma_b}.$$
   Select global parameter budget $N_{\text{active}}$ via Falsifier #4 so every active subblock satisfies the **Widrow-Bennett condition** $\mathrm{RMS}(\theta_i^* / \mathrm{ulp}_{\text{bf16}}(w_{0,i})) \ge 1.5$. If Falsifier #2 finds $\beta=1$ vs $\beta=0.5$ Jaccard $< 0.70$, use **monotonic 70/30 mask expansion** (70% at $\beta=1$, +30% residual-ranked at $\beta=0.5$, never dropping edited units).

---

## 3. Exact PSD Composite Objective

$$\mathcal{L}(\tilde\theta, \beta) = \omega_{\text{att}}\mathcal{L}_{\text{att}}(\tilde\theta,\beta) + \omega_{\text{logit}}\mathcal{L}_{\text{logit}}(\tilde\theta,\beta) + \lambda\,\mathcal{R}_{\text{tail}}(\tilde\theta, \mathbf{0}) + \mathcal{R}_{\text{unit}}(\tilde\theta) + \mathcal{R}_{\text{spec}}(\tilde\theta)$$

1. **Task Functional Divergence — Active-Support Tempered KL + Capped Causal Leverage:**
   - Fixed active support $\mathcal{S}_i$ eliminates both softmax saturation blindness ($T=1$ Fisher collapse) and `V = 151,936` background-vocab tempering swamping:
     - `BRIDGE7` full: $\{\text{bos}\}\cup\mathrm{Top}_{16}(p_{\text{lane}})\cup\mathrm{Top}_{16}(p_{\text{stock}})$; non-sink: $\mathrm{Top}_{16}(p_{\text{lane}}^{\text{ns}})\cup\mathrm{Top}_{16}(p_{\text{stock}}^{\text{ns}})$.
     - `lm_head` logits: $\mathrm{Top}_{64}(p_{\text{lane}})\cup\mathrm{Top}_{64}(p_{\text{stock}})$ ($|\mathcal{S}_i|\le 128$).
   - Tempered divergence ($T=2.5, \eta=1.0$):
     $$\mathcal{D}_i(z_{\text{lane}}\|z) = D_{\text{KL}}\!\big(p_1(z_{\text{lane}})\,\|\,p_1(z)\big) + \eta\,T^2 D_{\text{KL}}\!\big(p_{T,\mathcal{S}_i}(z_{\text{lane}})\,\|\,p_{T,\mathcal{S}_i}(z)\big)$$
     with exact PSD curvature $F(p_1) + \eta F_{\mathcal{S}_i}(p_{T,\mathcal{S}_i})$.
   - Fixed capped causal leverage weights ($\epsilon_w = 0.05, c_{\max} = 2.0$) concentrate mass onto heavy-tailed skill positions without chasing freak-token outliers (`DEAD_ENDS.md` §10):
     $$w_i = \frac{\epsilon_w + \min\!\big(D_{\text{KL}}^{\text{sym}}(p_{\text{lane},i}, p_{\text{stock},i}),\, c_{\max}\big)}{\mathrm{mean}(\cdots)}.$$
   - Defaults: $(\omega_{\text{att}}, \omega_{\text{logit}}) = (1.0, 1.0)$ on HOP2; $(0.0, 1.0)$ on general non-HOP2 quiet lanes.

2. **$\beta \equiv 0$ Tail-Amplified Retention (zero spurious anti-lane cancellation):**
   Always evaluated on the **lane-off stock-shape model $M(\tilde\theta, \mathbf{0})$** (Code + Prose + 1-Hop Guard), controlling both mean KL and `kl_p99`:
   $$\mathcal{R}_{\text{tail}}(\tilde\theta,0) = \sum_b \frac{w_b}{n_b}\sum_{t\in M_b}\!\left(d_{b,t} + \frac{\alpha_{\text{tail}}}{2}\,[d_{b,t}-\tau_{\text{kl}}]_+^2\right) \quad (\tau_{\text{kl}}=0.02,\; \alpha_{\text{tail}}=25,\; \lambda=2.0)$$
   with exact PSD chunk-streamed curvature $(1+\alpha_{\text{tail}} e_{b,t})F(p_{\theta,b,t}) + \alpha_{\text{tail}}\mathbf{1}[e_{b,t}>0]g_{b,t}g_{b,t}^\top$.

3. **$C^\infty$ Exact-PSD Unseen-Tail Safety Barriers (zero SVD, protects all unobserved base neurons):**
   - **Per-vector gauge-invariant quadratic + quartic barrier:**
     $$\mathcal{R}_{\text{unit}}(\tilde\theta) = \sum_{c\in S}\!\left[\frac{\gamma_b}{2}\|\tilde\theta_c\|_2^2 + \frac{c_{\text{rel}}\gamma_b\varepsilon_b^2}{4}\left(\frac{\|\tilde\theta_c\|_2}{\varepsilon_b}\right)^4\right]$$
     ($\gamma_b=0.05, c_{\text{rel}}=1.0, \varepsilon_{G,U,V,QK}=0.05, \varepsilon_{D,O}=0.12$; exact PSD HVP $\gamma_b v_c + \frac{c_{\text{rel}}\gamma_b}{\varepsilon_b^2}(\|\tilde\theta_c\|^2 v_c + 2\langle\tilde\theta_c,v_c\rangle\tilde\theta_c)$).
   - **Per-layer normalized Schatten-4 spectral barrier** (kills coherent rank-1 unseen-token hijack with exact $C^\infty$ PSD rotational+radial curvature, zero SVD, $K\times K$ active Gram ops):
     $$\mathcal{R}_{\text{spec}}(\tilde\theta) = \frac{\mu_4}{4}\sum_{\ell,M}\frac{\mathrm{tr}\!\big((\Delta M_\ell^\top\Delta M_\ell)^2\big)}{(\sigma_M^{\max}\|M_{0,\ell}\|_2)^4}$$
     ($\mu_4=0.005, \sigma_{G,U,V,QK}^{\max}=0.05, \sigma_{D,O}^{\max}=0.08$; exact symmetric PSD HVP $\mathcal{A}_\ell^\top[(VA^\top + AV^\top)A + (AA^\top)V]$ with chain-rule $\|w_{0,c}\|_2$ scaling on both input and output, plus post-stage assertion $\sigma_1(\Delta M_\ell)/\|M_{0,\ell}\|_2 \le 1.25\,\sigma_M^{\max}$).

---

## 4. Compute-Matched 8-Step Schedule & Stiction-Free `bf16` Lattice Closure

Total compute locked to **8 GN steps** (`max_cg_iters=24, cg_rtol=1e-2`, block-Jacobi PCG, single-pass GGN + prefix cache; apples-to-apples with `PE-HOP2-MLP-GNv2` GN8):

- **Phase I (6 continuous FP32 GN steps):** $\beta \in \{0.75, 0.50, 0.25, 0.0\}$ as `1, 1, 1, 3` steps. Zero stiction; save RN-quantized step-6 checkpoint as Phase-I ablation.
- **Phase II (2 Deterministic Sigma-Delta `bf16` Lattice Closure steps at $\beta = 0$):**
  Let $\mathcal{Q}(\theta) := \mathrm{bf16}(W_0 + \theta) - W_0$. Keep continuous FP32 accumulator $\theta^{(m)}$ (never reset fractional ULP residuals $r^{(m)} = \theta^{(m)} - \mathcal{Q}(\theta^{(m)})$). Evaluate exact $(L, g, H)$ at quantized weights $W_{\text{bf16}}^{(m)} = W_0 + \mathcal{Q}(\theta^{(m)})$, solve PCG step $s^{(m)}$, and line-search $\alpha \in \{0.125, 0.25, 0.5, 1.0, 2.0, 4.0\}$ directly on the exact quantized objective $L(W_0 + \mathcal{Q}(\theta^{(m)} + \alpha s^{(m)}))$ (including barriers on $\mathcal{Q}(\cdot)$), accepting strictly decreasing steps and logging `n_bits_flipped`, `fold_gap`, and per-subblock Widrow-Bennett ratio.

---

## 5. Verification Ladder (CPU Tests → 5 Cheap Pre-Fit GPU Falsifiers → 3-Way Controls)

1. **3 Mandatory CPU Unit Tests:**
   - Exact JVP/VJP adjoint + GGN symmetry (`rel_err < 1e-4`) with all v3.1 terms active.
   - Exact unbiasedness of per-batch `W.grad` Fisher-sqrt diagonal trace vs explicit exact GGN diagonal on toy Qwen3.
   - Strict `0`-bit `uint16` + XOR rollback, `0`-edit outside mask $S$, and Phase-II strict monotonic non-worsening vs Phase-I RN.

2. **5 Cheap Pre-Fit GPU Falsifiers (before any full compile):**
   - **F1 ($\beta=1$ Tempered Tangent Capture & Fisher-SNR Matrix):** `(a) D`, `(b) D+G+U`, `(c) D+G+U+V+O`, `(d) +BRIDGE7(Q,K)` at $N_{\text{active}} \in \{4\text{M}, 8\text{M}, 12\text{M}\}$ vs full-dense and vs the lane's own Fisher SNR. **Pre-registered GO gate:** capture $\rho_{\text{cap}} \ge 0.70$ at predicted generic KL $\le 0.01$; else compute minimal residual sub-lane rank $r^* \ll 256$ cleanly.
   - **F2 (Operating-Point & Mask Stability):** $\cos(\tilde r_{\beta=1}, -\tilde g_{\beta=0})$ + $\beta=1$ vs $\beta=0.5$ Jaccard (triggers monotonic 70/30 expansion iff $< 0.70$).
   - **F3 (Saturation & Leverage Audit):** Verify $T=1$ Fisher collapse vs $|\mathcal{S}_i|\le 128$ tempered $T=2.5$ recovery and causal-token mass fraction of $w_i$.
   - **F4 (Per-Subblock Widrow-Bennett & Sigma-Delta Micro-Test):** 2-step FP32 + 1 Phase-II step; assert per-subblock $\mathrm{RMS}(\theta_i^*/\mathrm{ulp}(w_{0,i})) \ge 1.5$, measure RN fold gap vs Phase-II reduction and `n_bits_flipped > 0`.
   - **F5 (OOD Rare-Vocab Unseen-Tail Stress Probe):** 64 deterministic contexts from rare/unseen bands of the `151,936` vocab strictly absent from `code_fit`/`prose_fit`; require `RareKL_mean <= 0.01`, `RareKL_p99 <= 0.15`.

3. **3-Way Matched Control Matrix (discovery-only, `sealed_suite_v1` CLOSED, $n \ge 512$, KL-matched per domain $\le 10\%$, offline-reloaded, 12-gate `uint16` + XOR rollback):**
   - `AFHF` ($\beta: 1 \to 0$, GN8 = 6 FP32 + 2 Phase-II)
   - `Direct-to-Stock AFHF` ($\beta \equiv 0$, identical `M_lane` teacher, objective, mask budget, Phase-II, GN8)
   - `Direct 1.7B → Stock` (`1.7B` donor teacher, same budget & Phase-II, GN8)
   - Plus `AFHF Phase-I RN` vs `Phase-II Sigma-Delta` ablation.

4. **GO Bar:** $\ge 90\%$ of lane's `Both` gain retained, paired 95% CI lower bound vs lane $> -5$ pp, held-out `CodeKL, ProseKL, RareKL <= 0.01`, `p99 <= 0.15`, `PPL <= 1.05`, `1-Hop` noninferior, `all_pass = True`.
