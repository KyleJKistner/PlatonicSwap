# PlatonicSwap — Active Research Charter

> **Single Source of Truth (Updated 2026-11-28).**  
> This document defines the active research objective, architecture, and verification standard. Earlier roadmaps and memos (`V2_ROADMAP.md`, `docs/V*.md`, `docs/CIRCUIT_EXTRACTION_COUNCIL.md`) are kept strictly as historical records of past experiments.

---

## 1. Objective: Big → Small Platonic Organ via All-Layer Closed-Form Transport & Interference Cancellation

Transfer a genuinely missing capability from a **larger donor model** into a **smaller recipient model** in the same lineage, compiling it into a **standalone vanilla HuggingFace checkpoint** where the recipient keeps its own behavior on everything else while executing the donor's skill cleanly end-to-end.

- **Primary Model Pair (Cached Locally):**
  - **Donor:** `Qwen/Qwen3-1.7B` (`28L`, `d = 2048`, `d_ff = 6144`, `16Q / 8KV`, `head_dim = 128`, QK-norm, RoPE, vocab `151,936`)
  - **Recipient:** `Qwen/Qwen3-0.6B` (`28L`, `d = 1024`, `d_ff = 3072`, `16Q / 8KV`, `head_dim = 128`, QK-norm, RoPE, vocab `151,936`)
  - **Scale-Up Path:** Once proven on `1.7B → 0.6B`, apply the same analytic procedure to `Qwen3-4B → Qwen3-0.6B` / `Qwen3-1.7B`.
- **Why This Pair:** Shared tokenization gives exact 1-to-1 token correspondence, matched head geometry (`16Q / 8KV / head_dim = 128 / QK-norm / RoPE / 28L`) compiles directly into stock `Qwen3DecoderLayer` weights, and the `2048 → 1024` width gap puts the real Big → Small rectangular projection problem front and center between independently initialized models.

---

## 2. Architectural Principles

1. **All-Layer Closed-Form Transport & Interference Cancellation (`W_l + ΔW_l` across `L0..L27`):**
   - Propagate systematic, closed-form, reversible weight updates `W_l + ΔW_l` across all 28 Attention and MLP layers so upstream, grafted, and downstream layers stay aligned.
   - `0.6B` remains `0.6B` on everything it already knows; the all-layer updates exist specifically so `1.7B`'s target skill receives clean upstream inputs, executes faithfully, and flows through downstream layers (`l+1..27`) all the way to `lm_head` with interference cancelled.
2. **Coupled `MLP_{l-1} → Attn_l → MLP_l` Computation:**
   - Treat upstream MLPs, Attention heads, and downstream MLPs as a coupled pipeline: `MLP_{l-1}` prepares nonlinear token features, `Attn_l` routes them via `Q/K/V` softmax, and `MLP_l` transforms the retrieved representation.
   - Verify attention routing directly at every stage by logging per-head **softmax attention-pattern fidelity** (KL, cosine, and top-1 attended-token agreement between Donor and grafted heads) on generic text and discovery task prompts.
   - Test both **shared rectangular `U_in` folding** and **direct `Q_T = 0` `W_Q' / W_K' / W_V'` projection fitting** (respecting Qwen3 `q_norm`/`k_norm` RoPE-pair geometry from [`docs/CIRCUIT_EXTRACTION_COUNCIL.md`](docs/CIRCUIT_EXTRACTION_COUNCIL.md)), and bring in upstream `MLP_{l-1}` differential features whenever `Attn_l` depends on them.
3. **Organic Generic Preservation via Differential Fusion:**
   - Preserve generic language and code behavior naturally through representation alignment, differential fusion (`recipient + [projected donor − generic-text overlap]`), and collision-free downstream transport across always-active, dense standard layers (strictly without gating or trigger switches).

---

## 3. Deliverable & Verification Standard

1. **Standalone Vanilla Checkpoint:** Reloads offline via stock `AutoModelForCausalLM.from_pretrained(..., local_files_only=True)` (`Qwen3ForCausalLM`), with the donor completely unloaded and zero runtime hooks or custom model classes.
2. **Bit-Exact Reversible Rollback:** Store the exact `ΔW_l` manifest across `L0..L27` and verify bit-exact `0.0` diff back to stock `Qwen3-0.6B` weights and logits when subtracting `ΔW_l`.
3. **Untouched Sealed-Split Proof:** On a strictly held-out, zero-retry sealed split for a capability where `Donor` succeeds and `STOCK 0.6B` fails, decisively outperform:
   - `STOCK` (`Qwen3-0.6B`),
   - **Budget- and KL-matched `RECIPIENT-SELF-GRAFT`** using the identical all-layer transport and interference-cancellation operator,
   - Disjoint **`RAND`** grafts of matching architecture and budget, and
   - **Causal ablations** (`Attn`-only, `MLP`-only, edge/order ablations) plus **contrastive negative controls**.
4. **Generic Retention:** Held-out document-disjoint Code and Prose `KL <= 0.05–0.10`, `PPL <= 1.05–1.10×`, and clean `p99` tails, confirming `0.6B` preserves its native distribution.
5. **Independent Dual Sign-Off:** Fresh read-only `PASS / PASS` verification from **Astra 6.2 Ultra** and **Fable 5.2 Max** on the offline-reloaded checkpoint.

---

## 4. Execution Hygiene

- **Compute:** Run all discovery and iteration locally on the 48 GB Apple M5 Pro (`$0` MPS); reserve Colab H100 (`0` CUs spent by default) until a local candidate clears all discovery gates and pre-GPU review.
- **Provenance Lock:** Keep the 5 locked `v1.0` SHA-256 artifacts untouched (verified via `experiments/verify_audit_fixes.py`).
