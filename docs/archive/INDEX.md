# Historical & Archival Code Index

This index classifies legacy `v1.0`–`v5.1`, Pythia, and retired modules so new contributors and agents can immediately distinguish **active `v2.1` code** from **frozen or retired archival artifacts** without relocating path-sensitive files.

---

## Active `v2.1` Codebase (`Qwen3-1.7B -> Qwen3-0.6B` Deterministic Coupled GN)
- [`platonicswap/deterministic_gn.py`](../../platonicswap/deterministic_gn.py) — Config-driven deterministic coupled damped Gauss-Newton (`GGN-CG`) compiler with left-pad-safe `bos_idx`, strict `kl_matched_alpha`, `shuffled_teacher` control, and zero-hook folding.
- [`platonicswap/sealed_eval.py`](../../platonicswap/sealed_eval.py) — Frozen sealed suite generator/verifier, atomic suite-bound canonical-arm `open_seal` ledger, enforced file-clustered retention bootstrap, exact McNemar + 10k bootstrap + non-shrinking Holm-Bonferroni `compare_arms`, conservative macro-mean & per-endpoint `RAND` helpers, combined `release_verdict`, and 12-gate `verify_standalone_checkpoint`.
- [`experiments/run_hop2_gn.py`](../../experiments/run_hop2_gn.py) — Portable, self-contained CLI runner (`--mode dry-run|discovery|sealed`) with zero hardcoded scratch paths.
- [`tests/test_deterministic_gn.py`](../../tests/test_deterministic_gn.py) & [`tests/test_sealed_eval.py`](../../tests/test_sealed_eval.py) — CPU unit and negative regression test suite (`python -m unittest discover -s tests -p 'test_*.py' -v`).

---

## Frozen `v1.0` Provenance-Locked Artifacts (DO NOT MODIFY OR RELOCATE)
Verified by [`experiments/verify_audit_fixes.py`](../../experiments/verify_audit_fixes.py):
- `experiments/platonic_organ_engine.py` — Frozen `v1.0` Cap-1/Cap-2 SwiGLU concept-steering engine (`SHA-256: 22ef57c9d196e12f2cd3c9ecc79ec0813803df43d5a6009f5422904948802306`).
- `experiments/bio_ripple_sealed.py` — Frozen `v1.0` Cap-2 `BIO-RIPPLE` single-execution runner (`SHA-256: 001d296b4c278ab8b86f31363844b9d65ecc933761b12b02ec0afff9fc910fcb`).
- `results/results_cap1_channel_pushforward.json` (`SHA-256: bcf2dc70997e22c82418699535f9f7c9aa19967618978407170ee73ea047376e`).
- `results/results_bio_ripple_sealed.json` (`SHA-256: cd6c3c02a0881e04acbcdd4ea2144fc63389ebf61651395a1ac37912ee42cc23`).
- `results/socket_manifest.json` — Index of gitignored `experiments/cache/*.pt` universal sockets.

---

## Historical Library & Experiment Files (Read-Only Archive)

| Path | Classification | Notes |
| --- | --- | --- |
| `platonicswap/platonic_organ_engine.py` | Archival `v1.0.1` library | Patched copy of frozen `v1.0` engine with audit fixes `F19/F20/F21` (`verify_audit_fixes.py`). Not used by `v2.1` Qwen3 GN. |
| `platonicswap/platonic_organ_engine_v2.py` | Legacy `v2` prototype | Early `v2` SwiGLU/organ prototype; superseded by `platonicswap/deterministic_gn.py`. |
| `platonicswap/gated_side_module.py` | **Retired / Banned Foil** | Historical L23 gated sidecar comparison foil from `v1.0` Pillar 3. Sparse/trigger gating is permanently banned in `v2.1`. |
| `platonicswap/exact_math_v43.py`, `large_to_small.py`, `native_weight_translation.py` | Historical `v4`–`v5` archive | `Qwen2.5-7B -> 1.5B/SmolLM2` student-input adapter experiments (`STOP_BEFORE_G3`). |
| `platonicswap/maps.py`, `systems.py`, `dataset.py`, `extract_and_baseline.py` | Archival `v1.0` Pillar 1 | Plato's Key replication, Zero-QA Procrustes, Fisher-PLS, and 196-fact dataset helpers. |
| `experiments/pythia_v1_*.py`, `docs/PYTHIA_*.md` | Historical Pythia archive | Matched-width `pythia-160m` zero-SGD circuit transplant & `v1.1` retention repair (`SELF-GRAFT` beat cross-seed induction). |
| `experiments/v2_*.py`, `v3_*.py`, `v4_*.py`, `v5_*.py`, `docs/V*.md` | Historical `v2`–`v5.1` archive | Superseded roadmap experiments; preserved for audit traceability. |
| `docs/CIRCUIT_EXTRACTION_COUNCIL.md` | Historical design memo | Early Qwen3 RoPE/QK-norm analysis (contains legacy local paths; superseded by [`CURRENT_DIRECTION.md`](../../CURRENT_DIRECTION.md)). |
