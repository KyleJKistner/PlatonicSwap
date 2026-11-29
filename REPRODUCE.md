# Reproducing PlatonicSwap

This guide separates **Current `v2.1` (`Qwen3-1.7B -> Qwen3-0.6B` Deterministic Coupled GN)** reproduction commands from **Archival `v1.0`** commands.

---

## Part A — Current `v2.1` (`Qwen3-1.7B -> Qwen3-0.6B` Deterministic Coupled GN)

### 1. Clean-Checkout CPU Verification Gate (No GPU / No Model Downloads)
Run from the repository root with zero external `PYTHONPATH` or scratch dependencies:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python experiments/run_hop2_gn.py --mode dry-run
python experiments/verify_audit_fixes.py
```

Expected:
- `tests/`: all 126 CPU unit and negative regression tests pass across 6 test modules (`test_deterministic_gn.py` [11], `test_sealed_eval.py` [32], `test_phaseD_solver.py` [33], `test_phaseE2_cluster_miner.py` [15], `test_phaseF3.py` [20], `test_phaseF4.py` [15]) covering left-pad BOS sink mask, exact GGN/CG determinism, strict `kl_matched_alpha` rejection, shuffled-teacher divergence, full retention dicts in `compare_arms` & `release_verdict`, strict missing-arm/endpoint/1-hop/file-cluster rejection, conservative macro-mean & per-endpoint `RAND`, file-clustered code bootstrap, canonical-arm suite-bound `open_seal` ledger, manifest SHA validation in `load_predictions`, 12-gate offline-reloaded checkpoint + `uint16` rollback, Phase D exact JVP/VJP adjoint / GGN symmetry / NLL-guard PSD / alternating GN replay / SwiGLU+GQA identity-map transport, Phase E2 perturbation-survival & exact gradient-Gram clustering, Phase F3 non-twin tokenizer/span-KL/RULER/GSM8K checks, and Phase F4 native-slice / rollback checks.
- `run_hop2_gn.py --mode dry-run`: compiles a toy Qwen3 model on CPU, verifies 12/12 standalone checkpoint gates, reloads offline, and prints `RELEASE_PASS=True`.
- `verify_audit_fixes.py`: confirms `5/5 PASS` (4 frozen `v1.0` SHA-256 digests + `results/socket_manifest.json` + `F05/F19/F20/F21` library fixes).

### 2. Discovery & Sealed Evaluation (`Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`)
Exact snapshots used in `results/hop2_sealed_v21/` (recorded from local HF cache):
- Recipient `Qwen/Qwen3-0.6B` (`stock_state_dict_sha256 = e69c661ff20dfe982914a9b98524375d7760a8a7ce4555b73da817f3a6678d69`, HF snapshot `c1899de2`)
- Donor `Qwen/Qwen3-1.7B` (`DONOR` state_dict SHA `ba701ff6...`, HF snapshot `70d244cc`)
- Extra `Q_T = 0` WikiText-2 prose corpus passed via `--extra-qt0-jsonl` (`corpus_sha256 = 7e1fcc35f035531028e159638d0e2c7f5758685802277972351efbb249339a10`; the local WikiText-2 JSONL and frozen `sealed_suite_v1` JSON are regenerated deterministically via `platonicswap.sealed_eval.write_sealed_suite` and verified against `suite_sha256 = e02bd379a8290ab6e7304d5d7fbc26018e6fe8a7633da989231dde3412d763ce`).

```bash
# Discovery evaluation (n=256 fresh per-item demos, keeps sealed suite closed)
python experiments/run_hop2_gn.py \
  --mode discovery \
  --cal-n 64 --demo-mode varied --up-start 8 \
  --gn-steps 7 --cg-iters 10 --mu 0.3 --lam-kl 2.0 --kl-rtol 0.05 \
  --extra-qt0-jsonl <path-to-qt0_wiki_corpus.jsonl> \
  --out-dir results/hop2_disc_v21

# Sealed evaluation matching results/hop2_sealed_v21/ (suite-bound ledger in --sealed-dir)
python experiments/run_hop2_gn.py \
  --mode sealed \
  --sealed-dir <path-to-frozen-sealed_suite_v1> \
  --expected-suite-sha e02bd379a8290ab6e7304d5d7fbc26018e6fe8a7633da989231dde3412d763ce \
  --extra-qt0-jsonl <path-to-qt0_wiki_corpus.jsonl> \
  --cal-n 64 --demo-mode varied --up-start 8 \
  --gn-steps 7 --cg-iters 10 --mu 0.3 --lam-kl 2.0 --kl-rtol 0.05 \
  --out-dir results/hop2_sealed_v21
```

### 3. Phase D–F Discovery Suites (Strictly Discovery-Only — `sealed_suite_v1` Remains Closed)
Run the audited discovery suites on GPU/MPS; `sealed_suite_v1` is never opened or touched:

```bash
# Phase D solver stages (replay, retention, transport, or all)
python experiments/phaseD_solver_discovery.py --stage replay --local-only --out-dir phaseD_out
python experiments/phaseD_solver_discovery.py --stage retention --local-only --out-dir phaseD_out
python experiments/phaseD_solver_discovery.py --stage transport --local-only --out-dir phaseD_out

# Phase E Path 3 (multi-organ stacking) & Path 2 v2 (coherent-cluster grokking miner)
python experiments/phaseE_stacking.py --out-dir phaseE_stacking_out --local-only
python experiments/phaseE2_grokking_cluster_miner.py --out-dir phaseE2_out --local-only

# Phase F active comparators & non-twin 4B -> 0.6B ladder
# (Note: F1 Caesar/seam is CLOSED per DEAD_ENDS.md §9; F4 Step A ridge fold is HALTED per DEAD_ENDS.md §11)
python experiments/phaseF2_optimizer_comparator.py --local-only --out-dir phaseF2_out
python experiments/phaseF3_nontwin_4b.py --stage all --local-only --out-dir phaseF3_out
```

---

## Part B — Archival `v1.0` Reproduction (`Cap-1` Geography & `Cap-2 BIO-RIPPLE`)

### 1. Environment Setup
Original `v1.0` experiments were run on Apple Silicon (M5 Pro, 48 GB unified memory, PyTorch MPS backend, strict `float32` for `granite-3.1-2b` and organ evaluations):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

### 2. Archival CPU Verification
```bash
shasum -a 256 experiments/platonic_organ_engine.py
# Frozen v1.0 archival engine must match: 22ef57c9d196e12f2cd3c9ecc79ec0813803df43d5a6009f5422904948802306

PYTHONPATH=platonicswap:experiments python -B experiments/platonic_organ_engine.py --unit-test
PYTHONPATH=platonicswap:experiments python -B platonicswap/platonic_organ_engine.py --unit-test
PYTHONPATH=platonicswap:experiments python -B experiments/bio_ripple_sealed.py --unit-test
PYTHONPATH=platonicswap:experiments python -B experiments/pilot_graft_t3_gap_scaled.py --unit-test
PYTHONPATH=platonicswap:experiments python -B experiments/verify_audit_fixes.py
python experiments/build_repo_tables.py
```

> **Offline Tokenizer Check Caveat (Audit F25):** `experiments/bio_ripple_sealed.py` is SHA-256 locked (`001d296b…`) and skips local tokenizer checks if `experiments/hf_cache` is not yet downloaded.

### 3. Archival Model Downloads & Pillar 1–3 Scripts
```bash
mkdir -p experiments/hf_cache
huggingface-cli download Qwen/Qwen2.5-3B                 --local-dir experiments/hf_cache/qwen2.5-3b
huggingface-cli download Qwen/Qwen2.5-1.5B               --local-dir experiments/hf_cache/qwen2.5-1.5b
huggingface-cli download HuggingFaceTB/SmolLM2-1.7B      --local-dir experiments/hf_cache/smollm2-1.7b
huggingface-cli download ibm-granite/granite-3.1-2b-base --local-dir experiments/hf_cache/granite-3.1-2b
huggingface-cli download tiiuae/Falcon3-3B-Base          --local-dir experiments/hf_cache/falcon3-3b

# Pillar 2 & 3 archival Cap-1 + Cap-2 BIO-RIPPLE
PYTHONPATH=platonicswap:experiments python experiments/platonic_organ_engine.py --run-cap1 --targets smollm2,granite,falcon3,qwen1.5b
PYTHONPATH=platonicswap:experiments python experiments/bio_ripple_sealed.py --run-cap2 --targets smollm2,granite,falcon3,qwen1.5b
```

See [`docs/archive/INDEX.md`](docs/archive/INDEX.md) for the complete index of archived `v1.0`–`v5.1` and Pythia files.
