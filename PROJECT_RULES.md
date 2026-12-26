# Project Rules — IEEE-CIS Fraud Detection

Shared engineering standards and Deep Learning guardrails for everyone working in this repository.

---

## 1. Repository Structure (Current State)

```text
ieee-fraud-detection/
├── Member_02_Delivery/                # EDA & merge reports, summary CSVs, and PNG plots
│   └── Member_02_Final_Report.txt
├── Member_03_Preprocessing/           # Chronological split, imputation, scaling, encoding
│   ├── preprocessing.py               # v3: writes the flat table to artifacts/v3/
│   ├── causal_features.py             # v3: past-only velocity and amount features per entity
│   └── artifacts/                     # v1, superseded (first 100,000 rows); keep unchanged
├── Member_04_Sequence_Engineering/    # Causal sequence indices per entity (SEQ_LEN=16)
│   ├── sequence_eng.py                # v3: only canonical sequence script (do not add copies elsewhere)
│   └── artifacts/                     # v1, superseded; keep unchanged
├── artifacts/v3/                      # Current model inputs, all 590,540 rows (gitignored, see "v3 Artifact Schema")
├── artifacts/v2/                      # Superseded, kept unchanged for the v2 runs (gitignored)
├── src/hybrid/                        # PyTorch data loading, models, metrics, checkpoints and training CLI
├── runs/                              # Training outputs, one folder per run (gitignored)
├── results/                           # Merged dataset (merged_train_data.csv) and EDA CSV outputs
├── tests/                             # Synthetic CPU-only tests for preprocessing, sequences and models
├── requirements.txt                   # Pinned preprocessing/runtime packages (never torch)
├── requirements-dev.txt               # requirements.txt plus pytest
├── requirements-torch-cu128.txt       # PyTorch for GPU training
├── requirements-torch-cpu.txt         # PyTorch for CPU-only machines
├── train_transaction.csv              # Raw IEEE-CIS training transactions (READ-ONLY)
├── train_identity.csv                 # Raw IEEE-CIS training identity (READ-ONLY)
├── test_transaction.csv               # Raw IEEE-CIS test transactions (READ-ONLY)
├── test_identity.csv                  # Raw IEEE-CIS test identity (READ-ONLY)
├── sample_submission.csv              # Competition submission template (READ-ONLY)
├── PROJECT_RULES.md                   # Shared project rules (this file)
└── .agent-tasks/                      # Scoped task briefs (gitignored)
```

> **Note on planned / downstream modules:** No `pyproject.toml`, `app/`, or `notebooks/` exist yet. When the Streamlit demo UI (consuming `demo_scenarios.joblib`) or notebooks are added, place them in dedicated directories (`app/`, `notebooks/`, or new `Member_XX_*` folders) as specified in `.agent-tasks/current-task.md`.

### v3 Artifact Schema (`artifacts/v3/`, about 1.27 GB)

`N_total = 590,540` rows, sorted by `TransactionDT`, then `TransactionID`. Row `i` is the same transaction in every array.

| File | Shape | Dtype | Contents |
|---|---|---|---|
| `X_num.npy` | `[590540, 439]` | float32 | Columns 0-395: `signed_log1p`, then train-only standardization, **not clipped** (382 original and 14 causal). Columns 396-401: unscaled hour/weekday sin/cos, `amt_cents`, `amt_subcent`. Columns 402-438: 37 missing flags (0.0/1.0) |
| `X_cat.npy` | `[590540, 49]` | int32 | Category IDs, including `card1` as a categorical feature |
| `y.npy` | `[590540]` | int64 | `isFraud` target |
| `seq_idx_uid.npy`, `seq_idx_broad.npy` | `[590540, 16]` | int32 | Row numbers of the entity's last 16 transactions, oldest first, right-padded with `-1` |
| `seq_len_uid.npy`, `seq_len_broad.npy` | `[590540]` | int64 | Real steps per sequence, 1-16 |
| `uid.npy`, `broad.npy` | `[590540]` | int64 | Entity IDs. Metadata only, never direct model features |
| `transaction_dt.npy`, `card1.npy`, `transaction_id.npy` | `[590540]` | int64 | Raw values. Metadata only, never direct model features |
| `transaction_amt.npy` | `[590540]` | float64 | Raw amount. Metadata only |
| `preprocessor.joblib` | - | dict | Fitted train-only state for `preprocessing.transform` |
| `feature_schema.json` | - | JSON | Column names and order, ranges, flag definitions, cardinalities, splits |
| `sequence_metadata.json` | - | JSON | Sequence and padding conventions |
| `demo_scenarios.joblib` | - | dict | Three test-split examples for the demo UI |

| Split | Rows `[start, stop)` | Count | Fraud |
|---|---|---|---|
| train | `[0, 413378)` | 413,378 | 14,538 (3.52%) |
| val | `[413378, 501959)` | 88,581 | 3,042 (3.43%) |
| test | `[501959, 590540)` | 88,581 | 3,083 (3.48%) |

- **Read `feature_schema.json`** for names, ranges and cardinalities instead of hardcoding them.
- **Entities:** `uid` = `card1` + `addr1` + `floor(TransactionDT / 86400 - D1)`, falling back to `card1` + `card2` + `addr1` when `D1` is missing. `broad` = `card1` + `card2` + `addr1`.
- **Causal features:** for each entity, the count of past transactions, counts in the last 1 hour, 24 hours and 7 days, seconds since the previous one, and two comparisons of the amount with past amounts. They use earlier rows only and never read `isFraud`.
- **Category IDs:** 0 = padding, 1 = missing, 2 = unknown, 3 and up = categories seen at least 10 times in train. Rarer categories become unknown. `cardinality` includes the reserved IDs, so use it directly as `nn.Embedding(num_embeddings=cardinality, padding_idx=0)`.
- **Current transaction:** it sits at step `seq_len[i] - 1`, not always at the last step.
- **Never index with `-1` directly:** `X[-1]` is the last test row and would leak future data. Use `sequence_eng.gather_windows`, or mask equivalently, so padding becomes `0.0` in `X_num` and `0` in `X_cat`.
- **Regenerating:** run `preprocessing.py --out-dir <dir>`, then `sequence_eng.py --artifact-dir <dir>`. Both refuse to overwrite existing files.
- **v2:** `artifacts/v2/` has the older schema (5-step `card1` sequences, 415 numeric columns). The code that built and trained on it is at commits `12d314d` and `9cc9673`. Current code reads v3 only.

---

## 2. Tech Stack & Commands

- **Language & Runtime:** Python 3.12 (`python`)
- **Installed / Core Libraries:**
  - Data & Preprocessing (currently in use): `numpy`, `pandas`, `joblib`; `scikit-learn` for metrics and reading v1 artifacts
  - Deep Learning: `torch` (the final model is PyTorch only, with no boosted trees or tree blending; `src/hybrid/data.py` gathers `[B, 16, F]` windows from the flat `artifacts/v3/` arrays)
  - Demo UI (downstream, if added): `streamlit` (consuming `artifacts/v3/demo_scenarios.joblib`)
- **Test Runner:** `pytest -q` (pytest 9.x installed)
- **Syntax / Quick Check:** `python -m py_compile <path/to/file.py>` (no linter such as `ruff` or `flake8` is currently installed)
- **Training Hardware:** Model training runs on the local NVIDIA RTX 3050 Laptop GPU (4 GB VRAM, Windows, PyTorch 2.11.0 with CUDA 12.8). A rented RTX 5090 (32 GB VRAM, Blackwell `sm_120`, CUDA 12.8 or newer) is optional.
- **Dependency Split:** `requirements.txt` pins preprocessing/runtime packages only and must never list `torch`. PyTorch is installed separately from `requirements-torch-cu128.txt` (training) or `requirements-torch-cpu.txt` (CPU-only machines), so CUDA wheels never clash across Windows and Linux.
- **CPU Compatibility:** Local tests and Streamlit inference must run without a GPU. Select the device at runtime, never hardcode `.cuda()`, and load checkpoints with `map_location`.
- **Training Workflows:** See "Training Rules", "Local Training Workflow" and "Remote Training Workflow" below.
- **Version Control Note:** If the repo is not yet initialized with `git`, avoid destructive changes and verify diffs/files carefully; once initialized, use `git status` and `git diff`.

### Training Rules (local and remote)

- **Test split stays off:** `--evaluate-test` is off by default. Pass it only when the user explicitly asks for the final evaluation.
- **Who starts training:** the user approves each training run or sweep.
- **Fair comparisons:** use the same batch size, seeds and data for every configuration in a comparison.
- **Training entry point:** `python -m src.hybrid.train`, one non-interactive CLI that needs no prompts, browser or notebook, and exits non-zero on failure. It must support:
  - multi-seed sweeps, e.g. `--seeds 13 14 15`
  - GPU-resident data and batch gathering
  - `bfloat16` autocast and TF32
  - early stopping on validation PR-AUC, and F1 threshold tuning on validation only
  - an automatic checkpoint reload-parity check, including a CPU reload for Streamlit
- **Run output:** one compact folder per run under `runs/` (`checkpoints/`, `comparison.json`, per-seed metrics and logs), gitignored.

### Local Training Workflow (RTX 3050, 4 GB VRAM)

- **Memory limit:** keep peak VRAM (`torch.cuda.max_memory_allocated`) under about 3.2 GB, and make sure the run does not spill into Windows shared GPU memory, which is much slower. Reduce `--batch-size` first (1024, then 512).
- **Benchmark first:** measure one epoch of the heaviest configuration before starting a sweep.
- **Long runs:** run one training process at a time, in the background, with its log under `runs/`. Keep the laptop plugged in and awake.

### Remote Training Workflow (optional, Vast.ai RTX 5090)

- **Local (Windows):** all coding, CPU smoke tests and diff review.
- **Pod (Linux):** training only, run headlessly over SSH inside `tmux`. Never store personal credentials on the pod.
- **Transfer to the pod:** only the Git repo and `artifacts/v3/` (1.27 GB). Raw CSVs stay local. Verify checksums after copying.
- **Pod setup:** Python 3.12, then `requirements-torch-cu128.txt` and `requirements.txt`, installed separately. If the pod already has a working CUDA 12.8+ PyTorch, keep it and install only the missing packages. Fix code locally and transfer it again; do not edit it on the pod.
- **Results:** copy the run folder back to Windows with `scp` before destroying the pod.

---

## 3. Deep Learning & Fraud-Detection Guardrails

1. **Imbalanced Classification Metrics Only**
   - Fraud detection is heavily imbalanced (~3.5% positive rate).
   - Optimize and evaluate using **PR-AUC (Average Precision)** and **F1-score** (plus precision/recall at tuned decision thresholds and ROC-AUC as a secondary metric).
   - **Never** optimize or report raw accuracy as the primary metric.

2. **Explicit Tensor Shape Annotations**
   - Annotate tensor and array shapes in comments at function boundaries and key transformations, e.g.:
     - `# [B, T, F]` — batch size `B`, sequence length `T` (currently `SEQ_LEN = 16`), feature count `F`
     - `# [B, F]` — tabular/current-transaction features
     - `# [B, 1]` or `# [B]` — logits / probabilities / targets
   - Keep shapes explicit to prevent silent broadcasting bugs in losses (e.g., `BCEWithLogitsLoss` comparing `[B, 1]` vs `[B]`).

3. **Strict Data Leakage Prevention**
   - Respect chronological ordering by `TransactionDT` (`Train` -> `Validation` -> `Test`, currently 70% / 15% / 15%).
   - Fit all imputers, scalers, encoders, class weights, and any stateful sequence/aggregation statistics **exclusively on the training split**, then transform validation and test splits.
   - Use the **validation split only** for early stopping, model and hyperparameter selection, probability calibration, and decision-threshold tuning.
   - Keep the **test split strictly for final evaluation**. Never use test results to choose a model, seed, hyperparameter, calibration, or threshold.
   - Sequence builders must remain strictly causal (only past/current transactions up to `TransactionDT`, never future transactions).
   - Never leak `TransactionID`, `isFraud`, or future target/feature statistics into model inputs.

4. **Deterministic Seeds in Tests**
   - Every test must set deterministic seeds (`random`, `numpy`, and `torch` when PyTorch is used) so assertions are reproducible across runs.

5. **Fast, Synthetic CPU-Only Agent Tests (< 15 seconds)**
   - All local agent verification tests must run on **CPU** and finish in **under 15 seconds** using tiny synthetic tensors/DataFrames (e.g., `B=8, T=5, F=16`).
   - **Never** load full raw CSVs (`train_transaction.csv`, `merged_train_data.csv`, etc.), load large `.npz` artifacts, or run multi-epoch training inside agent verification loops.

6. **Protected Assets (Never Modify or Delete)**
   - Never modify, overwrite, or delete:
     - Raw datasets (`*.csv` in root and `results/`)
     - Precomputed preprocessing/sequence artifacts (`Member_03_Preprocessing/artifacts/*`, `Member_04_Sequence_Engineering/artifacts/*`)
     - Versioned artifacts once generated (`artifacts/v2/*`, `artifacts/v3/*`); write changes to a new version folder instead
     - Model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.safetensors`)
     - Environment/secret files (`.env`, `.env.*`)
     - Existing EDA reports/plots (`Member_02_Delivery/*`)
