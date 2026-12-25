# Project Rules — IEEE-CIS Fraud Detection

Shared engineering standards and Deep Learning guardrails for everyone working in this repository.

---

## 1. Repository Structure (Current State)

```text
ieee-fraud-detection/
├── Member_02_Delivery/                # EDA & merge reports, summary CSVs, and PNG plots
│   └── Member_02_Final_Report.txt
├── Member_03_Preprocessing/           # Chronological split, imputation, scaling, encoding
│   ├── preprocessing.py
│   └── artifacts/                     # encoder.joblib, imputers_and_cols.joblib, scaler.joblib, splits_preprocessed.npz
├── Member_04_Sequence_Engineering/    # Per-card causal sequence builder (SEQ_LEN=5)
│   ├── sequence_eng.py                # Only canonical sequence script (do not add copies elsewhere)
│   └── artifacts/                     # sequences_lstm.npz, sequence_metadata.joblib, demo_scenarios.joblib
├── results/                           # Merged dataset (merged_train_data.csv) and EDA CSV outputs
├── tests/                             # Synthetic CPU-only smoke tests for preprocessing and sequences
├── train_transaction.csv              # Raw IEEE-CIS training transactions (READ-ONLY)
├── train_identity.csv                 # Raw IEEE-CIS training identity (READ-ONLY)
├── test_transaction.csv               # Raw IEEE-CIS test transactions (READ-ONLY)
├── test_identity.csv                  # Raw IEEE-CIS test identity (READ-ONLY)
├── sample_submission.csv              # Competition submission template (READ-ONLY)
├── PROJECT_RULES.md                   # Shared project rules (this file)
└── .agent-tasks/                      # Scoped task briefs (gitignored)
```

> **Note on planned / downstream modules:** No `requirements.txt`, `pyproject.toml`, `src/`, `app/`, or `notebooks/` directories exist yet. When downstream modeling (PyTorch LSTM / hybrid MLP+LSTM), Streamlit demo UI (consuming `demo_scenarios.joblib`), or unit tests are added, place them in dedicated directories (`src/`, `tests/`, `app/`, `notebooks/`, or new `Member_XX_*` folders) as specified in `.agent-tasks/current-task.md`.

---

## 2. Tech Stack & Commands

- **Language & Runtime:** Python 3.12 (`python`)
- **Installed / Core Libraries:**
  - Data & Preprocessing (currently in use): `numpy`, `pandas`, `scikit-learn` (`SimpleImputer`, `OrdinalEncoder`, `StandardScaler`), `joblib`
  - Deep Learning (downstream modeling): `torch` (PyTorch — LSTM / hybrid MLP+LSTM operating on `sequences_lstm.npz` with shape `[N, 5, F]`)
  - Demo UI (downstream, if added): `streamlit` (consuming `Member_04_Sequence_Engineering/artifacts/demo_scenarios.joblib`)
- **Test Runner:** `pytest -q` (pytest 9.x installed)
- **Syntax / Quick Check:** `python -m py_compile <path/to/file.py>` (no linter such as `ruff` or `flake8` is currently installed)
- **Training Hardware:** Final model training runs on an NVIDIA RTX 5090 (32 GB VRAM, Blackwell `sm_120`), which needs a PyTorch wheel built for CUDA 12.8 or newer.
- **Dependency Split:** `requirements.txt` pins preprocessing/runtime packages only and must never list `torch`. PyTorch is installed separately from `requirements-torch-cu128.txt` (training) or `requirements-torch-cpu.txt` (CPU-only machines), so CUDA wheels never clash across Windows and Linux.
- **CPU Compatibility:** Local tests and Streamlit inference must run without a GPU. Select the device at runtime, never hardcode `.cuda()`, and load checkpoints with `map_location`.
- **Version Control Note:** If the repo is not yet initialized with `git`, avoid destructive changes and verify diffs/files carefully; once initialized, use `git status` and `git diff`.

---

## 3. Deep Learning & Fraud-Detection Guardrails

1. **Imbalanced Classification Metrics Only**
   - Fraud detection is heavily imbalanced (~3.5% positive rate).
   - Optimize and evaluate using **PR-AUC (Average Precision)** and **F1-score** (plus precision/recall at tuned decision thresholds and ROC-AUC as a secondary metric).
   - **Never** optimize or report raw accuracy as the primary metric.

2. **Explicit Tensor Shape Annotations**
   - Annotate tensor and array shapes in comments at function boundaries and key transformations, e.g.:
     - `# [B, T, F]` — batch size `B`, sequence length `T` (currently `SEQ_LEN = 5`), feature count `F`
     - `# [B, F]` — tabular/current-transaction features
     - `# [B, 1]` or `# [B]` — logits / probabilities / targets
   - Keep shapes explicit to prevent silent broadcasting bugs in losses (e.g., `BCEWithLogitsLoss` comparing `[B, 1]` vs `[B]`).

3. **Strict Data Leakage Prevention**
   - Respect chronological ordering by `TransactionDT` (`Train` -> `Validation` -> `Test`, currently 70% / 15% / 15%).
   - Fit all imputers, scalers, encoders, thresholds, and any stateful sequence/aggregation statistics **exclusively on the training split**, then transform validation and test splits.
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
     - Versioned artifacts once generated (`artifacts/v2/*`); write changes to a new version folder instead
     - Model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.safetensors`)
     - Environment/secret files (`.env`, `.env.*`)
     - Existing EDA reports/plots (`Member_02_Delivery/*`)
