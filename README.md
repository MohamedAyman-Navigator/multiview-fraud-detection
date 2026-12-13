# Multi-View Deep Learning for Real-Time Financial Fraud Detection

An end-to-end deep learning system for real-time financial fraud detection built on the **IEEE-CIS Fraud Detection** dataset using a hybrid **MLP + LSTM** architecture in **PyTorch** and an offline-ready **Streamlit** web application.

---

## Project Overview

Instead of scoring each transaction in isolation, our system combines two complementary views of customer behavior without future data leakage:
- **Current Transaction View (`MLP`):** Learns patterns from the current transaction's features.
- **Temporal History View (`LSTM`):** Models sequential behavior across a card's prior transactions (`seq_len = 5`).
- **Hybrid Fusion (`MLP + LSTM`):** Combines learned embeddings from both branches to predict fraud probability in real time.

---

## Planned Architecture & Experiments

- **Dataset:** IEEE-CIS Fraud Detection (merged transaction and identity tables), chronologically sorted by `TransactionDT` (50,000–100,000 sampled transactions) with a **70% Train / 15% Validation / 15% Test** temporal split.
- **Leakage Prevention:** Imputation, encoding, and scaling are fit strictly on the training split, with preprocessing artifacts saved for inference.
- **Ablation Study (`PyTorch` with `pos_weight`):**
  - **E1:** Standalone Baseline `MLP`
  - **E2:** Standalone Temporal `LSTM`
  - **E3:** Hybrid `MLP + LSTM`
- **Evaluation Metrics:** `PR-AUC` (primary), `Recall`, `Precision`, `F1-score`, False Positive Rate (`FPR`), and per-transaction inference time (`ms`), alongside PR Curve and Confusion Matrix visualizations.

---

## Planned Web Application (`Streamlit`)

Designed to run **offline** during defense/demo sessions:
1. **Live Transaction Stream:** Streams unseen test transactions with real-time `Approved` / `FRAUD ALERT` notifications, performance counters, and inference latency (`ms`).
2. **Interactive Manual Tester:** Lets users input transaction details and select customer history behavior patterns (stable, rapid activity, or sudden spike) to observe live model predictions.

---

## Planned Repository Structure

```text
.
├── data/               # Raw/processed datasets & saved artifacts (gitignored)
├── notebooks/          # EDA, preprocessing experiments, and Colab training runs
├── src/
│   ├── data/           # Data loading, temporal split, sequence builders
│   ├── models/         # E1 (MLP), E2 (LSTM), E3 (Hybrid) PyTorch modules
│   ├── evaluation/     # Metrics, ablation study, plots, model export
│   └── app/            # Streamlit app (Live Stream & Manual Tester)
├── reports/            # Figures, report drafts, and presentation materials
├── requirements.txt
└── README.md
```

---

## Team Roles (8 Members)

| # | Role | Owner | Focus Area |
| :- | :--- | :--- | :--- |
| 1 | **Team Leader & Hybrid Model / Evaluation Lead** | Team Leader | Repo/milestones, E3 hybrid fusion, ablation study, metrics/plots, model export |
| 2 | **Data Collection & EDA** | `[Member Name]` | IEEE-CIS loading/merging, missing values, class imbalance, EDA visuals |
| 3 | **Preprocessing & Temporal Split** | `[Member Name]` | `TransactionDT` sorting/sampling, 70/15/15 split, train-only transforms & artifacts |
| 4 | **Sequence Engineering (LSTM Prep)** | `[Member Name]` | Per-`card1` chronological sequences (`seq_len=5`), demo behavior scenarios |
| 5 | **Baseline MLP Engineer** | `[Member Name]` | PyTorch E1 baseline MLP, `pos_weight` imbalance handling, hyperparameter tuning |
| 6 | **Temporal LSTM Engineer** | `[Member Name]` | PyTorch E2 sequence LSTM, performance tuning, comparison vs. E1 |
| 7 | **Web UI — Live Stream & Integration** | `[Member Name]` | Streamlit setup, model/artifact integration, Live Transaction Stream screen |
| 8 | **Web UI — Interactive Tester & Docs** | `[Member Name]` | Interactive Manual Tester screen, offline verification, final report & slides |

---

## Status

> **In Progress — Setup Phase:** Repository initialized and roles being assigned. Code modules, trained weights, and Streamlit screens will be added across our parallel milestones.
