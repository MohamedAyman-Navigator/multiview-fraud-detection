# IEEE-CIS Fraud Detection

A PyTorch model that scores card payments for fraud using the payment itself and the same card's earlier payments. The final model is an ensemble of six neural networks, with no boosted trees. It uses the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) data: 590,540 labelled transactions, of which 3.5% are fraud.

## Results

The final model reaches **PR-AUC 0.6065 and F1 0.6076 on the test split**, which was scored once, after every setting was locked.

| Metric | v2 baseline (validation only) | Model H (validation) | **Final model H (test)** |
|---|---|---|---|
| PR-AUC | 0.5306 | 0.6375 | **0.6065** |
| ROC-AUC | 0.8678 | 0.9086 | **0.8922** |
| F1 | 0.5389 | 0.6262 | **0.6076** |
| Precision | 0.6693 | 0.7146 | **0.6922** |
| Recall | 0.4510 | 0.5572 | **0.5414** |
| Accuracy | 0.9735 | 0.9772 | **0.9757** |
| Brier score (lower is better) | 0.0218 | 0.0183 | **0.0195** |
| Log loss (lower is better) | 0.0946 | 0.0795 | **0.0859** |

How to read the table:

- **v2 was never scored on the test split.** Compare v2 and H using the two validation columns. v2 averages three seeds and H averages six.
- **Model H (validation)** was trained on the train split only. **Final model H** was retrained on train plus validation, using the settings, calibration and threshold already locked on validation.
- **Validation scores are slightly optimistic**, because settings and thresholds were chosen on that split. The test column is the final result.
- **Accuracy says little here.** Approving every test payment would already score 96.5%.

The six networks average a test PR-AUC of 0.568 ± 0.010 individually.

![Test confusion matrix](exports/ai314_figures/02_test_confusion_matrix.png)

### Where it struggles

New cards are the main weakness. On the test split, PR-AUC is 0.786 for cards seen in training and 0.534 for cards that were not. New cards account for 75% of the test frauds.

The next two figures use the validation split.

![Error analysis](exports/ai314_figures/03_error_analysis.png)
![Drift analysis](exports/ai314_figures/04_drift_analysis.png)

## Data split and leakage rules

Rows are sorted by time and split in order, so the model is always tested on later payments.

| Split | Rows | Fraud |
|---|---|---|
| Train | 413,378 | 14,538 (3.52%) |
| Validation | 88,581 | 3,042 (3.43%) |
| Test | 88,581 | 3,083 (3.48%) |

- Scalers, imputers and category lists are fitted on the train split only.
- Card histories and velocity features use the current and earlier payments only, and never read `isFraud`.
- Early stopping, model choice, calibration and the threshold use validation only.

## Model H

Each network has about 1.68 million parameters and takes up to 16 payments per card. Each payment has 439 numeric and 49 categorical features.

1. **History branch:** an LSTM reads the card's payments in order, with the time gaps between them. Attention then picks out the most relevant ones.
2. **Current-payment branch:** a residual MLP reads the payment being scored. Numeric values also get periodic (PLR) embeddings.
3. **TabM heads:** 16 lightweight members share most weights inside each network, and their outputs are averaged.
4. **Ensemble:** the outputs of six networks (seeds 13–18) are averaged and calibrated with Platt scaling. A payment is flagged at a fraud probability of 21.3% or more.

The code is in [`src/hybrid/model.py`](src/hybrid/model.py).

![Loss curves](exports/ai314_figures/01_loss_curves.png)

## Reproduce

Run everything from the repository root with Python 3.12. Datasets, processed arrays and checkpoints are not stored in Git.

**1. Install.** Training was run on an NVIDIA RTX 3050 Laptop GPU with 4 GB of memory.

```powershell
pip install -r requirements-torch-cu128.txt   # CPU only: requirements-torch-cpu.txt
pip install -r requirements-dev.txt
pip install -r requirements-export.txt        # only needed for the TRACE export
python -m pytest -q tests
```

**2. Prepare the data.** Download the Kaggle CSV files, left-join `train_transaction.csv` with `train_identity.csv` on `TransactionID`, and save the result as `results/merged_train_data.csv`. Then run:

```powershell
python Member_03_Preprocessing/preprocessing.py
python Member_04_Sequence_Engineering/sequence_eng.py
```

This writes `artifacts/v3/` (about 1.27 GB). Neither script overwrites existing files.

**3. Train model H and combine the six seeds.**

```powershell
python -m src.hybrid.train --seeds 13 14 15 --batch-size 2048 --pos-weight-mode none --tabm-k 16 --plr-dim 4 --run-name v3-H
python -m src.hybrid.train --seeds 16 17 18 --batch-size 2048 --pos-weight-mode none --tabm-k 16 --plr-dim 4 --run-name v3-H-seeds16-18
python -m src.hybrid.finalize combine --run-dirs runs/v3-H runs/v3-H-seeds16-18 --out-dir runs/v3-H-6seed
```

**4. Retrain on train plus validation with the locked settings.** This took about an hour.

```powershell
python -m src.hybrid.refit --reference-run runs/v3-H-6seed --train-stop 501959 --stop-epoch 17 --run-name v3-H-final
```

**5. Score the test split.** This command runs once per model and refuses to run again.

```powershell
python -m src.hybrid.finalize test --run-dir runs/v3-H-final --confirm-test-split
```

Results can differ slightly on other hardware or library versions.

## TRACE demo

TRACE is the web dashboard that replays payments through the exported model. It is a separate application and is not part of this repository. You need the TRACE version that supports `trace-v3` bundles.

1. Export the final model:

   ```powershell
   python -m src.export_trace --run-dir runs/v3-H-final --out-dir exports/trace_v3H_final_test --split test --confirm-test-split --name "v3 H, 6-seed final"
   ```

2. Copy the five exported files (`hybrid.onnx`, `features.json`, `test.jsonl`, `windows.npz` and `verification.json`) into TRACE's `artifacts/` folder.
3. Double-click `StartModel.bat` in the TRACE folder. The first launch installs its packages, so it needs an internet connection.
4. Open `http://127.0.0.1:8000` if the browser does not open by itself. The page should show **Model · Test replay**.

The export checks that the ONNX model matches PyTorch. The dashboard replays 500 selected test payments, so its alert counts are for demonstration and are not a performance measurement. Manual entry works only in demo mode (`Start.bat`), because the model needs a card's payment history.

## Repository layout

| Path | Contents |
|---|---|
| `Member_02_Delivery/` | Data exploration report and plots |
| `Member_03_Preprocessing/` | Time-ordered split, scaling, encoding and past-only features |
| `Member_04_Sequence_Engineering/` | Card history sequences |
| `src/hybrid/` | Model, training, final retrain and test evaluation |
| `src/export_trace.py` | ONNX export for TRACE |
| `tests/` | Fast CPU tests on synthetic data |
| `exports/ai314_figures/` | Report figures |
| `PROJECT_RULES.md` | Data format, training rules and leakage rules |
