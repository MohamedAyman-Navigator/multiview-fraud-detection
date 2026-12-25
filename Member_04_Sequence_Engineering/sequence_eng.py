from pathlib import Path
import joblib
import numpy as np

SEQ_LEN = 5
INCLUDE_CURRENT_TX = True

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR if (CURRENT_DIR / "Member_03_Preprocessing").exists() else CURRENT_DIR.parent
M3_ARTIFACTS = BASE_DIR / "Member_03_Preprocessing" / "artifacts"
OUT_DIR = BASE_DIR / "Member_04_Sequence_Engineering" / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

splits = np.load(M3_ARTIFACTS / "splits_preprocessed.npz")
meta = joblib.load(M3_ARTIFACTS / "imputers_and_cols.joblib")
scaler = joblib.load(M3_ARTIFACTS / "scaler.joblib")

X_train, y_train = splits["X_train"], splits["y_train"]
X_val, y_val = splits["X_validation"], splits["y_validation"]
X_test, y_test = splits["X_test"], splits["y_test"]

scale_cols = meta["scale_cols"]
no_scale_cols = meta["no_scale"]
cat_cols = meta["cat_cols"]
all_cols = scale_cols + no_scale_cols + cat_cols

assert len(all_cols) == X_train.shape[1], "Column count mismatch!"

col_to_idx = {c.lower(): i for i, c in enumerate(all_cols)}
card_idx = col_to_idx["card1"]
dt_idx = col_to_idx["transactiondt"]
amt_scale_idx = scale_cols.index("TransactionAmt")

no_scale_indices = {all_cols.index(c) for c in no_scale_cols}
model_feature_indices = [i for i in range(len(all_cols)) if i not in no_scale_indices]
model_feature_names = [all_cols[i] for i in model_feature_indices]
amt_model_idx = model_feature_names.index("TransactionAmt")

for name, X_split in [("Train", X_train), ("Validation", X_val), ("Test", X_test)]:
    dts = X_split[:, dt_idx]
    assert np.all(np.diff(dts) >= 0), f"{name} is not sorted chronologically!"
    feats = X_split[:, model_feature_indices]
    assert np.isfinite(feats).all(), f"{name} contains NaN or Inf values!"
    print(f"[OK] {name}: rows={len(X_split)}, model_features={len(model_feature_indices)}")

assert X_train[-1, dt_idx] <= X_val[0, dt_idx] <= X_val[-1, dt_idx] <= X_test[0, dt_idx]
print("[OK] Temporal boundaries verified (Zero Future Leakage).")


def build_sequences(X_split, card_history, dt_history, seq_len=5, include_current=True):
    n_samples = len(X_split)
    n_features = len(model_feature_indices)

    sequences = np.zeros((n_samples, seq_len, n_features), dtype=np.float32)
    seq_dts = np.full((n_samples, seq_len), np.nan, dtype=np.float64)
    hist_lengths = np.zeros(n_samples, dtype=np.int32)

    cards = X_split[:, card_idx]
    dts = X_split[:, dt_idx]
    feats = X_split[:, model_feature_indices].astype(np.float32)

    for i in range(n_samples):
        c_id = cards[i]
        c_hist = card_history.get(c_id, [])
        t_hist = dt_history.get(c_id, [])

        if include_current:
            c_hist.append(feats[i])
            t_hist.append(dts[i])
            c_hist = c_hist[-seq_len:]
            t_hist = t_hist[-seq_len:]
            card_history[c_id] = c_hist
            dt_history[c_id] = t_hist

            L = len(c_hist)
            sequences[i, -L:, :] = c_hist
            seq_dts[i, -L:] = t_hist
            hist_lengths[i] = L
        else:
            L = len(c_hist)
            if L > 0:
                sequences[i, -L:, :] = c_hist
                seq_dts[i, -L:] = t_hist
            hist_lengths[i] = L

            c_hist.append(feats[i])
            t_hist.append(dts[i])
            card_history[c_id] = c_hist[-seq_len:]
            dt_history[c_id] = t_hist[-seq_len:]

    return sequences, seq_dts, hist_lengths, card_history, dt_history


history_feats, history_dts = {}, {}
X_train_seq, _, train_lens, history_feats, history_dts = build_sequences(
    X_train, history_feats, history_dts, SEQ_LEN, INCLUDE_CURRENT_TX
)
X_val_seq, _, val_lens, history_feats, history_dts = build_sequences(
    X_val, history_feats, history_dts, SEQ_LEN, INCLUDE_CURRENT_TX
)
X_test_seq, test_seq_dts, test_lens, history_feats, history_dts = build_sequences(
    X_test, history_feats, history_dts, SEQ_LEN, INCLUDE_CURRENT_TX
)

print("Sequences built:")
print("  X_train_seq:", X_train_seq.shape, "| full 5-step ratio:", f"{(train_lens == SEQ_LEN).mean():.1%}")
print("  X_val_seq:  ", X_val_seq.shape, "| full 5-step ratio:", f"{(val_lens == SEQ_LEN).mean():.1%}")
print("  X_test_seq: ", X_test_seq.shape, "| full 5-step ratio:", f"{(test_lens == SEQ_LEN).mean():.1%}")


def unscale_amount(scaled_vals):
    return scaled_vals * scaler.scale_[amt_scale_idx] + scaler.mean_[amt_scale_idx]


full_mask = test_lens == SEQ_LEN
test_amts_usd = unscale_amount(X_test_seq[:, :, amt_model_idx])
test_time_spans = test_seq_dts[:, -1] - test_seq_dts[:, 0]

stable_candidates = np.where(
    full_mask & (y_test == 0) & (test_time_spans > 3600) & (test_amts_usd.mean(axis=1) > 20)
)[0]
if len(stable_candidates) == 0:
    stable_candidates = np.where(full_mask & (y_test == 0))[0]
stable_idx = stable_candidates[np.argmin(test_amts_usd[stable_candidates].std(axis=1))]

rapid_candidates = np.where(full_mask & (y_test == 1) & (test_time_spans > 0))[0]
if len(rapid_candidates) == 0:
    rapid_candidates = np.where(full_mask & (test_time_spans > 0))[0]
rapid_idx = rapid_candidates[np.argmin(test_time_spans[rapid_candidates])]

spike_candidates = np.where(full_mask & (y_test == 1))[0]
if len(spike_candidates) == 0:
    spike_candidates = np.where(full_mask)[0]
prev_mean = test_amts_usd[spike_candidates, :-1].mean(axis=1)
curr_amt = test_amts_usd[spike_candidates, -1]
spike_ratio = (curr_amt - prev_mean) / (prev_mean + 1.0)
spike_idx = spike_candidates[np.argmax(spike_ratio)]


def pack_scenario(name, idx):
    dts_row = test_seq_dts[idx]
    amts_row = np.round(test_amts_usd[idx], 2).tolist()
    deltas_sec = np.round(np.diff(dts_row), 1).tolist()
    return {
        "name": name,
        "test_row_index": int(idx),
        "card1": int(X_test[idx, card_idx]),
        "isFraud_ground_truth": int(y_test[idx]),
        "amounts_usd": amts_row,
        "time_deltas_sec": deltas_sec,
        "sequence_5_steps": X_test_seq[idx],
        "past_4_steps": X_test_seq[idx, :-1, :],
        "current_tx_features": X_test_seq[idx, -1, :],
    }


demo_scenarios = {
    "stable": pack_scenario("Stable Behavior", stable_idx),
    "rapid_activity": pack_scenario("Rapid Activity", rapid_idx),
    "sudden_spike": pack_scenario("Sudden Spike", spike_idx),
}

print("\n=== Demo Scenarios Summary ===")
for key, sc in demo_scenarios.items():
    print(
        f"- {sc['name']} | card1={sc['card1']} | fraud={sc['isFraud_ground_truth']} "
        f"| amounts($)={sc['amounts_usd']} | gaps(sec)={sc['time_deltas_sec']}"
    )

np.savez_compressed(
    OUT_DIR / "sequences_lstm.npz",
    X_train_seq=X_train_seq,
    y_train=y_train,
    X_validation_seq=X_val_seq,
    y_validation=y_val,
    X_test_seq=X_test_seq,
    y_test=y_test,
)

joblib.dump(demo_scenarios, OUT_DIR / "demo_scenarios.joblib")

joblib.dump(
    {
        "seq_len": SEQ_LEN,
        "include_current_tx": INCLUDE_CURRENT_TX,
        "model_feature_indices": model_feature_indices,
        "model_feature_names": model_feature_names,
        "dropped_unscaled_cols": no_scale_cols,
        "dropped_unscaled_indices": sorted(list(no_scale_indices)),
        "card_idx_in_m3": card_idx,
        "dt_idx_in_m3": dt_idx,
    },
    OUT_DIR / "sequence_metadata.joblib",
)

print(f"\nAll Member 04 artifacts saved successfully to: {OUT_DIR}")