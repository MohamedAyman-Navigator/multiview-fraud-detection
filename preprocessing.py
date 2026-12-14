from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "results" / "merged_train_data.csv", low_memory=False)
out_dir = Path(__file__).resolve().parent / "artifacts"
out_dir.mkdir(parents=True, exist_ok=True)

df = df.sort_values("TransactionDT", ascending=True).reset_index(drop=True)
df = df.iloc[:100_000].copy()

y = df["isFraud"].to_numpy()
X = df.drop(columns=[c for c in ["isFraud", "TransactionID"] if c in df.columns])

n = len(X)
train_end = int(n * 0.70)
validation_end = int(n * 0.85)

X_train, y_train = X.iloc[:train_end].copy(), y[:train_end]
X_validation, y_validation = X.iloc[train_end:validation_end].copy(), y[train_end:validation_end]
X_test, y_test = X.iloc[validation_end:].copy(), y[validation_end:]

no_scale = [c for c in X_train.columns if c.lower() in {"transactiondt", "card1"}]
cat_cols = [c for c in X_train.select_dtypes(exclude=[np.number]).columns if c not in no_scale]
scale_cols = [c for c in X_train.select_dtypes(include=[np.number]).columns if c not in no_scale]

num_imp = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(num_imp.fit_transform(X_train[scale_cols]))
X_validation_scaled = scaler.transform(num_imp.transform(X_validation[scale_cols]))
X_test_scaled = scaler.transform(num_imp.transform(X_test[scale_cols]))

unscaled_imp = SimpleImputer(strategy="median")
X_train_unscaled = unscaled_imp.fit_transform(X_train[no_scale])
X_validation_unscaled = unscaled_imp.transform(X_validation[no_scale])
X_test_unscaled = unscaled_imp.transform(X_test[no_scale])

cat_imp = SimpleImputer(strategy="most_frequent")
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

X_train_cat = encoder.fit_transform(cat_imp.fit_transform(X_train[cat_cols].astype(str)))
X_validation_cat = encoder.transform(cat_imp.transform(X_validation[cat_cols].astype(str)))
X_test_cat = encoder.transform(cat_imp.transform(X_test[cat_cols].astype(str)))

X_train_final = np.hstack([X_train_scaled, X_train_unscaled, X_train_cat])
X_validation_final = np.hstack([X_validation_scaled, X_validation_unscaled, X_validation_cat])
X_test_final = np.hstack([X_test_scaled, X_test_unscaled, X_test_cat])

joblib.dump(scaler, out_dir / "scaler.joblib")
joblib.dump(encoder, out_dir / "encoder.joblib")
joblib.dump(
    {
        "num_imp": num_imp,
        "unscaled_imp": unscaled_imp,
        "cat_imp": cat_imp,
        "scale_cols": scale_cols,
        "no_scale": no_scale,
        "cat_cols": cat_cols,
    },
    out_dir / "imputers_and_cols.joblib",
)

np.savez_compressed(
    out_dir / "splits_preprocessed.npz",
    X_train=X_train_final,
    y_train=y_train,
    X_validation=X_validation_final,
    y_validation=y_validation,
    X_test=X_test_final,
    y_test=y_test,
)

print("Done:", X_train_final.shape, X_validation_final.shape, X_test_final.shape)