"""Ingestion, cleaning and leak-free stratified splitting.

Run:  python src/data_pipeline.py
Output: data/processed/{train,val,test}.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "telco_churn.csv"
OUT_DIR = ROOT / "data" / "processed"

ID_COL = "customerID"
TARGET = "Churn"
SEED = 42

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC = ["SeniorCitizen"]          # already 0/1
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + BINARY_NUMERIC + CATEGORICAL


def load_and_clean(path=RAW):
    """Type fixes only. No statistics are computed here, so nothing can leak."""
    df = pd.read_csv(path)
    # 11 rows (all tenure = 0) have a blank TotalCharges -> keep as NaN.
    # The imputer fitted on the TRAIN split will fill them later.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    return df


def split(df):
    """Stratified 70 / 15 / 15 split (no date column, so no temporal split)."""
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=SEED)
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp[TARGET], random_state=SEED)
    return train, val, test


def build_preprocessor():
    """Unfitted transformer. It is fitted ONLY on the training split (in train.py)."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # unseen categories at inference -> all-zero columns, no crash
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("bin", "passthrough", BINARY_NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])


def main():
    df = load_and_clean()
    train, val, test = split(df)

    # Leakage checks: no customer appears in two splits
    ids = [set(s[ID_COL]) for s in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'split':<6}{'rows':>7}{'churn %':>10}{'missing TC':>12}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"{name:<6}{len(part):>7}{part[TARGET].mean() * 100:>10.2f}"
              f"{part['TotalCharges'].isna().sum():>12}")


if __name__ == "__main__":
    main()
