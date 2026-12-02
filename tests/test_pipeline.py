"""Leakage and artifact-integrity checks."""
import json
from pathlib import Path

import pandas as pd
import pytest

from data_pipeline import FEATURES, ID_COL, TARGET, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
needs_data = pytest.mark.skipif(not (PROC / "train.csv").exists(),
                                reason="run src/data_pipeline.py first")


@needs_data
def test_no_customer_in_two_splits():
    ids = {n: set(pd.read_csv(PROC / f"{n}.csv")[ID_COL])
           for n in ("train", "val", "test")}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]


@needs_data
def test_stratification_preserves_churn_rate():
    rates = [pd.read_csv(PROC / f"{n}.csv")[TARGET].mean()
             for n in ("train", "val", "test")]
    assert max(rates) - min(rates) < 0.01


@needs_data
def test_preprocessor_fit_on_train_only_handles_unseen():
    train = pd.read_csv(PROC / "train.csv")
    prep = build_preprocessor().fit(train[FEATURES])
    row = train[FEATURES].head(1).copy()
    row["PaymentMethod"] = "Crypto"
    row["TotalCharges"] = None
    assert prep.transform(row).shape[0] == 1


def test_metadata_matches_pipeline():
    meta = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
    assert meta["features"] == FEATURES
    assert 0.0 < meta["threshold"] < 1.0
    assert 0.0 < meta["baseline_threshold"] < 1.0
