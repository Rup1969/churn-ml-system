"""Train baseline + LightGBM, tune threshold on VALIDATION only, export artifacts.

Run:  python src/train.py
Output: artifacts/churn_pipeline.joblib, artifacts/metadata.json
The test split is NOT touched here (see evaluate.py).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from data_pipeline import FEATURES, ID_COL, ROOT, SEED, TARGET, build_preprocessor

DATA = ROOT / "data" / "processed"
ART = ROOT / "artifacts"

# Business cost assumption (relative units, stated in the report):
#   missing a churner (FN) loses ~5x more than a wasted retention offer (FP).
COST_FN = 5.0
COST_FP = 1.0


def make_pipeline(model):
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def best_threshold(y_true, proba):
    """Threshold that minimises total business cost on the given data."""
    best_t, best_cost = 0.5, float("inf")
    for t in np.arange(0.05, 0.96, 0.01):
        pred = (proba >= t).astype(int)
        fn = ((pred == 0) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        cost = COST_FN * fn + COST_FP * fp
        if cost < best_cost:
            best_t, best_cost = float(round(t, 2)), float(cost)
    return best_t, best_cost


def main():
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_va, y_va = val[FEATURES], val[TARGET]

    candidates = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logreg_balanced": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=SEED),
    }
    # Small LightGBM grid; every option uses class weighting, not oversampling
    for leaves in (7, 15):
        for n_est in (200, 400):
            candidates[f"lgbm_l{leaves}_n{n_est}"] = LGBMClassifier(
                num_leaves=leaves, n_estimators=n_est, learning_rate=0.03,
                min_child_samples=30, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, class_weight="balanced",
                random_state=SEED, verbose=-1)

    results, fitted = [], {}
    for name, model in candidates.items():
        pipe = make_pipeline(model).fit(X_tr, y_tr)      # fit on TRAIN only
        proba = pipe.predict_proba(X_va)[:, 1]
        thr, cost = best_threshold(y_va.values, proba)
        results.append({
            "model": name,
            "val_pr_auc": round(average_precision_score(y_va, proba), 4),
            "val_roc_auc": round(roc_auc_score(y_va, proba), 4),
            "threshold": thr,
            "val_cost": cost,
        })
        fitted[name] = pipe

    table = pd.DataFrame(results).sort_values("val_pr_auc", ascending=False)
    print(table.to_string(index=False))
    ART.mkdir(exist_ok=True)
    table.to_csv(ROOT / "reports" / "model_selection_val.csv", index=False)

    # Production model = best validation PR-AUC (dummy can never win)
    best = table.iloc[0]
    joblib.dump(fitted[best["model"]], ART / "churn_pipeline.joblib")
    # Keep the baseline too, used as the fallback model when serving
    joblib.dump(fitted["logreg_balanced"], ART / "baseline_pipeline.joblib")
    baseline_thr = table.set_index("model").loc["logreg_balanced", "threshold"]

    metadata = {
        "model_name": best["model"],
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": float(best["threshold"]),
        "baseline_threshold": float(baseline_thr),
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "features": FEATURES,
        "id_column": ID_COL,
        "train_rows": int(len(train)),
        "train_churn_rate": round(float(y_tr.mean()), 4),
        "val_pr_auc": float(best["val_pr_auc"]),
        "sklearn_version": sklearn.__version__,
    }
    (ART / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved: {best['model']} (threshold {best['threshold']}) -> artifacts/")


if __name__ == "__main__":
    main()
