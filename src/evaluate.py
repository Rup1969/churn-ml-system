"""One-time final evaluation on the held-out TEST split.

Run:  python src/evaluate.py
Output: reports/test_metrics.csv, reports/pr_curve.png,
        reports/confusion_matrix.png, reports/feature_importance.csv
Thresholds come from metadata.json (chosen on validation) - never re-tuned here.
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from data_pipeline import FEATURES, ROOT, TARGET

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ART = ROOT / "artifacts"
REP = ROOT / "reports"
MIN_PRECISION = 0.60   # for the Recall@Precision metric


def recall_at_precision(y, proba, min_p=MIN_PRECISION):
    """Highest recall achievable while precision stays >= min_p."""
    p, r, _ = precision_recall_curve(y, proba)
    ok = p >= min_p
    return float(r[ok].max()) if ok.any() else 0.0


def evaluate(name, y, proba, threshold, meta):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "model": name,
        "threshold": threshold,
        "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        f"recall@p>={MIN_PRECISION}": recall_at_precision(y, proba),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1_churn": f1_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "cost": meta["cost_fn"] * fn + meta["cost_fp"] * fp,
    }


def main():
    meta = json.loads((ART / "metadata.json").read_text())
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    X, y = test[FEATURES], test[TARGET].values

    main_pipe = joblib.load(ART / "churn_pipeline.joblib")
    base_pipe = joblib.load(ART / "baseline_pipeline.joblib")
    p_main = main_pipe.predict_proba(X)[:, 1]
    p_base = base_pipe.predict_proba(X)[:, 1]

    rows = [
        evaluate("lightgbm (" + meta["model_name"] + ")", y, p_main,
                 meta["threshold"], meta),
        evaluate("logreg baseline", y, p_base, meta["baseline_threshold"], meta),
    ]
    # Business reference policies
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    rows.append({"model": "policy: contact everyone",
                 "cost": meta["cost_fp"] * n_neg, "recall": 1.0})
    rows.append({"model": "policy: contact no one",
                 "cost": meta["cost_fn"] * n_pos, "recall": 0.0})

    table = pd.DataFrame(rows)
    table.to_csv(REP / "test_metrics.csv", index=False)
    with pd.option_context("display.float_format", "{:.3f}".format,
                           "display.width", 200):
        print(table.fillna("").to_string(index=False))

    # PR curves
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for label, proba in [("LightGBM", p_main), ("LogReg baseline", p_base)]:
        p, r, _ = precision_recall_curve(y, proba)
        ax.plot(r, p, label=f"{label} (AP={average_precision_score(y, proba):.3f})")
    ax.axhline(y.mean(), ls="--", c="grey", label=f"Random (={y.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REP / "pr_curve.png", dpi=150)

    # Confusion matrix of the production model
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, (p_main >= meta["threshold"]).astype(int),
        display_labels=["Stay", "Churn"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"LightGBM @ threshold {meta['threshold']}")
    fig.tight_layout()
    fig.savefig(REP / "confusion_matrix.png", dpi=150)

    # Top features (gain) for interpretation
    names = main_pipe.named_steps["prep"].get_feature_names_out()
    gain = main_pipe.named_steps["model"].booster_.feature_importance("gain")
    imp = (pd.DataFrame({"feature": names, "gain": gain})
           .sort_values("gain", ascending=False))
    imp["gain_share"] = (imp["gain"] / imp["gain"].sum()).round(3)
    imp.to_csv(REP / "feature_importance.csv", index=False)
    print("\nTop 8 features:\n", imp.head(8)[["feature", "gain_share"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
