"""Data and prediction drift checks (PSI + KS) against the training reference.

Run:  python src/drift.py
Output: reports/drift_report.csv
Compares training data with (a) the test split - should be stable - and
(b) a simulated drifted batch - should raise alerts.
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from data_pipeline import CATEGORICAL, FEATURES, NUMERIC, ROOT, SEED

PSI_WATCH, PSI_ALERT = 0.10, 0.25     # common industry rule of thumb
P_ALERT = 0.01                        # KS (numeric) / chi-square (categorical)
EPS = 1e-6


def psi_numeric(ref, cur, bins=10):
    ref, cur = ref.dropna(), cur.dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + EPS
    c = np.histogram(cur, edges)[0] / len(cur) + EPS
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur):
    cats = set(ref) | set(cur)
    r = ref.value_counts(normalize=True)
    c = cur.value_counts(normalize=True)
    return float(sum((c.get(k, 0) + EPS - r.get(k, 0) - EPS)
                     * np.log((c.get(k, 0) + EPS) / (r.get(k, 0) + EPS))
                     for k in cats))


def chi2_pvalue(ref, cur):
    """Chi-square test on category counts: catches shifts PSI can miss."""
    counts = pd.concat([ref.value_counts(), cur.value_counts()], axis=1).fillna(0)
    return float(chi2_contingency(counts.values.T)[1])


def status(psi):
    return "ALERT" if psi >= PSI_ALERT else "watch" if psi >= PSI_WATCH else "ok"


def drift_report(ref, cur, model, batch_name):
    rows = []
    for col in NUMERIC:
        psi = psi_numeric(ref[col], cur[col])
        ks_p = ks_2samp(ref[col].dropna(), cur[col].dropna()).pvalue
        rows.append({"batch": batch_name, "feature": col, "psi": psi,
                     "test": "KS", "pvalue": ks_p, "status": status(psi)})
    for col in CATEGORICAL:
        psi = psi_categorical(ref[col], cur[col])
        rows.append({"batch": batch_name, "feature": col, "psi": psi,
                     "test": "chi2", "pvalue": chi2_pvalue(ref[col], cur[col]),
                     "status": status(psi)})
    # Prediction drift: distribution of model scores
    s_ref = pd.Series(model.predict_proba(ref[FEATURES])[:, 1])
    s_cur = pd.Series(model.predict_proba(cur[FEATURES])[:, 1])
    psi = psi_numeric(s_ref, s_cur)
    rows.append({"batch": batch_name, "feature": "PREDICTED_SCORE", "psi": psi,
                 "test": "KS", "pvalue": ks_2samp(s_ref, s_cur).pvalue,
                 "status": status(psi)})
    return rows


def simulate_drift(df):
    """Plausible business shift: price rise + many new month-to-month customers."""
    rng = np.random.default_rng(SEED)
    d = df.copy()
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.20
    new = rng.random(len(d)) < 0.30                    # 30% replaced by new joiners
    d.loc[new, "tenure"] = rng.integers(0, 6, new.sum())
    d.loc[new, "Contract"] = "Month-to-month"
    d["TotalCharges"] = d["tenure"] * d["MonthlyCharges"]
    return d


def main():
    proc = ROOT / "data" / "processed"
    train = pd.read_csv(proc / "train.csv")
    test = pd.read_csv(proc / "test.csv")
    model = joblib.load(ROOT / "artifacts" / "churn_pipeline.joblib")

    rows = drift_report(train, test, model, "test split (no drift expected)")
    rows += drift_report(train, simulate_drift(test), model, "simulated drift")
    rep = pd.DataFrame(rows)
    rep["psi"] = rep["psi"].round(4)
    rep["pvalue"] = rep["pvalue"].round(4)
    # Final flag: PSI status, upgraded to "watch" if the stat test is significant
    rep.loc[(rep.status == "ok") & (rep.pvalue < P_ALERT), "status"] = "watch"
    rep.to_csv(ROOT / "reports" / "drift_report.csv", index=False)

    for batch, part in rep.groupby("batch", sort=False):
        flagged = part[part.status != "ok"]
        print(f"\n=== {batch}: max PSI {part.psi.max():.3f}, "
              f"{len(flagged)} feature(s) flagged")
        show = flagged if len(flagged) else part.nlargest(3, "psi")
        print(show.drop(columns="batch").to_string(index=False))


if __name__ == "__main__":
    main()
