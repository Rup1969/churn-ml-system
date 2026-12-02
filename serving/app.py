"""FastAPI churn scoring service.

Run:  uvicorn serving.app:app --port 8000
Docs: http://127.0.0.1:8000/docs
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import (HealthResponse, Prediction, PredictRequest,
                             PredictResponse)

ART = Path(__file__).resolve().parents[1] / "artifacts"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn-api")

state = {}   # loaded once at startup, shared by all requests


def known_categories(pipe):
    """Category values seen in training, per column (for unseen-value warnings)."""
    cat_step = pipe.named_steps["prep"].named_transformers_["cat"]
    onehot = cat_step.named_steps["onehot"]
    cols = pipe.named_steps["prep"].transformers_[2][2]
    return {c: set(v) for c, v in zip(cols, onehot.categories_)}


@asynccontextmanager
async def lifespan(app):
    # Model loading is separated from scoring: done once, not per request
    state["meta"] = json.loads((ART / "metadata.json").read_text())
    for key, file in [("primary", "churn_pipeline.joblib"),
                      ("fallback", "baseline_pipeline.joblib")]:
        try:
            state[key] = joblib.load(ART / file)
            log.info("Loaded %s model from %s", key, file)
        except Exception as exc:              # keep serving if one model fails
            state[key] = None
            log.error("Could not load %s model: %s", key, exc)
    if state.get("primary") is not None:
        state["known_cats"] = known_categories(state["primary"])
    yield
    state.clear()


app = FastAPI(title="Telco Churn Scoring API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    meta = state["meta"]
    ok = state.get("primary") is not None or state.get("fallback") is not None
    return HealthResponse(
        status="ok" if state.get("primary") is not None else
               ("degraded" if ok else "down"),
        primary_model_loaded=state.get("primary") is not None,
        fallback_model_loaded=state.get("fallback") is not None,
        model_name=meta["model_name"],
        model_version=meta["model_version"],
    )


def score(pipe, X):
    # Testing hook: SIMULATE_MODEL_FAILURE=1 makes the primary model "crash"
    if pipe is state.get("primary") and os.getenv("SIMULATE_MODEL_FAILURE") == "1":
        raise RuntimeError("simulated primary model failure")
    return pipe.predict_proba(X)[:, 1]


def row_warnings(row):
    warns = []
    if pd.isna(row["TotalCharges"]):
        warns.append("TotalCharges missing - imputed with training median")
    for col, seen in state.get("known_cats", {}).items():
        if row[col] not in seen:
            warns.append(f"unseen category {col}='{row[col]}' - ignored by encoder")
    return warns


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    meta = state["meta"]
    df = pd.DataFrame([c.model_dump() for c in req.customers])
    X = df[meta["features"]]

    # 1) primary model  2) fallback baseline  3) clear 503 error
    model_used, threshold = "primary", meta["threshold"]
    try:
        if state.get("primary") is None:
            raise RuntimeError("primary model not loaded")
        proba = score(state["primary"], X)
    except Exception as exc:
        log.warning("Primary model failed (%s); using fallback baseline", exc)
        if state.get("fallback") is None:
            raise HTTPException(status_code=503,
                                detail="No model available - try again later")
        model_used, threshold = "fallback_baseline", meta["baseline_threshold"]
        proba = score(state["fallback"], X)

    preds = [
        Prediction(
            customerID=row["customerID"],
            churn_probability=round(float(p), 4),
            churn_prediction=int(p >= threshold),
            warnings=row_warnings(row),
        )
        for (_, row), p in zip(df.iterrows(), proba)
    ]
    latency = (time.perf_counter() - start) * 1000
    log.info("scored n=%d model=%s latency_ms=%.1f", len(preds), model_used, latency)
    return PredictResponse(
        model_used=model_used, model_version=meta["model_version"],
        threshold=threshold, n_records=len(preds),
        latency_ms=round(latency, 2), predictions=preds)
