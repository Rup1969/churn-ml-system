# Mini Production ML System — Telco Customer Churn

MSc in Data Science and AI. ML Model Engineering · Graded Assignment-1

## Setup

Requires **Python 3.12 or newer** (pinned numpy 2.5.3 needs ≥ 3.12). Tested on Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/fetch_data.py         # downloads data/raw/telco_churn.csv
```

## Repository layout

```
data/        raw + processed splits (git-ignored, recreated by scripts)
artifacts/   serialized pipeline + metadata (joblib, json)
src/         fetch_data, data_pipeline, train, evaluate
serving/     FastAPI app, Pydantic schemas, benchmark
tests/       pytest checks
reports/     figures and tables used in the PDF report
```

## Train and evaluate

```bash
python src/data_pipeline.py      # stratified 70/15/15 split -> data/processed/
python src/train.py              # model selection on validation -> artifacts/
python src/evaluate.py           # one-time test evaluation -> reports/
```

## Serve

```bash
uvicorn serving.app:app --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" -d @examples/sample_request.json
```

Interactive docs: http://127.0.0.1:8000/docs

Fallback test (forces the primary model to fail, baseline answers):

```bash
SIMULATE_MODEL_FAILURE=1 uvicorn serving.app:app --port 8000
```

## Benchmark and drift checks

```bash
# terminal 1
uvicorn serving.app:app --port 8000 --log-level warning
# terminal 2
python serving/benchmark.py      # p50/p95/p99 latency + throughput -> reports/
python src/drift.py              # PSI / KS drift report -> reports/drift_report.csv
```

## Run with Docker (optional)

```bash
docker build -t churn-api .
docker run -d -p 8000:8000 --name churn-api churn-api
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" -d @examples/sample_request.json
docker stop churn-api && docker rm churn-api
```

The image (python:3.13-slim) contains only `serving/`, `artifacts/` and the pinned
requirements; training code, data and tests are excluded via `.dockerignore`.
Tested with Docker Desktop on Windows.

## Tests

```bash
pytest -q        # 22 tests: schemas, API, fallback, leakage, artifacts
```
