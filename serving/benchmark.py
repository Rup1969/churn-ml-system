"""Empirical latency / throughput benchmark for the running API.

Start the API first:   uvicorn serving.app:app --port 8000
Then run:              python serving/benchmark.py
Output: reports/latency_summary.csv, reports/latency_hist.png
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8000/predict"
N_REQUESTS = 500
WARMUP = 20


def load_customers():
    df = pd.read_csv(ROOT / "data" / "processed" / "test.csv").drop(columns="Churn")
    df = df.astype(object).where(df.notna(), None)      # NaN -> JSON null
    return df.to_dict(orient="records")


def timed_post(session, customers):
    start = time.perf_counter()
    r = session.post(URL, json={"customers": customers}, timeout=30)
    r.raise_for_status()
    return (time.perf_counter() - start) * 1000          # ms, client side


def percentiles(name, lat_ms, records_per_req=1):
    lat = np.array(lat_ms)
    return {
        "scenario": name,
        "requests": len(lat),
        "records_per_request": records_per_req,
        "p50_ms": round(np.percentile(lat, 50), 2),
        "p95_ms": round(np.percentile(lat, 95), 2),
        "p99_ms": round(np.percentile(lat, 99), 2),
        "mean_ms": round(lat.mean(), 2),
        "records_per_sec": round(records_per_req * 1000 / lat.mean(), 1),
    }


def main():
    customers = load_customers()
    s = requests.Session()
    s.get(URL.replace("/predict", "/health"), timeout=5).raise_for_status()
    for i in range(WARMUP):                              # warm caches, not measured
        timed_post(s, [customers[i]])

    rows = []

    # 1) Online path: one customer per request, sequential
    single = [timed_post(s, [customers[i % len(customers)]])
              for i in range(N_REQUESTS)]
    rows.append(percentiles("single record, sequential", single))

    # 2) Under load: 4 concurrent clients, 500 requests total
    def worker(offset):
        sess = requests.Session()
        return [timed_post(sess, [customers[(offset + i) % len(customers)]])
                for i in range(N_REQUESTS // 4)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = sum(pool.map(worker, [0, 250, 500, 750]), [])
    wall = time.perf_counter() - t0
    row = percentiles("single record, 4 concurrent clients", concurrent)
    row["records_per_sec"] = round(len(concurrent) / wall, 1)   # total, all clients
    rows.append(row)

    # 3) Batch path: throughput at larger batch sizes
    for size in (100, 1000):
        batch = (customers * 2)[:size]
        lat = [timed_post(s, batch) for _ in range(30)]
        rows.append(percentiles(f"batch of {size}", lat, size))

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "latency_summary.csv", index=False)
    print(table.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(single, bins=40, color="#4C72B0")
    for q, ls in [(50, "-"), (95, "--"), (99, ":")]:
        v = np.percentile(single, q)
        ax.axvline(v, color="black", ls=ls, label=f"p{q} = {v:.1f} ms")
    ax.set_xlabel("Request latency (ms)")
    ax.set_ylabel("Requests")
    ax.set_title(f"/predict latency, single record, n={N_REQUESTS}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "latency_hist.png", dpi=150)


if __name__ == "__main__":
    main()
