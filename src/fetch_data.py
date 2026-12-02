"""Download the IBM Telco Customer Churn dataset into data/raw/."""
from pathlib import Path

import requests

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "telco_churn.csv"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"Already present: {OUT}")
        return
    resp = requests.get(URL, timeout=30)
    resp.raise_for_status()
    OUT.write_bytes(resp.content)
    print(f"Saved {OUT} ({len(resp.content):,} bytes)")


if __name__ == "__main__":
    main()
