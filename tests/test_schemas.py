"""Pydantic contract tests (no model needed)."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from serving.schemas import Customer, PredictRequest

SAMPLE = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "sample_request.json")
    .read_text())["customers"][0]


def test_valid_customer_passes():
    assert Customer(**SAMPLE).customerID == SAMPLE["customerID"]


def test_missing_total_charges_allowed():
    assert Customer(**{**SAMPLE, "TotalCharges": None}).TotalCharges is None


@pytest.mark.parametrize("field,value", [
    ("tenure", -1),            # negative
    ("tenure", "abc"),         # wrong type
    ("MonthlyCharges", 1e9),   # extreme outlier
    ("SeniorCitizen", 2),      # not 0/1
    ("Contract", ""),          # empty category
])
def test_bad_values_rejected(field, value):
    with pytest.raises(ValidationError):
        Customer(**{**SAMPLE, field: value})


def test_missing_and_extra_fields_rejected():
    no_contract = {k: v for k, v in SAMPLE.items() if k != "Contract"}
    with pytest.raises(ValidationError):
        Customer(**no_contract)
    with pytest.raises(ValidationError):
        Customer(**{**SAMPLE, "unexpected": 1})


def test_empty_batch_rejected():
    with pytest.raises(ValidationError):
        PredictRequest(customers=[])
