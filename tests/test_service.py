"""Tests for the diabetes readmission ML service.

Covers:
  1. Preprocessor output shape
  2. Valid /predict returns 200 with float probability in [0,1]
  3. Missing required-type field returns 422
  4. Unseen categorical value handled gracefully (no 500)
  5. /health returns 200
  6. /model-info returns version and algorithm
  7. Parity: pipeline.predict_proba via API matches direct pipeline call
  8. Determinism: two identical calls return identical results
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.pipeline import build_pipeline


# ── Fixtures ──────────────────────────────────────────────────────────────────

NUMERIC_COLS = ["time_in_hospital", "num_lab_procedures", "num_medications"]
CATEGORICAL_COLS = ["race", "gender", "age"]

SAMPLE_RECORD = {
    "race": "Caucasian",
    "gender": "Male",
    "age": "[70-80)",
    "time_in_hospital": 5,
    "num_lab_procedures": 40,
    "num_medications": 10,
    "admission_type_id": None,
    "discharge_disposition_id": None,
    "admission_source_id": None,
    "number_outpatient": None,
    "number_emergency": None,
    "number_inpatient": None,
    "number_diagnoses": None,
    "max_glu_serum": None,
    "A1Cresult": None,
    "metformin": "No",
    "insulin": "No",
    "change": "No",
    "diabetesMed": "Yes",
    "diag_1": "250",
    "diag_2": None,
    "diag_3": None,
    "medical_specialty": None,
    "payer_code": None,
    "weight": None,
    "repaglinide": "No",
    "nateglinide": "No",
    "chlorpropamide": "No",
    "glimepiride": "No",
    "acetohexamide": "No",
    "glipizide": "No",
    "glyburide": "No",
    "tolbutamide": "No",
    "pioglitazone": "No",
    "rosiglitazone": "No",
    "acarbose": "No",
    "miglitol": "No",
    "troglitazone": "No",
    "tolazamide": "No",
}


@pytest.fixture
def tiny_pipeline():
    """A pipeline trained on a tiny synthetic dataset for fast unit tests."""
    pipeline = build_pipeline(
        numeric_cols=NUMERIC_COLS,
        categorical_cols=CATEGORICAL_COLS,
        model_params={"max_iter": 100, "random_state": 42},
    )
    X = pd.DataFrame({
        "time_in_hospital": [1, 3, 5, 7, 2, 4],
        "num_lab_procedures": [10, 20, 30, 40, 15, 35],
        "num_medications": [5, 8, 10, 15, 6, 12],
        "race": ["Caucasian", "AfricanAmerican", "Caucasian", "Hispanic", "Asian", "Caucasian"],
        "gender": ["Male", "Female", "Male", "Female", "Male", "Female"],
        "age": ["[50-60)", "[60-70)", "[70-80)", "[40-50)", "[60-70)", "[70-80)"],
    })
    y = pd.Series([0, 0, 1, 0, 1, 0])
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture
def api_client(tiny_pipeline):
    """TestClient with the pipeline patched in."""
    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    meta = {
        "model_version": "v1",
        "trained_at": "2026-01-01T00:00:00+00:00",
        "algorithm": "LogisticRegression",
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "metrics": {"roc_auc": 0.75},
        "artifact_sha": "abc123",
    }
    import api.main as app_module
    app_module._pipeline = tiny_pipeline
    app_module._meta = meta

    from api.main import app
    return TestClient(app)


def _minimal_record():
    """Minimal valid request using only the fields in the tiny pipeline."""
    return {
        "time_in_hospital": 5,
        "num_lab_procedures": 40,
        "num_medications": 10,
        "race": "Caucasian",
        "gender": "Male",
        "age": "[70-80)",
    }


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestPreprocessingPipeline:
    """Test 1: Preprocessor output shape."""

    def test_output_shape(self, tiny_pipeline):
        X = pd.DataFrame({
            "time_in_hospital": [5],
            "num_lab_procedures": [40],
            "num_medications": [10],
            "race": ["Caucasian"],
            "gender": ["Male"],
            "age": ["[70-80)"],
        })
        # Preprocessor step alone
        preprocessor = tiny_pipeline.named_steps["preprocessor"]
        out = preprocessor.transform(X)
        # 3 numeric cols + encoded categorical cols
        assert out.shape[0] == 1
        assert out.shape[1] >= len(NUMERIC_COLS)

    def test_nan_inputs_do_not_crash(self, tiny_pipeline):
        """Imputer should handle NaN values gracefully."""
        X = pd.DataFrame({
            "time_in_hospital": [None],
            "num_lab_procedures": [None],
            "num_medications": [None],
            "race": [None],
            "gender": [None],
            "age": [None],
        })
        out = tiny_pipeline.predict_proba(X)
        assert out.shape == (1, 2)


class TestAPIPredict:
    """Tests 2, 3, 4."""

    def test_valid_request_returns_200(self, api_client):
        """Test 2: Valid record returns 200 with probability in [0, 1]."""
        resp = api_client.post("/predict", json=_minimal_record())
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["readmission_probability"] <= 1.0
        assert isinstance(body["readmitted_within_30d"], bool)
        assert body["model_version"] == "v1"

    def test_invalid_numeric_field_returns_422(self, api_client):
        """Test 3: Out-of-range numeric value is rejected by schema validation."""
        bad = {**_minimal_record(), "time_in_hospital": 999}  # max is 14
        resp = api_client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_extra_field_returns_422(self, api_client):
        """Test 3b: Strict schema — unknown field rejected at API boundary."""
        bad = {**_minimal_record(), "unknown_future_column": "surprise"}
        resp = api_client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_unseen_categorical_does_not_crash(self, api_client):
        """Test 4: Category not seen during training returns 200, not 500.

        handle_unknown='ignore' in OneHotEncoder means unseen categories produce
        all-zero columns rather than raising an error.
        """
        record = {**_minimal_record(), "race": "TOTALLY_UNKNOWN_RACE_XYZ"}
        resp = api_client.post("/predict", json=record)
        assert resp.status_code == 200

    def test_all_nulls_does_not_crash(self, api_client):
        """Imputer handles fully-null records without crashing."""
        null_record = {k: None for k in _minimal_record()}
        resp = api_client.post("/predict", json=null_record)
        assert resp.status_code == 200


class TestAPIHealthAndInfo:
    """Tests 5 and 6."""

    def test_health_returns_200(self, api_client):
        """Test 5."""
        resp = api_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is True

    def test_model_info_returns_version_and_algorithm(self, api_client):
        """Test 6."""
        resp = api_client.get("/model-info")
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_version"] == "v1"
        assert body["algorithm"] == "LogisticRegression"
        assert "metrics" in body


class TestParityAndDeterminism:
    """Tests 7 and 8: the highest-value ML systems tests."""

    def test_pipeline_parity(self, tiny_pipeline, api_client):
        """Test 7: Direct pipeline.predict_proba and /predict return identical probability.

        This is the core parity guarantee — same pipeline object, same result.
        """
        record = _minimal_record()

        # Direct pipeline call
        X = pd.DataFrame([record]).reindex(columns=NUMERIC_COLS + CATEGORICAL_COLS)
        direct_prob = float(tiny_pipeline.predict_proba(X)[0, 1])

        # Via API
        resp = api_client.post("/predict", json=record)
        api_prob = resp.json()["readmission_probability"]

        assert abs(direct_prob - api_prob) < 1e-4, (
            f"Parity violation: direct={direct_prob:.6f}, api={api_prob:.6f}"
        )

    def test_determinism(self, api_client):
        """Test 8: Two identical calls return identical probability."""
        record = _minimal_record()
        r1 = api_client.post("/predict", json=record).json()["readmission_probability"]
        r2 = api_client.post("/predict", json=record).json()["readmission_probability"]
        assert r1 == r2
