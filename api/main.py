"""FastAPI inference service for diabetes readmission prediction.

Endpoints:
  POST /predict      — single-record inference
  GET  /health       — liveness check
  GET  /model-info   — artifact metadata (version, algorithm, metrics)
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.models.artifacts import load_artifacts

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ── Globals loaded at startup ─────────────────────────────────────────────────
_pipeline = None
_meta: dict[str, Any] = {}


def _load_config() -> dict:
    config_path = os.environ.get("CONFIG_PATH", "configs/default.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artifacts once at startup; fail loudly if missing."""
    global _pipeline, _meta
    cfg = _load_config()
    artifacts_dir = os.environ.get("ARTIFACTS_DIR", cfg["artifacts"]["base_dir"])
    version = os.environ.get("MODEL_VERSION", None)  # None = load latest

    try:
        _pipeline, _meta = load_artifacts(artifacts_dir, version)
        logger.info(
            "Loaded model version=%s algorithm=%s n_features=%d",
            _meta.get("model_version"),
            _meta.get("algorithm"),
            _meta.get("n_features"),
        )
    except Exception as e:
        logger.error("Failed to load artifacts from %s: %s", artifacts_dir, e)
        raise RuntimeError(f"Artifact load failed: {e}") from e

    yield
    logger.info("Shutting down inference service")


app = FastAPI(
    title="Diabetes Readmission Prediction API",
    description=(
        "Binary classification: predicts whether a patient encounter will result "
        "in hospital readmission within 30 days. "
        "Trained on UCI Diabetes 130-US Hospitals 1999–2008 dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Single patient encounter feature record. All fields match training feature set."""

    race: str | None = Field(None, description="Patient race")
    gender: str | None = Field(None)
    age: str | None = Field(None, description="Age bracket, e.g. '[70-80)'")
    admission_type_id: int | None = Field(None)
    discharge_disposition_id: int | None = Field(None)
    admission_source_id: int | None = Field(None)
    time_in_hospital: int | None = Field(None, ge=1, le=14)
    num_lab_procedures: int | None = Field(None, ge=0)
    num_procedures: int | None = Field(None, ge=0)
    num_medications: int | None = Field(None, ge=0)
    number_outpatient: int | None = Field(None, ge=0)
    number_emergency: int | None = Field(None, ge=0)
    number_inpatient: int | None = Field(None, ge=0)
    number_diagnoses: int | None = Field(None, ge=0)
    max_glu_serum: str | None = Field(None)
    A1Cresult: str | None = Field(None)
    metformin: str | None = Field(None)
    insulin: str | None = Field(None)
    change: str | None = Field(None)
    diabetesMed: str | None = Field(None)
    diag_1: str | None = Field(None, description="Primary diagnosis ICD-9 code")
    diag_2: str | None = Field(None)
    diag_3: str | None = Field(None)
    medical_specialty: str | None = Field(None)
    payer_code: str | None = Field(None)
    weight: str | None = Field(None)
    repaglinide: str | None = Field(None)
    nateglinide: str | None = Field(None)
    chlorpropamide: str | None = Field(None)
    glimepiride: str | None = Field(None)
    acetohexamide: str | None = Field(None)
    glipizide: str | None = Field(None)
    glyburide: str | None = Field(None)
    tolbutamide: str | None = Field(None)
    pioglitazone: str | None = Field(None)
    rosiglitazone: str | None = Field(None)
    acarbose: str | None = Field(None)
    miglitol: str | None = Field(None)
    troglitazone: str | None = Field(None)
    tolazamide: str | None = Field(None)

    model_config = {"extra": "forbid"}  # unknown fields rejected at boundary


class PredictResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    readmitted_within_30d: bool
    readmission_probability: float = Field(ge=0.0, le=1.0)
    model_version: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Run inference for a single patient encounter record."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()

    # Build input DataFrame with columns in the order the pipeline was trained on
    feature_cols: list[str] = _meta["feature_cols"]
    input_dict = request.model_dump()

    # Reindex to training column order; missing fields become NaN (imputer handles them)
    input_df = pd.DataFrame([input_dict]).reindex(columns=feature_cols)

    prob = float(_pipeline.predict_proba(input_df)[0, 1])
    pred = bool(_pipeline.predict(input_df)[0])

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "Prediction: version=%s prob=%.4f pred=%s latency_ms=%.1f",
        _meta.get("model_version"), prob, pred, elapsed_ms,
    )

    return PredictResponse(
        readmitted_within_30d=pred,
        readmission_probability=round(prob, 4),
        model_version=_meta.get("model_version", "unknown"),
    )


@app.get("/health")
def health() -> JSONResponse:
    """Liveness check."""
    loaded = _pipeline is not None
    return JSONResponse(
        status_code=200 if loaded else 503,
        content={"status": "ok" if loaded else "unavailable", "model_loaded": loaded},
    )


@app.get("/model-info")
def model_info() -> JSONResponse:
    """Return artifact metadata: version, algorithm, feature count, training metrics."""
    if not _meta:
        raise HTTPException(status_code=503, detail="Model metadata not available")
    # Return a safe subset — omit full feature list for brevity
    return JSONResponse({
        "model_version": _meta.get("model_version"),
        "trained_at": _meta.get("trained_at"),
        "algorithm": _meta.get("algorithm"),
        "n_features": _meta.get("n_features"),
        "metrics": _meta.get("metrics"),
        "artifact_sha": _meta.get("artifact_sha", "")[:16] + "...",
    })
