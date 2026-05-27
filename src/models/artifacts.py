"""Artifact versioning: save and load versioned pipeline artifacts with metadata."""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

PIPELINE_FILENAME = "pipeline.pkl"
META_FILENAME = "meta.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def next_version(base_dir: str, prefix: str = "v") -> str:
    """Determine the next version string by scanning existing version directories."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    existing = [
        d for d in base.iterdir()
        if d.is_dir() and d.name.startswith(prefix)
    ]
    nums = []
    for d in existing:
        try:
            nums.append(int(d.name[len(prefix):]))
        except ValueError:
            pass
    return f"{prefix}{max(nums) + 1 if nums else 1}"


def save_artifacts(
    pipeline: Pipeline,
    base_dir: str,
    version: str,
    metrics: dict[str, float],
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    cfg: dict[str, Any],
) -> Path:
    """Serialize pipeline + metadata to a versioned directory."""
    version_dir = Path(base_dir) / version
    version_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = version_dir / PIPELINE_FILENAME
    joblib.dump(pipeline, pipeline_path)
    artifact_sha = _sha256(pipeline_path)

    meta = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": cfg.get("algorithm", "LogisticRegression"),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "model_params": cfg.get("params", {}),
        "metrics": metrics,
        "artifact_sha": artifact_sha,
    }

    meta_path = version_dir / META_FILENAME
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Artifacts saved to %s (sha256: %s...)", version_dir, artifact_sha[:12])
    return version_dir


def load_artifacts(base_dir: str, version: str | None = None) -> tuple[Pipeline, dict]:
    """Load the pipeline and metadata for a given version (or latest if unspecified)."""
    base = Path(base_dir)

    if version is None:
        # Find latest version numerically
        candidates = [d for d in base.iterdir() if d.is_dir() and d.name.startswith("v")]
        if not candidates:
            raise FileNotFoundError(f"No versioned artifacts found under {base_dir}")
        version_dir = sorted(candidates, key=lambda d: int(d.name[1:]))[-1]
    else:
        version_dir = base / version

    pipeline_path = version_dir / PIPELINE_FILENAME
    meta_path = version_dir / META_FILENAME

    if not pipeline_path.exists():
        raise FileNotFoundError(f"Pipeline artifact not found: {pipeline_path}")

    # Integrity check
    actual_sha = _sha256(pipeline_path)
    with open(meta_path) as f:
        meta = json.load(f)

    if meta.get("artifact_sha") and meta["artifact_sha"] != actual_sha:
        raise ValueError(
            f"Artifact integrity check failed for {pipeline_path}. "
            f"Expected {meta['artifact_sha'][:12]}, got {actual_sha[:12]}."
        )

    pipeline = joblib.load(pipeline_path)
    logger.info("Loaded pipeline version %s (sha256: %s...)", meta["model_version"], actual_sha[:12])
    return pipeline, meta
