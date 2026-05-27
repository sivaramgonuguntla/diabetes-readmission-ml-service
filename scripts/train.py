#!/usr/bin/env python
"""Training entrypoint.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --data-path data/raw/diabetic_data.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import mlflow
import yaml
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import build_binary_target, download_dataset, load_raw
from src.features.pipeline import build_pipeline, prepare_features
from src.models.artifacts import next_version, save_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(pipeline, X_test, y_test) -> dict[str, float]:
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
    }


def main(config_path: str, data_path: str | None = None) -> None:
    cfg = load_config(config_path)

    # ── Data ──────────────────────────────────────────────────────────────────
    raw_path = data_path or cfg["data"]["raw_path"]
    if not Path(raw_path).exists():
        logger.info("Raw data not found — downloading...")
        download_dataset(cfg["data"]["url"], raw_path)

    df = load_raw(raw_path, na_values=cfg["data"]["na_values"])

    # ── Target ────────────────────────────────────────────────────────────────
    feat_cfg = cfg["features"]
    y = build_binary_target(df, feat_cfg["target"], feat_cfg["positive_label"])

    # ── Features ──────────────────────────────────────────────────────────────
    X, feature_cols = prepare_features(
        df,
        numeric_cols=feat_cfg["numeric_cols"],
        categorical_cols=feat_cfg["categorical_cols"],
        drop_cols=feat_cfg["drop_cols"],
        target_col=feat_cfg["target"],
    )

    numeric_cols = [c for c in feat_cfg["numeric_cols"] if c in feature_cols]
    categorical_cols = [c for c in feat_cfg["categorical_cols"] if c in feature_cols]

    # ── Split ─────────────────────────────────────────────────────────────────
    model_cfg = cfg["model"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=model_cfg["test_size"],
        random_state=model_cfg["random_state"],
        stratify=y,
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    # ── Build + fit pipeline ───────────────────────────────────────────────────
    pipeline = build_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        model_params={**model_cfg["params"], "random_state": model_cfg["random_state"]},
    )
    pipeline.fit(X_train, y_train)
    logger.info("Pipeline fit complete")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    metrics = evaluate(pipeline, X_test, y_test)
    logger.info("Metrics: %s", metrics)

    # ── Artifacts ─────────────────────────────────────────────────────────────
    art_cfg = cfg["artifacts"]
    version = next_version(art_cfg["base_dir"], art_cfg["version_prefix"])

    artifact_dir = save_artifacts(
        pipeline=pipeline,
        base_dir=art_cfg["base_dir"],
        version=version,
        metrics=metrics,
        feature_cols=feature_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        cfg=model_cfg,
    )

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=version):
        mlflow.log_params({
            "algorithm": model_cfg["algorithm"],
            "random_state": model_cfg["random_state"],
            "test_size": model_cfg["test_size"],
            **model_cfg["params"],
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact_dir / "meta.json"))
        mlflow.log_artifact(str(artifact_dir / "pipeline.pkl"))
        mlflow.set_tag("model_version", version)

    logger.info("Training complete. Artifacts at %s", artifact_dir)
    print(f"\n✓ Model {version} saved to {artifact_dir}")
    print(f"  ROC-AUC: {metrics['roc_auc']}  |  F1: {metrics['f1']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train diabetes readmission model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-path", default=None, help="Override raw data path from config")
    args = parser.parse_args()
    main(args.config, args.data_path)
