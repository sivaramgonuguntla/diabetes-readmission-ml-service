"""Feature preprocessing pipeline for diabetes readmission prediction.

The Pipeline object wraps both preprocessing and model steps so that
the exact same transformations are applied at training time and inference time —
no risk of parity mismatch.
"""

import logging
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


def build_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_params: dict[str, Any],
) -> Pipeline:
    """Build a sklearn Pipeline: ColumnTransformer → LogisticRegression.

    Saving this single pipeline object guarantees that preprocessing and
    model inference are always applied in the same order with the same fit state.
    handle_unknown='ignore' on OneHotEncoder means unseen categories at inference
    time produce all-zero columns rather than raising an error.
    StandardScaler on numeric features helps lbfgs converge reliably.
    """
    numeric_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(**model_params)),
    ])

    logger.info(
        "Built pipeline: %d numeric cols, %d categorical cols, model=%s",
        len(numeric_cols), len(categorical_cols), model_params.get("solver", "lbfgs"),
    )
    return pipeline


def prepare_features(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    drop_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Select and order feature columns, drop unwanted columns.

    Returns (feature_df, ordered_feature_cols).
    The ordered_feature_cols list is saved in meta.json and used at inference
    time to reindex the input DataFrame — preventing column order mismatches.
    """
    all_feature_cols = [
        c for c in (numeric_cols + categorical_cols)
        if c in df.columns and c != target_col and c not in drop_cols
    ]

    numeric_present = [c for c in numeric_cols if c in all_feature_cols]
    categorical_present = [c for c in categorical_cols if c in all_feature_cols]

    missing_num = set(numeric_cols) - set(numeric_present)
    missing_cat = set(categorical_cols) - set(categorical_present)
    if missing_num or missing_cat:
        logger.warning(
            "Columns declared in config but absent from data — numeric: %s, categorical: %s",
            missing_num, missing_cat,
        )

    feature_df = df[all_feature_cols].copy()
    logger.info("Feature matrix: %d rows × %d columns", len(feature_df), len(all_feature_cols))
    return feature_df, all_feature_cols
