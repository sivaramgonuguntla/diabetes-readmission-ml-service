"""Data loading and initial cleaning for the UCI Diabetes 130-US Hospitals dataset."""

import logging
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def load_raw(path: str, na_values: list[str] | None = None) -> pd.DataFrame:
    """Load raw CSV, replacing sentinel missing values."""
    na_values = na_values or ["?"]
    df = pd.read_csv(path, na_values=na_values, low_memory=False)
    logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), path)
    return df


def download_dataset(url: str, dest_path: str) -> None:
    """Download and extract the UCI dataset zip if not already present."""
    dest = Path(dest_path)
    if dest.exists():
        logger.info("Raw data already present at %s — skipping download", dest)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading dataset from %s", url)

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv") and "diabetic_data" in n]
        if not csv_names:
            raise ValueError(f"No diabetic_data CSV found in zip. Contents: {zf.namelist()}")
        with zf.open(csv_names[0]) as src, open(dest, "wb") as dst:
            dst.write(src.read())

    logger.info("Dataset saved to %s", dest)


def build_binary_target(df: pd.DataFrame, target_col: str, positive_label: str) -> pd.Series:
    """Convert multi-class readmission label to binary (positive = readmitted within 30 days)."""
    binary = (df[target_col] == positive_label).astype(int)
    pos_rate = binary.mean()
    logger.info(
        "Binary target: %d positive (%.1f%%), %d negative",
        binary.sum(), pos_rate * 100, (1 - binary).sum(),
    )
    return binary
