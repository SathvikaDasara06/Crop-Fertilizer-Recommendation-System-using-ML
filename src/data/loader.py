"""Defensive dataset loading and schema normalization."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import get_settings, load_yaml_config

logger = logging.getLogger("agrosense.data")

FERTILIZER_COLUMN_ALIASES: dict[str, str] = {
    "Temparature": "Temperature",
    "Humidity ": "Humidity",
}


def normalize_fertilizer_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalize known typos in fertilizer DataFrame columns."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    cleaned = cleaned.rename(columns={"Temparature": "Temperature"})
    return cleaned


def _validate_required_columns(
    df: pd.DataFrame, required_columns: list[str], dataset_name: str
) -> None:
    if df.empty:
        raise ValueError(f"{dataset_name} dataset is empty.")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} dataset is missing required columns: {missing}. "
            f"Found columns: {df.columns.tolist()}"
        )


def load_crop_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate the crop recommendation dataset."""
    settings = get_settings()
    cfg = load_yaml_config()
    csv_path = (
        Path(path)
        if path is not None
        else settings.resolve_path(cfg["paths"]["crop_dataset"])
    )
    if not csv_path.exists():
        raise FileNotFoundError(f"Crop dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [str(col).strip() for col in df.columns]
    required = cfg["features"]["crop"]["numeric"] + [cfg["features"]["crop"]["target"]]
    _validate_required_columns(df, required, "Crop")

    df[cfg["features"]["crop"]["target"]] = (
        df[cfg["features"]["crop"]["target"]].astype(str).str.strip().str.lower()
    )
    logger.info("Loaded crop dataset: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


def load_fertilizer_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load, normalize, and validate the fertilizer recommendation dataset."""
    settings = get_settings()
    cfg = load_yaml_config()
    csv_path = (
        Path(path)
        if path is not None
        else settings.resolve_path(cfg["paths"]["fertilizer_dataset"])
    )
    if not csv_path.exists():
        raise FileNotFoundError(f"Fertilizer dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    df = normalize_fertilizer_columns(df)
    fert_cfg = cfg["features"]["fertilizer"]
    required = fert_cfg["numeric"] + fert_cfg["categorical"] + [fert_cfg["target"]]
    _validate_required_columns(df, required, "Fertilizer")

    for col in fert_cfg["categorical"] + [fert_cfg["target"]]:
        df[col] = df[col].astype(str).str.strip()

    logger.info(
        "Loaded fertilizer dataset: %d rows, %d columns", df.shape[0], df.shape[1]
    )
    return df
