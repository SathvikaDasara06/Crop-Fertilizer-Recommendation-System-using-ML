"""Defensive feature validation and scikit-learn preprocessing pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.loader import normalize_fertilizer_columns


class FeatureValidationError(ValueError):
    """Raised when incoming features fail schema, type, or range checks."""


def build_crop_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    """Build leak-free preprocessing pipeline for crop numerical features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipe, numeric_features)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_fertilizer_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Build leak-free preprocessing pipeline for fertilizer mixed features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _validate_finite_numeric(
    df: pd.DataFrame, numeric_cols: list[str], bounds: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    """Convert numeric columns safely, rejecting NaNs, Infs, and out-of-range values."""
    validated = df.copy()
    for col in numeric_cols:
        if col not in validated.columns:
            raise FeatureValidationError(f"Missing required feature column: '{col}'.")

        series = pd.to_numeric(validated[col], errors="coerce")
        if series.isna().any():
            raise FeatureValidationError(
                f"Feature '{col}' contains null or non-numeric values."
            )
        if not np.isfinite(series.to_numpy(dtype=float)).all():
            raise FeatureValidationError(
                f"Feature '{col}' contains non-finite values (Inf/-Inf)."
            )

        col_bounds = bounds.get(col)
        if col_bounds:
            min_v = float(col_bounds["min"])
            max_v = float(col_bounds["max"])
            out_of_range = (series < min_v) | (series > max_v)
            if out_of_range.any():
                bad_vals = series[out_of_range].tolist()[:3]
                raise FeatureValidationError(
                    f"Feature '{col}' values {bad_vals} are outside valid range [{min_v}, {max_v}]."
                )
        validated[col] = series.astype(float)
    return validated


def validate_crop_dataframe(
    df: pd.DataFrame, crop_cfg: dict[str, Any]
) -> pd.DataFrame:
    """Validate and order a DataFrame for crop inference."""
    if df.empty:
        raise FeatureValidationError("Input dataset contains zero rows.")
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    numeric_cols: list[str] = crop_cfg["numeric"]
    cleaned = _validate_finite_numeric(cleaned, numeric_cols, crop_cfg["bounds"])
    return cleaned[numeric_cols]


def validate_fertilizer_dataframe(
    df: pd.DataFrame, fert_cfg: dict[str, Any]
) -> pd.DataFrame:
    """Normalize, validate, and order a DataFrame for fertilizer inference."""
    if df.empty:
        raise FeatureValidationError("Input dataset contains zero rows.")
    cleaned = normalize_fertilizer_columns(df)
    numeric_cols: list[str] = fert_cfg["numeric"]
    categorical_cols: list[str] = fert_cfg["categorical"]

    cleaned = _validate_finite_numeric(cleaned, numeric_cols, fert_cfg["bounds"])

    allowed_map = {
        "Soil Type": set(fert_cfg["soil_types"]),
        "Crop Type": set(fert_cfg["crop_types"]),
    }
    for col in categorical_cols:
        if col not in cleaned.columns:
            raise FeatureValidationError(f"Missing required categorical column: '{col}'.")
        if cleaned[col].isna().any():
            raise FeatureValidationError(f"Categorical feature '{col}' contains null values.")

        cleaned[col] = cleaned[col].astype(str).str.strip()
        # Case-insensitive canonical matching for user convenience
        canonical_lookup = {item.lower(): item for item in allowed_map[col]}
        mapped: list[str] = []
        for raw_val in cleaned[col]:
            canonical = canonical_lookup.get(raw_val.lower())
            if canonical is None:
                raise FeatureValidationError(
                    f"Invalid '{col}' value '{raw_val}'. Allowed values: {sorted(allowed_map[col])}"
                )
            mapped.append(canonical)
        cleaned[col] = mapped

    return cleaned[numeric_cols + categorical_cols]
