"""Tests for defensive data loading and preprocessing edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_yaml_config
from src.data.loader import (
    load_crop_dataset,
    load_fertilizer_dataset,
    normalize_fertilizer_columns,
)
from src.features.preprocessing import (
    FeatureValidationError,
    build_crop_preprocessor,
    build_fertilizer_preprocessor,
    validate_crop_dataframe,
    validate_fertilizer_dataframe,
)


def test_normalize_fertilizer_columns_fixes_typo_and_whitespace() -> None:
    df = pd.DataFrame(
        {
            "Temparature": [28],
            "Humidity ": [55],
            " Moisture ": [40],
            "Soil Type": ["Sandy"],
            "Crop Type": ["Maize"],
            "Nitrogen": [30],
            "Potassium": [5],
            "Phosphorous": [10],
        }
    )
    normalized = normalize_fertilizer_columns(df)
    assert "Temperature" in normalized.columns
    assert "Humidity" in normalized.columns
    assert "Moisture" in normalized.columns


def test_dataset_loaders_return_clean_schemas() -> None:
    crop_df = load_crop_dataset()
    assert crop_df.shape == (2200, 8)
    assert crop_df.isnull().sum().sum() == 0

    fert_df = load_fertilizer_dataset()
    assert fert_df.shape == (99, 9)
    assert "Temperature" in fert_df.columns
    assert "Humidity" in fert_df.columns
    assert fert_df.isnull().sum().sum() == 0


def test_validate_crop_dataframe_rejects_nan_inf_and_out_of_range() -> None:
    cfg = load_yaml_config()["features"]["crop"]

    valid = pd.DataFrame(
        [{"N": 90.0, "P": 42.0, "K": 43.0, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 200.0}]
    )
    out = validate_crop_dataframe(valid, cfg)
    assert list(out.columns) == cfg["numeric"]
    assert out.shape == (1, 7)

    with_nan = valid.copy()
    with_nan.loc[0, "N"] = np.nan
    with pytest.raises(FeatureValidationError, match="null or non-numeric"):
        validate_crop_dataframe(with_nan, cfg)

    with_inf = valid.copy()
    with_inf.loc[0, "rainfall"] = np.inf
    with pytest.raises(FeatureValidationError, match="non-finite"):
        validate_crop_dataframe(with_inf, cfg)

    out_of_bounds = valid.copy()
    out_of_bounds.loc[0, "ph"] = 18.0
    with pytest.raises(FeatureValidationError, match="outside valid range"):
        validate_crop_dataframe(out_of_bounds, cfg)


def test_validate_fertilizer_dataframe_canonicalizes_categories_and_rejects_unknown() -> None:
    cfg = load_yaml_config()["features"]["fertilizer"]

    valid = pd.DataFrame(
        [
            {
                "Temparature": 26,
                "Humidity ": 52,
                "Moisture": 38,
                "Soil Type": " sandy ",
                "Crop Type": "maize",
                "Nitrogen": 37,
                "Potassium": 0,
                "Phosphorous": 0,
            }
        ]
    )
    out = validate_fertilizer_dataframe(valid, cfg)
    assert out.loc[0, "Soil Type"] == "Sandy"
    assert out.loc[0, "Crop Type"] == "Maize"

    bad_soil = valid.copy()
    bad_soil.loc[0, "Soil Type"] = "Volcanic"
    with pytest.raises(FeatureValidationError, match="Invalid 'Soil Type'"):
        validate_fertilizer_dataframe(bad_soil, cfg)


def test_preprocessors_produce_finite_transformed_arrays() -> None:
    cfg = load_yaml_config()["features"]
    crop_df = load_crop_dataset().head(10)
    crop_pre = build_crop_preprocessor(cfg["crop"]["numeric"])
    Xc = crop_pre.fit_transform(crop_df[cfg["crop"]["numeric"]])
    assert Xc.shape == (10, 7)
    assert np.isfinite(Xc).all()

    fert_df = load_fertilizer_dataset().head(15)
    fert_pre = build_fertilizer_preprocessor(
        cfg["fertilizer"]["numeric"], cfg["fertilizer"]["categorical"]
    )
    Xf = fert_pre.fit_transform(
        fert_df[cfg["fertilizer"]["numeric"] + cfg["fertilizer"]["categorical"]]
    )
    assert Xf.shape[0] == 15
    assert Xf.shape[1] >= 6
    assert np.isfinite(Xf).all()
