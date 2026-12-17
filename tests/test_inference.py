"""Tests for singleton model registry and inference output contracts."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.features.preprocessing import FeatureValidationError
from src.inference.predictor import ModelRegistry


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg.load(auto_train_if_missing=True)
    return reg


def test_crop_inference_shape_types_and_probabilities(registry: ModelRegistry) -> None:
    sample = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.9,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    res = registry.predict_crop(sample, top_k=5)
    assert res["crop_key"] == "rice"
    assert res["recommended_crop"] == "Rice"
    assert 0.0 < res["confidence"] <= 1.0
    assert len(res["top_predictions"]) == 5
    probs = [p["confidence"] for p in res["top_predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) <= 1.0001
    assert math.isclose(sum(res["feature_importances"].values()), 1.0, abs_tol=0.02)
    assert len(res["diagnostics"]) == 3


def test_fertilizer_inference_output_contract(registry: ModelRegistry) -> None:
    sample = {
        "Temperature": 26,
        "Humidity": 52,
        "Moisture": 38,
        "Soil Type": "Sandy",
        "Crop Type": "Maize",
        "Nitrogen": 37,
        "Potassium": 0,
        "Phosphorous": 0,
    }
    res = registry.predict_fertilizer(sample, top_k=5)
    assert res["recommended_fertilizer"] == "Urea"
    assert 0.0 < res["confidence"] <= 1.0
    assert len(res["top_predictions"]) == 5
    assert "46-0-0" in res["formula"]
    assert res["application_guidance"]


def test_combined_inference_chains_crop_and_fertilizer(registry: ModelRegistry) -> None:
    crop_payload = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 26.0,
        "humidity": 80.0,
        "ph": 6.5,
        "rainfall": 210.0,
    }
    res = registry.predict_combined(crop_payload, soil_type="Clayey", moisture=50.0)
    assert res["crop_recommendation"]["crop_key"] == "rice"
    assert res["mapped_fertilizer_crop_type"] == "Paddy"
    assert res["fertilizer_recommendation"]["recommended_fertilizer"]


def test_batch_prediction_handles_valid_and_invalid_modes(registry: ModelRegistry) -> None:
    df = pd.DataFrame(
        [
            {"N": 90, "P": 42, "K": 43, "temperature": 21, "humidity": 82, "ph": 6.5, "rainfall": 203},
            {"N": 40, "P": 72, "K": 77, "temperature": 17, "humidity": 17, "ph": 7.5, "rainfall": 88},
        ]
    )
    batch_res = registry.predict_batch("crop", df)
    assert batch_res["total_rows"] == 2
    assert len(batch_res["predictions"]) == 2
    assert sum(batch_res["summary"].values()) == 2

    with pytest.raises(FeatureValidationError, match="Unsupported batch mode"):
        registry.predict_batch("invalid_mode", df)
