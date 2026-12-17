"""Strict Pydantic v2 request/response schemas with range and finite-value guards."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Value must be a finite number (NaN and Inf are not allowed).")
    return float(value)


SoilTypeLiteral = Literal["Black", "Clayey", "Loamy", "Red", "Sandy"]
FertCropLiteral = Literal[
    "Barley",
    "Cotton",
    "Ground Nuts",
    "Maize",
    "Millets",
    "Oil seeds",
    "Paddy",
    "Pulses",
    "Sugarcane",
    "Tobacco",
    "Wheat",
]


class CropPredictionRequest(BaseModel):
    """Input features for crop recommendation."""

    N: float = Field(..., ge=0.0, le=300.0, description="Nitrogen content in soil (kg/ha)")
    P: float = Field(..., ge=0.0, le=300.0, description="Phosphorus content in soil (kg/ha)")
    K: float = Field(..., ge=0.0, le=300.0, description="Potassium content in soil (kg/ha)")
    temperature: float = Field(..., ge=-10.0, le=60.0, description="Ambient temperature (°C)")
    humidity: float = Field(..., ge=0.0, le=100.0, description="Relative humidity (%)")
    ph: float = Field(..., ge=0.0, le=14.0, description="Soil pH level (0–14)")
    rainfall: float = Field(..., ge=0.0, le=1000.0, description="Annual/seasonal rainfall (mm)")

    @field_validator("N", "P", "K", "temperature", "humidity", "ph", "rainfall", mode="after")
    @classmethod
    def ensure_finite(cls, value: float) -> float:
        return _check_finite(value)


class FertilizerPredictionRequest(BaseModel):
    """Input features for fertilizer recommendation."""

    model_config = ConfigDict(populate_by_name=True)

    Temperature: float = Field(..., ge=-10.0, le=60.0, description="Ambient temperature (°C)")
    Humidity: float = Field(..., ge=0.0, le=100.0, description="Relative humidity (%)")
    Moisture: float = Field(..., ge=0.0, le=100.0, description="Soil moisture (%)")
    Soil_Type: SoilTypeLiteral = Field(..., alias="Soil Type", description="Soil classification")
    Crop_Type: FertCropLiteral = Field(..., alias="Crop Type", description="Target crop type")
    Nitrogen: float = Field(..., ge=0.0, le=300.0, description="Nitrogen level (kg/ha)")
    Potassium: float = Field(..., ge=0.0, le=300.0, description="Potassium level (kg/ha)")
    Phosphorous: float = Field(..., ge=0.0, le=300.0, description="Phosphorus level (kg/ha)")

    @field_validator(
        "Temperature",
        "Humidity",
        "Moisture",
        "Nitrogen",
        "Potassium",
        "Phosphorous",
        mode="after",
    )
    @classmethod
    def ensure_finite(cls, value: float) -> float:
        return _check_finite(value)

    def to_feature_dict(self) -> dict[str, float | str]:
        """Return canonical feature dictionary matching trained pipeline columns."""
        return {
            "Temperature": self.Temperature,
            "Humidity": self.Humidity,
            "Moisture": self.Moisture,
            "Soil Type": self.Soil_Type,
            "Crop Type": self.Crop_Type,
            "Nitrogen": self.Nitrogen,
            "Potassium": self.Potassium,
            "Phosphorous": self.Phosphorous,
        }


class CombinedPredictionRequest(CropPredictionRequest):
    """Unified input chaining crop prediction into fertilizer recommendation."""

    soil_type: SoilTypeLiteral = Field(..., description="Soil classification for fertilizer stage")
    moisture: float = Field(..., ge=0.0, le=100.0, description="Soil moisture (%)")
    fertilizer_crop_override: FertCropLiteral | None = Field(
        default=None,
        description="Optional override for fertilizer crop category",
    )

    @field_validator("moisture", mode="after")
    @classmethod
    def ensure_moisture_finite(cls, value: float) -> float:
        return _check_finite(value)
