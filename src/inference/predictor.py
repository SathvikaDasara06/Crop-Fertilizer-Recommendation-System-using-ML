"""Singleton model loader and defensive prediction service."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import get_settings, load_yaml_config
from src.features.preprocessing import (
    FeatureValidationError,
    validate_crop_dataframe,
    validate_fertilizer_dataframe,
)
from src.models.trainer import train_and_save_all

logger = logging.getLogger("agrosense.inference")

FERTILIZER_GUIDE: dict[str, dict[str, str]] = {
    "Urea": {
        "formula": "46-0-0 (High Nitrogen)",
        "summary": "Concentrated nitrogen source ideal for rapid vegetative leaf and stem growth.",
        "application": "Split-apply near active root zone and irrigate lightly to minimize volatilization.",
    },
    "DAP": {
        "formula": "18-46-0 (Diammonium Phosphate)",
        "summary": "High-phosphorus starter fertilizer supporting early root development and flowering.",
        "application": "Incorporate into soil prior to sowing or side-dress along seed furrows.",
    },
    "14-35-14": {
        "formula": "14-35-14 (NPK Complex)",
        "summary": "Phosphorus-dominant NPK blend tailored for root establishment and tuber/boll formation.",
        "application": "Apply as basal dressing at planting for phosphorus-demanding soils.",
    },
    "28-28": {
        "formula": "28-28-0 (Balanced NP)",
        "summary": "Equal nitrogen and phosphorus ratio for balanced early-to-mid crop vigor.",
        "application": "Broadcast and incorporate during land preparation or early top-dressing.",
    },
    "17-17-17": {
        "formula": "17-17-17 (Balanced NPK)",
        "summary": "All-purpose 1:1:1 nutrient blend maintaining steady N, P, and K availability.",
        "application": "Suitable as a maintenance basal dose when soil macronutrients are moderately balanced.",
    },
    "20-20": {
        "formula": "20-20-0 (Ammonium Phosphate Sulfate)",
        "summary": "Balanced nitrogen-phosphorus compound promoting steady canopy and grain fill.",
        "application": "Apply at planting or early tillering in sulfur-responsive soils.",
    },
    "10-26-26": {
        "formula": "10-26-26 (High P & K Blend)",
        "summary": "Potassium- and phosphorus-rich formula boosting fruit quality, drought resilience, and root strength.",
        "application": "Apply as basal fertilizer before flowering or tuber/fruit initiation.",
    },
}

CROP_PROFILE_NOTES: dict[str, str] = {
    "rice": "Thrives in warm humid deltas with high rainfall and slightly acidic to neutral pH.",
    "maize": "Versatile cereal requiring moderate nitrogen and well-drained loamy soils.",
    "jute": "Prefers warm monsoon humidity, alluvial soil, and steady rainfall.",
    "cotton": "Warm-season fiber crop suited to black/loamy soils with moderate moisture.",
    "coconut": "Coastal tropical perennial favoring high humidity, sandy-loam soil, and abundant rain.",
    "papaya": "Fast-growing tropical fruit requiring warm temperatures and fertile, well-drained soil.",
    "orange": "Subtropical citrus preferring moderate rainfall, balanced potassium, and mild temperatures.",
    "apple": "Temperate orchard crop requiring cooler temperatures and high phosphorus/potassium.",
    "muskmelon": "Warm-season cucurbit thriving in dry heat, sandy loam, and controlled irrigation.",
    "watermelon": "Heat-tolerant vine crop favoring low humidity and potassium-rich sandy soils.",
    "grapes": "High-potassium and high-phosphorus perennial thriving in warm, low-rainfall climates.",
    "mango": "Tropical orchard tree suited to warm temperatures and moderate seasonal rainfall.",
    "banana": "High-potassium tropical crop needing warm humidity and consistent soil moisture.",
    "pomegranate": "Drought-tolerant arid/semi-arid fruit favoring well-drained neutral soils.",
    "lentil": "Cool-season legume fixing atmospheric nitrogen in low-rainfall regions.",
    "blackgram": "Warm-season pulse crop thriving with moderate phosphorus and loamy soil.",
    "mungbean": "Short-duration legume adapted to warm climates and moderate moisture.",
    "mothbeans": "Hardy arid-zone legume suited to low rainfall and sandy soils.",
    "pigeonpeas": "Deep-rooted pulse crop tolerant of semi-arid conditions and varied soil pH.",
    "kidneybeans": "Cool-to-mild highland legume favoring phosphorus-rich soils and steady moisture.",
    "chickpea": "Rabi pulse crop preferring cool dry weather and high phosphorus/potassium.",
    "coffee": "Highland shade crop thriving in nitrogen-rich acidic soils with abundant rainfall.",
}


def _assess_crop_environment(row: dict[str, float]) -> list[dict[str, str]]:
    """Generate human-readable agronomic diagnostics from soil & weather values."""
    diagnostics: list[dict[str, str]] = []
    ph = row["ph"]
    if ph < 5.5:
        diagnostics.append({"metric": "Soil pH", "status": "Acidic", "detail": f"pH {ph:.1f} (< 5.5); lime amendment may help sensitive crops."})
    elif ph <= 7.5:
        diagnostics.append({"metric": "Soil pH", "status": "Optimal", "detail": f"pH {ph:.1f} is within the ideal 5.5–7.5 nutrient-availability window."})
    else:
        diagnostics.append({"metric": "Soil pH", "status": "Alkaline", "detail": f"pH {ph:.1f} (> 7.5); organic matter or sulfur can buffer alkalinity."})

    npk_sum = row["N"] + row["P"] + row["K"]
    if npk_sum < 90:
        diagnostics.append({"metric": "NPK Reserve", "status": "Low", "detail": f"Total NPK ({npk_sum:.0f} kg/ha) suggests nutrient-conservative legumes or fertilization."})
    elif npk_sum <= 220:
        diagnostics.append({"metric": "NPK Reserve", "status": "Balanced", "detail": f"Total NPK ({npk_sum:.0f} kg/ha) supports most cereal and cash crops."})
    else:
        diagnostics.append({"metric": "NPK Reserve", "status": "Rich", "detail": f"High total NPK ({npk_sum:.0f} kg/ha) supports nutrient-intensive fruit or fiber crops."})

    rain = row["rainfall"]
    if rain < 65:
        diagnostics.append({"metric": "Moisture Regime", "status": "Arid / Low Rain", "detail": f"{rain:.0f} mm rainfall favors drought-tolerant pulses or melons."})
    elif rain <= 150:
        diagnostics.append({"metric": "Moisture Regime", "status": "Moderate", "detail": f"{rain:.0f} mm rainfall matches medium-water field crops."})
    else:
        diagnostics.append({"metric": "Moisture Regime", "status": "High Rainfall", "detail": f"{rain:.0f} mm rainfall suits paddy, jute, coconut, or coffee."})
    return diagnostics


class ModelRegistry:
    """Thread-safe singleton holding loaded scikit-learn pipelines and metadata."""

    def __init__(self) -> None:
        self.crop_pipeline: Any = None
        self.fertilizer_pipeline: Any = None
        self.metadata: dict[str, Any] = {}
        self.loaded: bool = False

    def load(self, auto_train_if_missing: bool = True) -> None:
        """Load trained pipelines and metadata once at application startup."""
        settings = get_settings()
        crop_path = settings.resolve_path(settings.crop_model_path)
        fert_path = settings.resolve_path(settings.fertilizer_model_path)
        meta_path = settings.resolve_path(settings.metadata_path)

        if not (crop_path.exists() and fert_path.exists() and meta_path.exists()):
            if not auto_train_if_missing:
                raise FileNotFoundError(
                    "Model artifacts not found. Run `python -m src.models.trainer` first."
                )
            logger.warning("Model artifacts missing; running training pipeline now...")
            train_and_save_all()

        self.crop_pipeline = joblib.load(crop_path)
        self.fertilizer_pipeline = joblib.load(fert_path)
        with meta_path.open("r", encoding="utf-8") as handle:
            self.metadata = json.load(handle)
        self.loaded = True
        logger.info(
            "Loaded ML pipelines into memory (crop=%s, fertilizer=%s)",
            self.metadata.get("crop", {}).get("selected_model"),
            self.metadata.get("fertilizer", {}).get("selected_model"),
        )

    def _ensure_loaded(self) -> None:
        if not self.loaded or self.crop_pipeline is None or self.fertilizer_pipeline is None:
            raise RuntimeError("ModelRegistry is not initialized. Call load() at startup.")

    @staticmethod
    def _top_k_probs(
        pipeline: Any, X: pd.DataFrame, top_k: int
    ) -> list[list[dict[str, Any]]]:
        classes = [str(c) for c in pipeline.classes_]
        if hasattr(pipeline, "predict_proba"):
            probas = np.asarray(pipeline.predict_proba(X), dtype=float)
        else:
            preds = pipeline.predict(X)
            probas = np.zeros((len(preds), len(classes)), dtype=float)
            for idx, pred in enumerate(preds):
                probas[idx, classes.index(str(pred))] = 1.0

        results: list[list[dict[str, Any]]] = []
        for row_probs in probas:
            ranked_indices = np.argsort(row_probs)[::-1][:top_k]
            results.append(
                [
                    {
                        "label": classes[i],
                        "confidence": round(float(row_probs[i]), 4),
                    }
                    for i in ranked_indices
                ]
            )
        return results

    def predict_crop(self, payload: dict[str, Any], top_k: int | None = None) -> dict[str, Any]:
        """Run single-record crop recommendation with top-K probabilities and diagnostics."""
        self._ensure_loaded()
        cfg = load_yaml_config()
        k = top_k or int(cfg["training"]["top_k_predictions"])
        df = validate_crop_dataframe(pd.DataFrame([payload]), cfg["features"]["crop"])

        top_candidates = self._top_k_probs(self.crop_pipeline, df, top_k=k)[0]
        best = top_candidates[0]
        raw_label = best["label"]
        display_label = raw_label.replace("_", " ").title()

        return {
            "recommended_crop": display_label,
            "crop_key": raw_label,
            "confidence": best["confidence"],
            "top_predictions": [
                {
                    "crop": item["label"].replace("_", " ").title(),
                    "crop_key": item["label"],
                    "confidence": item["confidence"],
                }
                for item in top_candidates
            ],
            "model_used": self.metadata["crop"]["selected_model"],
            "feature_importances": self.metadata["crop"]["feature_importances"],
            "agronomic_note": CROP_PROFILE_NOTES.get(
                raw_label,
                "Recommended based on soil macronutrients and local climate profile.",
            ),
            "diagnostics": _assess_crop_environment(df.iloc[0].to_dict()),
        }

    def predict_fertilizer(
        self, payload: dict[str, Any], top_k: int | None = None
    ) -> dict[str, Any]:
        """Run single-record fertilizer recommendation with top-K probabilities and guide."""
        self._ensure_loaded()
        cfg = load_yaml_config()
        k = top_k or int(cfg["training"]["top_k_predictions"])
        df = validate_fertilizer_dataframe(
            pd.DataFrame([payload]), cfg["features"]["fertilizer"]
        )

        top_candidates = self._top_k_probs(self.fertilizer_pipeline, df, top_k=k)[0]
        best = top_candidates[0]
        fert_name = best["label"]
        guide = FERTILIZER_GUIDE.get(
            fert_name,
            {
                "formula": fert_name,
                "summary": "Targeted nutrient formulation matched to soil and crop status.",
                "application": "Follow standard local agronomic dosage recommendations.",
            },
        )

        return {
            "recommended_fertilizer": fert_name,
            "confidence": best["confidence"],
            "formula": guide["formula"],
            "summary": guide["summary"],
            "application_guidance": guide["application"],
            "top_predictions": [
                {
                    "fertilizer": item["label"],
                    "confidence": item["confidence"],
                }
                for item in top_candidates
            ],
            "model_used": self.metadata["fertilizer"]["selected_model"],
            "feature_importances": self.metadata["fertilizer"]["feature_importances"],
        }

    def predict_combined(
        self,
        crop_payload: dict[str, Any],
        soil_type: str,
        moisture: float,
        fertilizer_crop_override: str | None = None,
    ) -> dict[str, Any]:
        """Chain Crop Recommendation -> Fertilizer Recommendation cleanly."""
        self._ensure_loaded()
        cfg = load_yaml_config()
        crop_result = self.predict_crop(crop_payload)

        crop_key = crop_result["crop_key"]
        mapped_crop_type = (
            fertilizer_crop_override
            or cfg["crop_to_fertilizer_crop_map"].get(crop_key, "Maize")
        )

        fert_payload = {
            "Temperature": crop_payload["temperature"],
            "Humidity": crop_payload["humidity"],
            "Moisture": moisture,
            "Soil Type": soil_type,
            "Crop Type": mapped_crop_type,
            "Nitrogen": crop_payload["N"],
            "Potassium": crop_payload["K"],
            "Phosphorous": crop_payload["P"],
        }
        fert_result = self.predict_fertilizer(fert_payload)

        return {
            "crop_recommendation": crop_result,
            "fertilizer_recommendation": fert_result,
            "mapped_fertilizer_crop_type": mapped_crop_type,
        }

    def predict_batch(self, mode: str, df: pd.DataFrame) -> dict[str, Any]:
        """Run validated batch inference on an uploaded CSV DataFrame."""
        self._ensure_loaded()
        cfg = load_yaml_config()
        settings = get_settings()

        if len(df) > settings.max_batch_rows:
            raise FeatureValidationError(
                f"Batch exceeds maximum allowed rows ({settings.max_batch_rows}). Received {len(df)}."
            )

        if mode == "crop":
            validated = validate_crop_dataframe(df, cfg["features"]["crop"])
            top_lists = self._top_k_probs(self.crop_pipeline, validated, top_k=1)
            rows = []
            counts: dict[str, int] = {}
            for idx, top in enumerate(top_lists):
                label = top[0]["label"].replace("_", " ").title()
                counts[label] = counts.get(label, 0) + 1
                rows.append(
                    {
                        "row_index": idx + 1,
                        "prediction": label,
                        "confidence": top[0]["confidence"],
                    }
                )
            return {
                "mode": "crop",
                "total_rows": len(rows),
                "summary": dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True)),
                "predictions": rows,
            }

        if mode == "fertilizer":
            validated = validate_fertilizer_dataframe(df, cfg["features"]["fertilizer"])
            top_lists = self._top_k_probs(self.fertilizer_pipeline, validated, top_k=1)
            rows = []
            counts = {}
            for idx, top in enumerate(top_lists):
                label = top[0]["label"]
                counts[label] = counts.get(label, 0) + 1
                rows.append(
                    {
                        "row_index": idx + 1,
                        "prediction": label,
                        "confidence": top[0]["confidence"],
                    }
                )
            return {
                "mode": "fertilizer",
                "total_rows": len(rows),
                "summary": dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True)),
                "predictions": rows,
            }

        raise FeatureValidationError(f"Unsupported batch mode '{mode}'. Use 'crop' or 'fertilizer'.")


model_registry = ModelRegistry()
