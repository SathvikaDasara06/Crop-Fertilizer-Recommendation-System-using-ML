"""Production FastAPI application with lifespan singleton model loading."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    CombinedPredictionRequest,
    CropPredictionRequest,
    FertilizerPredictionRequest,
)
from src.config import configure_logging, get_settings, load_yaml_config
from src.features.preprocessing import FeatureValidationError
from src.inference.predictor import model_registry

logger = logging.getLogger("agrosense.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load ML pipelines and config once at startup."""
    configure_logging()
    logger.info("Starting AgroSense AI service; loading ML pipelines...")
    model_registry.load(auto_train_if_missing=True)
    yield
    logger.info("Shutting down AgroSense AI service.")


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    cfg = load_yaml_config()
    app_cfg = cfg["app"]

    application = FastAPI(
        title=app_cfg["name"],
        version=app_cfg["version"],
        description=app_cfg["description"],
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        application.mount(
            "/static", StaticFiles(directory=str(STATIC_DIR)), name="static"
        )

    @application.exception_handler(FeatureValidationError)
    async def feature_validation_handler(
        _request: Request, exc: FeatureValidationError
    ) -> JSONResponse:
        logger.warning("Feature validation failed: %s", exc)
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal inference error. Check server logs for details."},
        )

    @application.get("/", include_in_schema=False)
    async def serve_dashboard() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found.")
        return FileResponse(index_file)

    @application.get("/health")
    async def health_check() -> dict[str, Any]:
        return {
            "status": "healthy" if model_registry.loaded else "initializing",
            "models_loaded": model_registry.loaded,
            "version": app_cfg["version"],
            "crop_model": model_registry.metadata.get("crop", {}).get("selected_model"),
            "fertilizer_model": model_registry.metadata.get("fertilizer", {}).get(
                "selected_model"
            ),
        }

    @application.get("/api/metadata")
    async def get_metadata() -> dict[str, Any]:
        if not model_registry.loaded:
            raise HTTPException(status_code=503, detail="Models are not loaded yet.")
        return {
            "app": app_cfg,
            "model_metadata": model_registry.metadata,
            "features": cfg["features"],
            "samples": cfg["samples"],
            "crop_to_fertilizer_crop_map": cfg["crop_to_fertilizer_crop_map"],
        }

    @application.post("/api/predict/crop")
    async def predict_crop(request: CropPredictionRequest) -> dict[str, Any]:
        try:
            return model_registry.predict_crop(request.model_dump())
        except FeatureValidationError:
            raise
        except Exception as exc:
            logger.exception("Crop prediction failure")
            raise HTTPException(status_code=500, detail=f"Crop prediction failed: {exc}") from exc

    @application.post("/api/predict/fertilizer")
    async def predict_fertilizer(
        request: FertilizerPredictionRequest,
    ) -> dict[str, Any]:
        try:
            return model_registry.predict_fertilizer(request.to_feature_dict())
        except FeatureValidationError:
            raise
        except Exception as exc:
            logger.exception("Fertilizer prediction failure")
            raise HTTPException(
                status_code=500, detail=f"Fertilizer prediction failed: {exc}"
            ) from exc

    @application.post("/api/predict/combined")
    async def predict_combined(request: CombinedPredictionRequest) -> dict[str, Any]:
        try:
            crop_payload = {
                "N": request.N,
                "P": request.P,
                "K": request.K,
                "temperature": request.temperature,
                "humidity": request.humidity,
                "ph": request.ph,
                "rainfall": request.rainfall,
            }
            return model_registry.predict_combined(
                crop_payload=crop_payload,
                soil_type=request.soil_type,
                moisture=request.moisture,
                fertilizer_crop_override=request.fertilizer_crop_override,
            )
        except FeatureValidationError:
            raise
        except Exception as exc:
            logger.exception("Combined prediction failure")
            raise HTTPException(
                status_code=500, detail=f"Combined prediction failed: {exc}"
            ) from exc

    @application.post("/api/predict/batch")
    async def predict_batch(
        mode: Annotated[str, Form()],
        file: Annotated[UploadFile, File()],
    ) -> dict[str, Any]:
        filename = (file.filename or "").lower()
        if not filename.endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail="Only .csv files are supported for batch prediction.",
            )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
        if len(raw_bytes) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=413, detail="Uploaded CSV exceeds 5 MB size limit."
            )

        try:
            text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
            df = pd.read_csv(text_stream)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Failed to parse CSV file: {exc}"
            ) from exc

        return model_registry.predict_batch(mode=mode.strip().lower(), df=df)

    return application


app = create_app()
