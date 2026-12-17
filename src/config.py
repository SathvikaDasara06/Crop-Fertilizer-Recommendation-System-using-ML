"""Centralized configuration, YAML settings loader, and structured logging."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Environment-backed runtime settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    config_path: str = Field(default="config.yaml", alias="CONFIG_PATH")
    artifacts_dir: str = Field(default="artifacts", alias="ARTIFACTS_DIR")
    crop_model_path: str = Field(
        default="artifacts/crop_pipeline.joblib", alias="CROP_MODEL_PATH"
    )
    fertilizer_model_path: str = Field(
        default="artifacts/fertilizer_pipeline.joblib", alias="FERTILIZER_MODEL_PATH"
    )
    metadata_path: str = Field(
        default="artifacts/model_metadata.json", alias="METADATA_PATH"
    )
    max_batch_rows: int = Field(default=500, alias="MAX_BATCH_ROWS")

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a path relative to PROJECT_ROOT unless already absolute."""
        path = Path(relative_or_abs)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["*"]


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached runtime settings singleton."""
    return AppSettings()


@lru_cache(maxsize=1)
def load_yaml_config(config_path: str | None = None) -> dict[str, Any]:
    """Load and cache the centralized YAML configuration."""
    settings = get_settings()
    resolved = settings.resolve_path(config_path or settings.config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Invalid YAML configuration format in {resolved}")
    return data


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure structured application logging once."""
    settings = get_settings()
    target_level = (level or settings.log_level or "INFO").upper()
    numeric_level = getattr(logging, target_level, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)
    return logging.getLogger("agrosense")
