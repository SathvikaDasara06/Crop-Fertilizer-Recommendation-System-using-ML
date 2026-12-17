"""Reproducible training pipeline with stratified CV, holdout evaluation, and persistence."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import configure_logging, get_settings, load_yaml_config
from src.data.loader import load_crop_dataset, load_fertilizer_dataset
from src.features.preprocessing import (
    build_crop_preprocessor,
    build_fertilizer_preprocessor,
)

logger = logging.getLogger("agrosense.trainer")


def _build_estimator(name: str, params: dict[str, Any], random_state: int) -> Any:
    """Instantiate a seeded scikit-learn classifier from config."""
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state, **params)
    if name == "extra_trees":
        return ExtraTreesClassifier(random_state=random_state, **params)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=random_state, **params)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=random_state, **params)
    if name == "logistic_regression":
        return LogisticRegression(random_state=random_state, **params)
    raise ValueError(f"Unsupported model type: {name}")


def _extract_feature_importances(
    pipeline: Pipeline, original_features: list[str]
) -> dict[str, float]:
    """Extract normalized feature importances mapped back to original input columns."""
    clf = pipeline.named_steps["classifier"]
    pre = pipeline.named_steps["preprocessor"]
    transformed_names = list(pre.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_weights = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_weights = np.mean(np.abs(np.asarray(clf.coef_, dtype=float)), axis=0)
    else:
        return {feat: round(1.0 / len(original_features), 4) for feat in original_features}

    grouped: dict[str, float] = {feat: 0.0 for feat in original_features}
    for t_name, weight in zip(transformed_names, raw_weights, strict=False):
        matched = next(
            (feat for feat in original_features if t_name == feat or t_name.startswith(f"{feat}_")),
            None,
        )
        if matched is not None:
            grouped[matched] += float(weight)

    total = sum(grouped.values())
    if total <= 0:
        return {feat: round(1.0 / len(original_features), 4) for feat in original_features}
    return {
        feat: round(val / total, 4)
        for feat, val in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    }


def _evaluate_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor_factory: Any,
    model_specs: dict[str, dict[str, Any]],
    random_state: int,
    test_size: float,
    cv_folds: int,
) -> tuple[str, Pipeline, list[dict[str, Any]], dict[str, Any]]:
    """Run stratified CV and holdout evaluation across candidate models, returning the winner."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    benchmarks: list[dict[str, Any]] = []
    best_name = ""
    best_score = (-1.0, -1.0, -1.0)

    for model_name, params in model_specs.items():
        estimator = _build_estimator(model_name, params or {}, random_state)
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor_factory()),
                ("classifier", estimator),
            ]
        )
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"acc": "accuracy", "f1": "f1_macro"},
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        cv_acc = float(np.mean(cv_res["test_acc"]))
        cv_acc_std = float(np.std(cv_res["test_acc"]))
        cv_f1 = float(np.mean(cv_res["test_f1"]))
        holdout_acc = float(accuracy_score(y_test, y_pred))
        holdout_f1 = float(f1_score(y_test, y_pred, average="macro"))

        record = {
            "model": model_name,
            "cv_accuracy": round(cv_acc, 4),
            "cv_accuracy_std": round(cv_acc_std, 4),
            "cv_f1_macro": round(cv_f1, 4),
            "holdout_accuracy": round(holdout_acc, 4),
            "holdout_f1_macro": round(holdout_f1, 4),
        }
        benchmarks.append(record)
        logger.info(
            "Benchmark [%s] -> CV Acc: %.4f ± %.4f | Holdout Acc: %.4f | Holdout F1: %.4f",
            model_name,
            cv_acc,
            cv_acc_std,
            holdout_acc,
            holdout_f1,
        )

        # Prefer higher CV accuracy, then holdout accuracy, then ensemble stability
        tie_breaker = 1.0 if model_name in {"random_forest", "extra_trees"} else 0.5
        candidate_key = (round(cv_acc, 4), round(holdout_acc, 4), tie_breaker)
        if candidate_key > best_score:
            best_score = candidate_key
            best_name = model_name

    # Refit winning pipeline on full dataset for production serving
    winner_estimator = _build_estimator(
        best_name, model_specs[best_name] or {}, random_state
    )
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor_factory()),
            ("classifier", winner_estimator),
        ]
    )
    final_pipeline.fit(X, y)

    winner_metrics = next(item for item in benchmarks if item["model"] == best_name)
    return best_name, final_pipeline, benchmarks, winner_metrics


def train_and_save_all() -> dict[str, Any]:
    """Train both crop and fertilizer pipelines, persist artifacts, and return metadata."""
    configure_logging()
    settings = get_settings()
    cfg = load_yaml_config()

    train_cfg = cfg["training"]
    random_state = int(train_cfg["random_state"])
    test_size = float(train_cfg["test_size"])
    cv_folds = int(train_cfg["cv_folds"])

    artifacts_dir = settings.resolve_path(settings.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Crop Model Training
    crop_df = load_crop_dataset()
    crop_features: list[str] = cfg["features"]["crop"]["numeric"]
    crop_target: str = cfg["features"]["crop"]["target"]
    X_crop = crop_df[crop_features]
    y_crop = crop_df[crop_target]

    logger.info("Training Crop Recommendation candidate models...")
    crop_winner, crop_pipeline, crop_benchmarks, crop_metrics = _evaluate_candidates(
        X_crop,
        y_crop,
        preprocessor_factory=lambda: build_crop_preprocessor(crop_features),
        model_specs=train_cfg["crop_models"],
        random_state=random_state,
        test_size=test_size,
        cv_folds=cv_folds,
    )
    crop_importances = _extract_feature_importances(crop_pipeline, crop_features)

    # 2. Fertilizer Model Training
    fert_df = load_fertilizer_dataset()
    fert_num: list[str] = cfg["features"]["fertilizer"]["numeric"]
    fert_cat: list[str] = cfg["features"]["fertilizer"]["categorical"]
    fert_features = fert_num + fert_cat
    fert_target: str = cfg["features"]["fertilizer"]["target"]
    X_fert = fert_df[fert_features]
    y_fert = fert_df[fert_target]

    logger.info("Training Fertilizer Recommendation candidate models...")
    fert_winner, fert_pipeline, fert_benchmarks, fert_metrics = _evaluate_candidates(
        X_fert,
        y_fert,
        preprocessor_factory=lambda: build_fertilizer_preprocessor(fert_num, fert_cat),
        model_specs=train_cfg["fertilizer_models"],
        random_state=random_state,
        test_size=test_size,
        cv_folds=cv_folds,
    )
    fert_importances = _extract_feature_importances(fert_pipeline, fert_features)

    crop_model_path = settings.resolve_path(settings.crop_model_path)
    fert_model_path = settings.resolve_path(settings.fertilizer_model_path)
    metadata_path = settings.resolve_path(settings.metadata_path)

    joblib.dump(crop_pipeline, crop_model_path, compress=3)
    joblib.dump(fert_pipeline, fert_model_path, compress=3)

    metadata: dict[str, Any] = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "random_state": random_state,
        "cv_folds": cv_folds,
        "test_size": test_size,
        "crop": {
            "selected_model": crop_winner,
            "metrics": crop_metrics,
            "benchmarks": crop_benchmarks,
            "dataset_rows": int(crop_df.shape[0]),
            "n_classes": int(y_crop.nunique()),
            "classes": sorted(y_crop.unique().tolist()),
            "features": crop_features,
            "feature_importances": crop_importances,
        },
        "fertilizer": {
            "selected_model": fert_winner,
            "metrics": fert_metrics,
            "benchmarks": fert_benchmarks,
            "dataset_rows": int(fert_df.shape[0]),
            "n_classes": int(y_fert.nunique()),
            "classes": sorted(y_fert.unique().tolist()),
            "numeric_features": fert_num,
            "categorical_features": fert_cat,
            "feature_importances": fert_importances,
        },
    }

    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info(
        "Saved artifacts to %s (crop=%s, fertilizer=%s)",
        artifacts_dir,
        crop_winner,
        fert_winner,
    )
    return metadata


if __name__ == "__main__":
    train_and_save_all()
