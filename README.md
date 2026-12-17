# AgroSense AI — Crop & Fertilizer Recommendation System

Production-hardened Machine Learning platform and interactive web dashboard for precision **Crop Recommendation** (22 crop classes) and **Fertilizer Recommendation** (7 formulations), built with **scikit-learn**, **FastAPI**, **Pydantic v2**, and a responsive vanilla **HTML/CSS/JS** dashboard.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Web Dashboard (/)\nPresets • Sliders • Batch CSV • Telemetry"] -->|HTTP JSON / Multipart| API["FastAPI Service (src/api/main.py)\nLifespan Singleton • CORS • Validation"]
    API --> Schemas["Pydantic v2 Schemas (src/api/schemas.py)\nRange Bounds • Finite Checks"]
    Schemas --> Registry["Singleton ModelRegistry (src/inference/predictor.py)\nIn-Memory Pipelines • Top-K • Diagnostics"]
    Registry --> Artifacts["Serialized Pipelines (artifacts/*.joblib)\nColumnTransformer + Classifier"]
    Datasets["CSV Datasets (dataset/*.csv)"] --> Loader["Defensive Loader (src/data/loader.py)\nSchema Normalization"]
    Loader --> Features["Leak-Free Preprocessors (src/features/preprocessing.py)\nImputer • StandardScaler • OneHotEncoder"]
    Features --> Trainer["Trainer (src/models/trainer.py)\n5-Fold Stratified CV • Holdout Eval"]
    Trainer --> Artifacts
```

### Project Structure

```text
├── config.yaml                 # Centralized paths, hyperparameters, bounds, presets, mappings
├── .env.example                # Documented environment configuration template
├── requirements.txt            # Exact pinned dependencies
├── Dockerfile                  # Non-root production container with healthcheck
├── .dockerignore
├── dataset/
│   ├── Crop_recommendation.csv
│   └── Fertilizer Prediction.csv
├── artifacts/                  # Generated trained pipelines & benchmark metadata
│   ├── crop_pipeline.joblib
│   ├── fertilizer_pipeline.joblib
│   └── model_metadata.json
├── src/
│   ├── config.py               # Pydantic-settings + cached YAML config + structured logging
│   ├── data/loader.py          # Defensive CSV loading & column normalization
│   ├── features/preprocessing.py # Leak-free ColumnTransformer pipelines & NaN/Inf/range guards
│   ├── models/trainer.py       # Stratified CV benchmarking, holdout eval, joblib persistence
│   ├── inference/predictor.py  # Singleton ModelRegistry, top-K probabilities, agronomic notes
│   └── api/
│       ├── schemas.py          # Strict Pydantic v2 request schemas
│       ├── main.py             # FastAPI app with lifespan model loading & static UI
│       └── static/             # Responsive Dark/Light UI (index.html, styles.css, app.js)
└── tests/
    ├── test_preprocessing.py   # Schema normalization, NaN/Inf/bounds & transformer tests
    ├── test_inference.py       # Output shape, probability ranking, combined & batch inference
    └── test_api.py             # FastAPI endpoint & validation integration tests
```

---

## ML Pipeline & Benchmark Results

All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) is encapsulated inside scikit-learn `Pipeline` objects, evaluated with **5-Fold Stratified Cross-Validation** and a **20% stratified holdout split** (`random_state=42`) to prevent data leakage and train-serve skew.

### 1. Crop Recommendation (`2,200 rows`, `22 classes`, `7 numeric features`)
| Candidate Model | 5-Fold CV Accuracy | Holdout Accuracy | Holdout Macro F1 |
| :--- | :---: | :---: | :---: |
| **`random_forest` (Selected)** | **99.38% ± 0.45%** | **99.55%** | **99.55%** |
| `extra_trees` | 99.15% ± 0.36% | 99.55% | 99.55% |
| `gradient_boosting` | 98.69% ± 0.34% | 98.86% | 98.87% |
| `decision_tree` | 98.52% ± 0.68% | 97.95% | 97.94% |

### 2. Fertilizer Recommendation (`99 rows`, `7 classes`, `6 numeric + 2 categorical features`)
| Candidate Model | 5-Fold CV Accuracy | Holdout Accuracy | Holdout Macro F1 |
| :--- | :---: | :---: | :---: |
| **`decision_tree` (Selected)** | **96.25% ± 5.00%** | **95.00%** | **92.38%** |
| `random_forest` | 93.75% ± 6.85% | 100.00% | 100.00% |
| `logistic_regression` | 93.67% ± 5.59% | 100.00% | 100.00% |
| `gradient_boosting` | 93.58% ± 5.78% | 95.00% | 95.84% |

---

## Quick Start (Local)

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
```

### 3. Train & Persist Models (Optional — Pre-trained artifacts are included)
```bash
python -m src.models.trainer
```

### 4. Run the Application (Single Command)
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000** for the AgroSense AI dashboard, or **http://localhost:8000/docs** for interactive OpenAPI documentation.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive AgroSense AI web dashboard |
| `GET` | `/health` | Service & singleton model health status |
| `GET` | `/api/metadata` | Model metrics, CV benchmarks, feature bounds, and sample presets |
| `POST` | `/api/predict/crop` | Top-K crop prediction + feature importance + soil diagnostics |
| `POST` | `/api/predict/fertilizer` | Top-K fertilizer prediction + NPK formula + application guidance |
| `POST` | `/api/predict/combined` | Chains Crop Recommendation into Fertilizer Recommendation |
| `POST` | `/api/predict/batch` | Multipart `.csv` upload for bulk crop or fertilizer scoring |

---

## Testing & Linting

```bash
pytest -v
ruff check src tests
```

---

## Docker Deployment

```bash
docker build -t agrosense-ai:latest .
docker run -d -p 8000:8000 --name agrosense-ai agrosense-ai:latest
```
