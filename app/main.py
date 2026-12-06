
import os
import json
import math
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd

import secrets

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

# Resolve paths relative to the API project.
# This works both in Google Drive and inside Docker.

API_ROOT = Path(__file__).resolve().parents[1]
MODULE6_ROOT = API_ROOT.parent

MODULE5_ROOT = MODULE6_ROOT.parent / "Module5_Final"

LOCAL_MODEL_DIR = (
    API_ROOT / "models" / "readmission_pipeline"
)

LOCAL_SCHEMA_PATH = (
    API_ROOT / "models" / "input_schema.json"
)

FALLBACK_SCHEMA_PATH = (
    MODULE5_ROOT / "models" / "input_schema.json"
)

SCHEMA_PATH = (
    LOCAL_SCHEMA_PATH
    if LOCAL_SCHEMA_PATH.exists()
    else FALLBACK_SCHEMA_PATH
)

MODEL_NAME = "Group14_Diabetes_Readmission_XGBoost"
MODEL_VERSION = "1"

MODEL_URI = os.getenv(
    "MODEL_URI",
    f"models:/{MODEL_NAME}/{MODEL_VERSION}"
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{MODULE6_ROOT / 'mlflow' / 'mlflow.db'}"
)

THRESHOLD = 0.5574653148651123

MAX_BATCH_SIZE = 500


# ============================================================
# LOAD INPUT SCHEMA
# ============================================================

if not SCHEMA_PATH.exists():
    raise FileNotFoundError(
        f"Input schema not found: {SCHEMA_PATH}"
    )

with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
    SCHEMA = json.load(file)

NUMERIC_FEATURES = SCHEMA["numeric_features"]
CATEGORICAL_FEATURES = SCHEMA["categorical_features"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

if len(FEATURES) != 43 or len(set(FEATURES)) != 43:
    raise ValueError(
        "Expected exactly 43 unique model input features."
    )


# ============================================================
# MODEL LOADING
# ============================================================

_model = None


def get_model():
    """
    Load the portable local model when available.
    Otherwise, fall back to the registered MLflow model.
    """

    global _model

    if _model is None:

        if (
            LOCAL_MODEL_DIR.exists()
            and (LOCAL_MODEL_DIR / "MLmodel").exists()
        ):
            _model = mlflow.sklearn.load_model(
                str(LOCAL_MODEL_DIR)
            )

        else:
            mlflow.set_tracking_uri(TRACKING_URI)

            _model = mlflow.sklearn.load_model(
                MODEL_URI
            )

    return _model


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Group 14 Diabetes Readmission Prediction API",
    description=(
        "Educational API prototype for predicting 30-day "
        "readmission labels from diabetic hospital encounters. "
        "Not intended for clinical decision-making."
    ),
    version="1.0.0"
)

# ============================================================
# API KEY AUTHENTICATION
# ============================================================

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


def require_api_key(
    api_key: str | None = Depends(api_key_header)
):
    configured_key = os.getenv("API_KEY")

    if not configured_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured."
        )

    if (
        not api_key
        or not secrets.compare_digest(api_key, configured_key)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )

# ============================================================
# REQUEST SCHEMAS
# ============================================================

class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="One encounter containing exactly 43 model features."
    )


class BatchPredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ...,
        description="List of encounter records, each containing 43 features."
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    """
    Validate one encounter and return features in model order.
    """

    if not isinstance(record, dict):
        raise ValueError("Each encounter must be a JSON object.")

    supplied = set(record.keys())
    expected = set(FEATURES)

    missing = sorted(expected - supplied)
    unexpected = sorted(supplied - expected)

    if missing or unexpected:
        details = []

        if missing:
            details.append(f"Missing features: {missing}")

        if unexpected:
            details.append(f"Unexpected features: {unexpected}")

        raise ValueError("; ".join(details))

    cleaned = {}

    # Validate numeric features.
    for feature in NUMERIC_FEATURES:
        value = record[feature]

        if value is None:
            cleaned[feature] = None
            continue

        if isinstance(value, bool):
            raise ValueError(
                f"{feature} must be numeric, not boolean."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must contain a valid numeric value."
            )

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{feature} must be finite."
            )

        cleaned[feature] = numeric_value

    # Validate categorical features.
    for feature in CATEGORICAL_FEATURES:
        value = record[feature]

        if value is None:
            cleaned[feature] = None
        elif isinstance(value, (dict, list, bool)):
            raise ValueError(
                f"{feature} must be a text value or null."
            )
        else:
            cleaned[feature] = str(value)

    # Preserve exact feature order expected by the pipeline.
    return {
        feature: cleaned[feature]
        for feature in FEATURES
    }


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_records(records: list[dict[str, Any]]) -> list[dict]:
    """
    Validate and predict one or more encounters.
    """

    if not records:
        raise ValueError("At least one encounter is required.")

    if len(records) > MAX_BATCH_SIZE:
        raise ValueError(
            f"Batch size cannot exceed {MAX_BATCH_SIZE} records."
        )

    cleaned_records = [
        validate_record(record)
        for record in records
    ]

    input_df = pd.DataFrame(
        cleaned_records,
        columns=FEATURES
    )

    model = get_model()

    probabilities = model.predict_proba(input_df)[:, 1]

    results = []

    for probability in probabilities:
        probability = float(probability)

        predicted_class = int(
            probability >= THRESHOLD
        )

        if predicted_class == 1:
            predicted_label = (
                "Model prediction: readmitted within 30 days"
            )
        else:
            predicted_label = (
                "Model prediction: readmitted after 30 days "
                "or not readmitted"
            )

        results.append({
            "predicted_class": predicted_class,
            "predicted_label": predicted_label,
            "readmission_probability": round(probability, 6),
            "threshold": THRESHOLD,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION
        })

    return results


# ============================================================
# ENDPOINT 1: HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    try:
        get_model()

        return {
            "status": "healthy",
            "model_loaded": True,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "feature_count": len(FEATURES),
            "threshold": THRESHOLD
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {str(exc)}"
        )


# ============================================================
# ENDPOINT 2: SINGLE PREDICTION
# ============================================================

@app.post(
    "/predict",
    dependencies=[Depends(require_api_key)]
)
def predict_single(request: PredictionRequest):

    try:
        result = predict_records(
            [request.features]
        )[0]

        return {
            "success": True,
            "prediction": result,
            "notice": (
                "Educational prediction only. "
                "Not a clinical diagnosis or treatment recommendation."
            )
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is temporarily unavailable."
        )


# ============================================================
# ENDPOINT 3: BATCH PREDICTION
# ============================================================

@app.post(
    "/predict/batch",
    dependencies=[Depends(require_api_key)]
)
def predict_batch(request: BatchPredictionRequest):

    try:
        results = predict_records(request.records)

        return {
            "success": True,
            "total_records": len(results),
            "predictions": results,
            "notice": (
                "Educational predictions only. "
                "Not for clinical decision-making."
            )
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Batch prediction service is temporarily unavailable."
        )


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "project": "Group 14 Diabetes Readmission Prediction",
        "api_version": "1.0.0",
        "available_endpoints": [
            "/health",
            "/predict",
            "/predict/batch",
            "/docs"
        ],
        "notice": "Educational prototype only."
    }
