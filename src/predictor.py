"""Model loading, physical input validation, and rainfall prediction helpers."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import (
    CITIES,
    FEATURE_BOUNDS,
    MODEL_FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    classify_rainfall,
)
from src.data_pipeline import engineer_features


def load_trained_model() -> Any:
    """Load the persisted scikit-learn rainfall prediction pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def load_model_metadata() -> dict[str, Any]:
    """Load saved training/testing metadata and honest evaluation metrics."""
    if not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(f"Model metadata not found at {MODEL_METADATA_PATH}")
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_test_predictions() -> pd.DataFrame:
    """Load genuine out-of-time test-set predictions for evaluation charts."""
    path = MODELS_DIR / "test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Test predictions file not found at {path}")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_city_geo(city: str, historical_df: pd.DataFrame | None = None) -> dict[str, float]:
    """Return grid latitude, longitude, and elevation matching the training dataset."""
    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")
    if historical_df is not None and not historical_df.empty:
        subset = historical_df.loc[historical_df["city"] == city]
        if not subset.empty:
            first = subset.iloc[0]
            return {
                "latitude": float(first["latitude"]),
                "longitude": float(first["longitude"]),
                "elevation": float(first["elevation"]),
            }
    meta = CITIES[city]
    return {
        "latitude": float(meta["latitude"]),
        "longitude": float(meta["longitude"]),
        "elevation": 0.0,
    }


def validate_manual_inputs(inputs: dict[str, float]) -> list[str]:
    """Validate physical bounds and internal meteorological consistency."""
    errors: list[str] = []
    for field, (low, high) in FEATURE_BOUNDS.items():
        if field not in inputs:
            errors.append(f"Missing required parameter: {field}")
            continue
        val = float(inputs[field])
        if np.isnan(val) or val < low or val > high:
            errors.append(f"{field} ({val}) must be between {low} and {high}.")

    if not errors:
        if inputs["temperature_2m_min"] > inputs["temperature_2m_mean"]:
            errors.append("Minimum temperature cannot exceed mean temperature.")
        if inputs["temperature_2m_mean"] > inputs["temperature_2m_max"]:
            errors.append("Mean temperature cannot exceed maximum temperature.")
        if inputs["relative_humidity_2m_min"] > inputs["relative_humidity_2m_mean"]:
            errors.append("Minimum relative humidity cannot exceed mean relative humidity.")
        if inputs["relative_humidity_2m_mean"] > inputs["relative_humidity_2m_max"]:
            errors.append("Mean relative humidity cannot exceed maximum relative humidity.")
        if inputs["dew_point_2m_mean"] > inputs["temperature_2m_mean"] + 0.5:
            errors.append("Dew point cannot materially exceed mean air temperature.")
        if inputs["wind_gusts_10m_max"] < inputs["wind_speed_10m_max"]:
            errors.append("Maximum wind gusts should be at least equal to maximum wind speed.")
    return errors


def predict_from_feature_frame(model: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Run inference strictly over MODEL_FEATURE_COLUMNS and append rainfall outputs."""
    missing = [col for col in MODEL_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing engineered feature columns for prediction: {missing}")

    X = df[MODEL_FEATURE_COLUMNS].copy()
    raw_pred = model.predict(X)
    clipped = np.clip(np.asarray(raw_pred, dtype=float), 0.0, None)

    out = df.copy()
    out["predicted_mm"] = np.round(clipped, 2)
    out["predicted_category"] = [classify_rainfall(val) for val in out["predicted_mm"]]
    return out


def predict_single_scenario(
    model: Any,
    city: str,
    target_date: date | str,
    weather_inputs: dict[str, float],
    city_geo: dict[str, float],
) -> dict[str, Any]:
    """Validate manual weather inputs, engineer identical features, and predict rainfall."""
    errors = validate_manual_inputs(weather_inputs)
    if errors:
        raise ValueError(" ".join(errors))

    row: dict[str, Any] = {
        "date": pd.Timestamp(target_date).strftime("%Y-%m-%d"),
        "city": city,
        "latitude": city_geo["latitude"],
        "longitude": city_geo["longitude"],
        "elevation": city_geo["elevation"],
        **{k: float(v) for k, v in weather_inputs.items()},
    }
    raw_df = pd.DataFrame([row])
    engineered = engineer_features(raw_df)
    predicted_df = predict_from_feature_frame(model, engineered)
    result_row = predicted_df.iloc[0]

    return {
        "city": city,
        "date": str(result_row["date"]),
        "predicted_mm": float(result_row["predicted_mm"]),
        "predicted_category": str(result_row["predicted_category"]),
        "features_row": result_row,
    }


def predict_live_forecast(model: Any, forecast_bundle: dict[str, Any]) -> pd.DataFrame:
    """Apply the trained ML model to compatible Open-Meteo Forecast API atmospheric inputs."""
    forecast_df = forecast_bundle.get("forecast_df")
    if forecast_df is None or forecast_df.empty:
        raise ValueError("Forecast bundle contains no daily rows.")
    return predict_from_feature_frame(model, forecast_df)
