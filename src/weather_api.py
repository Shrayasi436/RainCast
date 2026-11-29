"""Open-Meteo live forecast client for RainCast.

Strictly separates live future forecast inputs from historical ERA5 reanalysis records.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from config.settings import API_DAILY_PREDICTORS, CITIES, FORECAST_API_URL
from src.data_pipeline import engineer_features


class WeatherAPIError(RuntimeError):
    """Raised when live forecast weather retrieval fails or returns incomplete data."""


def fetch_live_weather_and_forecast(city: str, forecast_days: int = 7, timeout: int = 15) -> dict[str, Any]:
    """Fetch current observations and daily forecast atmospheric inputs for a city."""
    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")
    if not 1 <= forecast_days <= 16:
        raise ValueError("forecast_days must be between 1 and 16")

    meta = CITIES[city]
    params = {
        "latitude": meta["latitude"],
        "longitude": meta["longitude"],
        "current": ",".join(
            [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "rain",
                "cloud_cover",
                "surface_pressure",
                "wind_speed_10m",
            ]
        ),
        "daily": ",".join(API_DAILY_PREDICTORS + ["rain_sum"]),
        "forecast_days": forecast_days,
        "timezone": meta["timezone"],
    }

    try:
        response = requests.get(FORECAST_API_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise WeatherAPIError(f"Unable to reach Open-Meteo Forecast API for {city}: {exc}") from exc

    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise WeatherAPIError(f"Incomplete forecast payload returned for {city}")

    df = pd.DataFrame(daily).rename(columns={"time": "date"})
    if "rain_sum" in df.columns:
        df = df.rename(columns={"rain_sum": "api_rain_sum"})

    df["city"] = city
    df["region"] = meta["region"]
    df["latitude"] = float(payload.get("latitude", meta["latitude"]))
    df["longitude"] = float(payload.get("longitude", meta["longitude"]))
    df["elevation"] = float(payload.get("elevation", 0.0))

    for col in API_DAILY_PREDICTORS:
        if col not in df.columns:
            raise WeatherAPIError(f"Forecast API response missing required feature: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = engineer_features(df)

    current = payload.get("current", {})
    return {
        "city": city,
        "timezone": payload.get("timezone", meta["timezone"]),
        "elevation": float(payload.get("elevation", 0.0)),
        "current": current,
        "forecast_df": df,
    }
