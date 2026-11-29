"""Data acquisition, inspection, cleaning, and feature engineering for RainCast."""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

from config.settings import (
    ARCHIVE_API_URL,
    ARCHIVE_DAILY_VARIABLES,
    CITIES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FEATURE_BOUNDS,
    FORECAST_API_URL,
    HISTORICAL_START_DATE,
    MODEL_FEATURE_COLUMNS,
    PROCESSED_DATASET_PATH,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
    API_DAILY_PREDICTORS,
    classify_rainfall,
    map_month_to_season,
)


def get_default_historical_end_date() -> str:
    """Return a safe ERA5 end date accounting for the ~7-day reanalysis lag."""
    return (date.today() - timedelta(days=7)).isoformat()


def check_feature_compatibility(sample_city: str = "Kolkata", timeout: int = 20) -> dict[str, Any]:
    """Verify that Archive and Forecast APIs return matching predictor keys and units."""
    meta = CITIES[sample_city]
    end_dt = date.today() - timedelta(days=10)
    start_dt = end_dt - timedelta(days=2)

    archive_params = {
        "latitude": meta["latitude"],
        "longitude": meta["longitude"],
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "daily": ",".join(ARCHIVE_DAILY_VARIABLES),
        "timezone": meta["timezone"],
    }
    forecast_params = {
        "latitude": meta["latitude"],
        "longitude": meta["longitude"],
        "forecast_days": 3,
        "daily": ",".join(ARCHIVE_DAILY_VARIABLES),
        "timezone": meta["timezone"],
    }

    arch_resp = requests.get(ARCHIVE_API_URL, params=archive_params, timeout=timeout)
    arch_resp.raise_for_status()
    arch_json = arch_resp.json()

    fc_resp = requests.get(FORECAST_API_URL, params=forecast_params, timeout=timeout)
    fc_resp.raise_for_status()
    fc_json = fc_resp.json()

    arch_units = arch_json.get("daily_units", {})
    fc_units = fc_json.get("daily_units", {})
    arch_daily = arch_json.get("daily", {})
    fc_daily = fc_json.get("daily", {})

    mismatches = []
    missing_in_forecast = []
    missing_in_archive = []
    all_null_in_forecast = []

    for var in API_DAILY_PREDICTORS:
        if var not in arch_daily:
            missing_in_archive.append(var)
        if var not in fc_daily:
            missing_in_forecast.append(var)
        else:
            vals = fc_daily.get(var, [])
            if not vals or all(v is None for v in vals):
                all_null_in_forecast.append(var)
        if arch_units.get(var) != fc_units.get(var):
            mismatches.append(
                {
                    "variable": var,
                    "archive_unit": arch_units.get(var),
                    "forecast_unit": fc_units.get(var),
                }
            )

    compatible = (
        not mismatches
        and not missing_in_forecast
        and not missing_in_archive
        and not all_null_in_forecast
    )
    return {
        "compatible": compatible,
        "sample_city": sample_city,
        "checked_predictors": len(API_DAILY_PREDICTORS),
        "missing_in_archive": missing_in_archive,
        "missing_in_forecast": missing_in_forecast,
        "all_null_in_forecast": all_null_in_forecast,
        "unit_mismatches": mismatches,
        "archive_units": arch_units,
        "forecast_units": fc_units,
    }


def fetch_city_historical_data(
    city: str,
    start_date: str = HISTORICAL_START_DATE,
    end_date: str | None = None,
    timeout: int = 60,
) -> pd.DataFrame:
    """Download genuine daily ERA5 historical weather records for one city."""
    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    meta = CITIES[city]
    resolved_end = end_date or get_default_historical_end_date()
    params = {
        "latitude": meta["latitude"],
        "longitude": meta["longitude"],
        "start_date": start_date,
        "end_date": resolved_end,
        "daily": ",".join(ARCHIVE_DAILY_VARIABLES),
        "timezone": meta["timezone"],
    }

    for attempt in range(4):
        response = requests.get(ARCHIVE_API_URL, params=params, timeout=timeout)
        if response.status_code != 429:
            break
        wait_seconds = 10 * (2**attempt)
        print(f"Rate-limited by Open-Meteo Archive for {city}; waiting {wait_seconds}s before retry...")
        time.sleep(wait_seconds)

    response.raise_for_status()
    payload = response.json()

    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise RuntimeError(f"Unexpected Open-Meteo Archive payload for {city}")

    df = pd.DataFrame(daily).rename(columns={"time": "date"})
    df["city"] = city
    df["region"] = meta["region"]
    df["latitude"] = float(payload.get("latitude", meta["latitude"]))
    df["longitude"] = float(payload.get("longitude", meta["longitude"]))
    df["elevation"] = float(payload.get("elevation", 0.0))
    return df


def download_all_cities_historical(
    start_date: str = HISTORICAL_START_DATE,
    end_date: str | None = None,
    save_raw: bool = True,
) -> pd.DataFrame:
    """Download historical daily weather data for all configured cities."""
    frames: list[pd.DataFrame] = []
    for idx, city in enumerate(CITIES):
        city_df = fetch_city_historical_data(city, start_date=start_date, end_date=end_date)
        frames.append(city_df)
        if idx < len(CITIES) - 1:
            time.sleep(2.5)

    combined = pd.concat(frames, ignore_index=True)
    if save_raw:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        combined.to_csv(RAW_DATASET_PATH, index=False)
    return combined


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add identical derived atmospheric and cyclical calendar features for train and inference."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["date"] = dates.dt.strftime("%Y-%m-%d")
    out["year"] = dates.dt.year
    out["month"] = dates.dt.month
    out["day_of_year"] = dates.dt.day_of_year
    out["season"] = out["month"].map(map_month_to_season)

    out["temp_range"] = out["temperature_2m_max"] - out["temperature_2m_min"]
    out["humidity_spread"] = out["relative_humidity_2m_max"] - out["relative_humidity_2m_min"]
    out["dew_point_depression"] = out["temperature_2m_mean"] - out["dew_point_2m_mean"]

    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25)
    return out


def clean_and_prepare_dataset(raw_df: pd.DataFrame, save_processed: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect, clean, validate, and engineer features on the raw historical dataset."""
    df = raw_df.copy()
    initial_rows = len(df)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "city"]).copy()

    # Ensure numeric types for all meteorological fields
    numeric_cols = API_DAILY_PREDICTORS + [TARGET_COLUMN, "latitude", "longitude", "elevation"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = {col: int(df[col].isna().sum()) for col in numeric_cols if df[col].isna().sum() > 0}

    # Drop duplicate city-date entries if any
    dup_count = int(df.duplicated(subset=["city", "date"]).sum())
    df = df.drop_duplicates(subset=["city", "date"]).sort_values(["city", "date"]).reset_index(drop=True)

    # Drop rows with missing target or core missing predictors (typically ERA5 lag tail days)
    required_cols = [TARGET_COLUMN] + API_DAILY_PREDICTORS
    rows_before_dropna = len(df)
    df = df.dropna(subset=required_cols).reset_index(drop=True)
    dropped_incomplete_rows = rows_before_dropna - len(df)

    # Clip negative zero-noise on target if any and drop impossible values
    negative_target_count = int((df[TARGET_COLUMN] < 0).sum())
    df[TARGET_COLUMN] = df[TARGET_COLUMN].clip(lower=0.0)

    bounds_clipped: dict[str, int] = {}
    for col, (low, high) in FEATURE_BOUNDS.items():
        outliers = int(((df[col] < low) | (df[col] > high)).sum())
        if outliers > 0:
            bounds_clipped[col] = outliers
            df[col] = df[col].clip(lower=low, upper=high)

    df = engineer_features(df)
    df["rain_category"] = df[TARGET_COLUMN].map(classify_rainfall)

    # Verify all model features exist and have zero nulls
    null_features = {col: int(df[col].isna().sum()) for col in MODEL_FEATURE_COLUMNS if df[col].isna().sum() > 0}
    if null_features:
        raise RuntimeError(f"Processed dataset still contains null features: {null_features}")

    if save_processed:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_DATASET_PATH, index=False)

    report = {
        "initial_rows": initial_rows,
        "final_rows": int(len(df)),
        "duplicate_rows_removed": dup_count,
        "dropped_incomplete_rows": int(dropped_incomplete_rows),
        "missing_counts_raw": missing_before,
        "negative_target_clipped": negative_target_count,
        "bounds_clipped": bounds_clipped,
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "cities": df["city"].value_counts().to_dict(),
        "category_distribution": df["rain_category"].value_counts().to_dict(),
        "rainy_day_ratio": float((df[TARGET_COLUMN] >= 0.1).mean()),
        "mean_rain_mm": float(df[TARGET_COLUMN].mean()),
        "max_rain_mm": float(df[TARGET_COLUMN].max()),
    }
    return df, report
