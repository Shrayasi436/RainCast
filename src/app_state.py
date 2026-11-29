"""Cached Streamlit state and service loaders."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.analytics import load_historical_dataset
from src.predictor import load_model_metadata, load_test_predictions, load_trained_model
from src.weather_api import WeatherAPIError, fetch_live_weather_and_forecast


@st.cache_data(show_spinner=False)
def get_historical_df() -> pd.DataFrame:
    return load_historical_dataset()


@st.cache_data(show_spinner=False)
def get_model_metadata() -> dict[str, Any]:
    return load_model_metadata()


@st.cache_data(show_spinner=False)
def get_test_predictions_df() -> pd.DataFrame:
    return load_test_predictions()


@st.cache_resource(show_spinner=False)
def get_model() -> Any:
    return load_trained_model()


@st.cache_data(ttl=900, show_spinner=False)
def get_live_forecast_cached(city: str, forecast_days: int = 7) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch and cache Open-Meteo live weather/forecast for 15 minutes with safe error capture."""
    try:
        bundle = fetch_live_weather_and_forecast(city=city, forecast_days=forecast_days)
        return bundle, None
    except (WeatherAPIError, ValueError, RuntimeError) as exc:
        return None, str(exc)
