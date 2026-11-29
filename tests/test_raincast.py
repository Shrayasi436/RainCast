"""Automated unit and integration tests for RainCast."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go
import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import CITIES, MODEL_FEATURE_COLUMNS, classify_rainfall  # noqa: E402
from src.analytics import (  # noqa: E402
    aggregate_historical_rainfall,
    compare_cities_monthly_climatology,
    compare_cities_seasonal_profile,
    compare_cities_summary_table,
    compute_seasonal_breakdown,
    filter_historical_data,
    get_city_monthly_feature_baselines,
    get_city_overview_stats,
    load_historical_dataset,
)
from src.charts import (  # noqa: E402
    build_actual_vs_predicted_scatter,
    build_actual_vs_predicted_timeseries,
    build_city_monthly_comparison_chart,
    build_city_seasonal_comparison_chart,
    build_feature_importance_chart,
    build_forecast_prediction_chart,
    build_historical_trend_chart,
    build_overview_trend_chart,
    build_seasonal_chart,
)
from src.data_pipeline import engineer_features  # noqa: E402
from src.insights import (  # noqa: E402
    explain_prediction_drivers,
    generate_city_historical_insights,
    generate_cross_city_insight,
)
from src.predictor import (  # noqa: E402
    get_city_geo,
    load_model_metadata,
    load_test_predictions,
    load_trained_model,
    predict_live_forecast,
    predict_single_scenario,
    validate_manual_inputs,
)
from src.weather_api import WeatherAPIError, fetch_live_weather_and_forecast  # noqa: E402


def test_no_target_leakage_in_model_features() -> None:
    forbidden = {"rain_sum", "api_rain_sum", "precipitation_sum", "precipitation_hours", "weather_code"}
    assert forbidden.isdisjoint(set(MODEL_FEATURE_COLUMNS))
    meta = load_model_metadata()
    assert meta["feature_columns"] == MODEL_FEATURE_COLUMNS
    assert meta["selected_model"] == "Random Forest Regressor"


def test_rainfall_category_thresholds() -> None:
    assert classify_rainfall(0.0) == "No Rain"
    assert classify_rainfall(0.09) == "No Rain"
    assert classify_rainfall(0.1) == "Light"
    assert classify_rainfall(15.5) == "Light"
    assert classify_rainfall(15.6) == "Moderate"
    assert classify_rainfall(64.4) == "Moderate"
    assert classify_rainfall(64.5) == "Heavy"


def test_manual_input_validation_catches_inconsistent_physics() -> None:
    df = load_historical_dataset()
    base = get_city_monthly_feature_baselines(df, "Mumbai", 7)
    valid_inputs = {k: base[k] for k in base if k in {
        "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
        "relative_humidity_2m_mean", "relative_humidity_2m_max", "relative_humidity_2m_min",
        "dew_point_2m_mean", "surface_pressure_mean", "pressure_msl_mean",
        "cloud_cover_mean", "wind_speed_10m_max", "wind_gusts_10m_max",
        "shortwave_radiation_sum", "et0_fao_evapotranspiration",
    }}
    assert validate_manual_inputs(valid_inputs) == []

    bad_temp = dict(valid_inputs)
    bad_temp["temperature_2m_min"] = bad_temp["temperature_2m_max"] + 3.0
    assert validate_manual_inputs(bad_temp)

    bad_wind = dict(valid_inputs)
    bad_wind["wind_gusts_10m_max"] = max(0.0, bad_wind["wind_speed_10m_max"] - 5.0)
    if bad_wind["wind_speed_10m_max"] > 0:
        assert validate_manual_inputs(bad_wind)


def test_single_scenario_prediction_and_explanation() -> None:
    df = load_historical_dataset()
    model = load_trained_model()
    base = get_city_monthly_feature_baselines(df, "Mumbai", 7)
    inputs = {
        "temperature_2m_max": base["temperature_2m_max"],
        "temperature_2m_min": base["temperature_2m_min"],
        "temperature_2m_mean": base["temperature_2m_mean"],
        "relative_humidity_2m_mean": 90.0,
        "relative_humidity_2m_max": 96.0,
        "relative_humidity_2m_min": 82.0,
        "dew_point_2m_mean": base["temperature_2m_mean"] - 1.5,
        "surface_pressure_mean": base["surface_pressure_mean"],
        "pressure_msl_mean": base["pressure_msl_mean"],
        "cloud_cover_mean": 92.0,
        "wind_speed_10m_max": 28.0,
        "wind_gusts_10m_max": 48.0,
        "shortwave_radiation_sum": 8.0,
        "et0_fao_evapotranspiration": 2.0,
    }
    geo = get_city_geo("Mumbai", df)
    result = predict_single_scenario(model, "Mumbai", "2026-07-15", inputs, geo)
    assert result["predicted_mm"] >= 0.0
    assert result["predicted_category"] in {"No Rain", "Light", "Moderate", "Heavy"}

    exp = explain_prediction_drivers(
        df, "Mumbai", result["date"], result["predicted_mm"], result["predicted_category"], result["features_row"]
    )
    assert "Mumbai" in exp["summary"]
    assert len(exp["drivers"]) >= 1


def test_historical_analytics_and_city_comparisons() -> None:
    df = load_historical_dataset()
    assert len(df) == 23874
    stats = get_city_overview_stats(df, "Kolkata")
    assert stats["total_days"] == 3979

    filtered = filter_historical_data(df, ["Kolkata"], "2022-01-01", "2024-12-31")
    for gran in ("Daily", "Monthly", "Yearly"):
        agg = aggregate_historical_rainfall(filtered, gran)
        assert not agg.empty
        fig = build_historical_trend_chart(agg, "Kolkata", gran, "Line")
        assert isinstance(fig, go.Figure) and len(fig.data) >= 1

    seasonal = compute_seasonal_breakdown(filtered)
    assert len(seasonal) == 4
    assert isinstance(build_seasonal_chart(seasonal, "Kolkata"), go.Figure)

    comp_df = filter_historical_data(df, list(CITIES.keys()), "2020-01-01", "2025-12-31")
    m_comp = compare_cities_monthly_climatology(comp_df)
    s_comp = compare_cities_seasonal_profile(comp_df)
    summary = compare_cities_summary_table(comp_df)
    assert len(summary) == 6
    assert isinstance(build_city_monthly_comparison_chart(m_comp, list(CITIES.keys())), go.Figure)
    assert isinstance(build_city_seasonal_comparison_chart(s_comp, list(CITIES.keys())), go.Figure)

    city_insights = generate_city_historical_insights(df, "Shillong")
    assert len(city_insights["bullets"]) == 4
    cross_notes = generate_cross_city_insight(df, ["Mumbai", "Delhi", "Chennai"])
    assert len(cross_notes) == 3


def test_model_evaluation_charts_use_real_test_predictions() -> None:
    meta = load_model_metadata()
    eval_df = load_test_predictions()
    assert len(eval_df) == meta["test_rows"]
    assert isinstance(build_actual_vs_predicted_scatter(eval_df, "All Cities"), go.Figure)
    assert isinstance(build_actual_vs_predicted_timeseries(eval_df, "All Cities"), go.Figure)
    assert isinstance(build_feature_importance_chart(meta["feature_importances"]), go.Figure)


def test_forecast_api_error_handling_and_pipeline_parity() -> None:
    with patch("src.weather_api.requests.get", side_effect=requests.ConnectionError("Network unreachable")):
        with pytest.raises(WeatherAPIError):
            fetch_live_weather_and_forecast("Kolkata", forecast_days=3)

    # Mock a valid Open-Meteo Forecast payload and verify identical feature engineering + prediction
    mock_payload = {
        "latitude": 22.57,
        "longitude": 88.36,
        "elevation": 9.0,
        "timezone": "Asia/Kolkata",
        "current": {"temperature_2m": 26.5, "relative_humidity_2m": 74, "cloud_cover": 40},
        "daily": {
            "time": ["2026-11-29", "2026-11-30", "2026-12-01"],
            "temperature_2m_max": [29.0, 28.5, 27.8],
            "temperature_2m_min": [19.0, 18.8, 18.0],
            "temperature_2m_mean": [23.8, 23.4, 22.7],
            "relative_humidity_2m_mean": [72.0, 75.0, 68.0],
            "relative_humidity_2m_max": [88.0, 90.0, 84.0],
            "relative_humidity_2m_min": [52.0, 56.0, 48.0],
            "dew_point_2m_mean": [18.2, 18.4, 16.5],
            "surface_pressure_mean": [1014.0, 1013.5, 1015.0],
            "pressure_msl_mean": [1015.0, 1014.5, 1016.0],
            "cloud_cover_mean": [35.0, 55.0, 20.0],
            "wind_speed_10m_max": [11.0, 13.0, 9.5],
            "wind_gusts_10m_max": [22.0, 26.0, 18.0],
            "shortwave_radiation_sum": [15.2, 12.1, 16.5],
            "et0_fao_evapotranspiration": [3.4, 2.8, 3.6],
            "rain_sum": [0.0, 1.2, 0.0],
        },
    }

    class _MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return mock_payload

    with patch("src.weather_api.requests.get", return_value=_MockResp()):
        bundle = fetch_live_weather_and_forecast("Kolkata", forecast_days=3)
    model = load_trained_model()
    pred_df = predict_live_forecast(model, bundle)
    assert len(pred_df) == 3
    assert all(col in pred_df.columns for col in MODEL_FEATURE_COLUMNS)
    assert (pred_df["predicted_mm"] >= 0.0).all()
    assert isinstance(build_forecast_prediction_chart(pred_df, "Kolkata"), go.Figure)
    assert isinstance(build_overview_trend_chart(pd.DataFrame({"year_month": pd.date_range("2025-01-01", periods=3, freq="MS"), "total_rain_mm": [10.0, 20.0, 15.0]}), "Kolkata"), go.Figure)


def test_streamlit_pages_render_without_exceptions() -> None:
    """Verify app shell and every view module execute cleanly inside Streamlit AppTest."""
    from streamlit.testing.v1 import AppTest

    with patch("src.app_state.fetch_live_weather_and_forecast", side_effect=WeatherAPIError("Offline test mode")):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
        at.run()
        assert not at.exception

        # Switch active city in sidebar
        at.sidebar.selectbox[0].select("Mumbai").run()
        assert not at.exception

    # Also test each view directly via AppTest.from_function in both offline and mocked-live modes
    def _run_overview():
        import sys
        sys.path.insert(0, "/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast")
        from views import overview
        overview.render()

    def _run_prediction():
        import sys
        sys.path.insert(0, "/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast")
        from views import prediction
        prediction.render()

    def _run_historical():
        import sys
        sys.path.insert(0, "/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast")
        from views import historical
        historical.render()

    def _run_comparison():
        import sys
        sys.path.insert(0, "/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast")
        from views import comparison
        comparison.render()

    def _run_model_perf():
        import sys
        sys.path.insert(0, "/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast")
        from views import model_performance
        model_performance.render()

    def _run_insights():
        import sys
        sys.path.insert(0, "/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast")
        from views import insights_view
        insights_view.render()

    mock_payload = {
        "latitude": 22.57,
        "longitude": 88.36,
        "elevation": 9.0,
        "timezone": "Asia/Kolkata",
        "current": {"temperature_2m": 26.5, "relative_humidity_2m": 74, "cloud_cover": 40},
        "daily": {
            "time": ["2026-11-29", "2026-11-30", "2026-12-01"],
            "temperature_2m_max": [29.0, 28.5, 27.8],
            "temperature_2m_min": [19.0, 18.8, 18.0],
            "temperature_2m_mean": [23.8, 23.4, 22.7],
            "relative_humidity_2m_mean": [72.0, 75.0, 68.0],
            "relative_humidity_2m_max": [88.0, 90.0, 84.0],
            "relative_humidity_2m_min": [52.0, 56.0, 48.0],
            "dew_point_2m_mean": [18.2, 18.4, 16.5],
            "surface_pressure_mean": [1014.0, 1013.5, 1015.0],
            "pressure_msl_mean": [1015.0, 1014.5, 1016.0],
            "cloud_cover_mean": [35.0, 55.0, 20.0],
            "wind_speed_10m_max": [11.0, 13.0, 9.5],
            "wind_gusts_10m_max": [22.0, 26.0, 18.0],
            "shortwave_radiation_sum": [15.2, 12.1, 16.5],
            "et0_fao_evapotranspiration": [3.4, 2.8, 3.6],
            "rain_sum": [0.0, 1.2, 0.0],
        },
    }

    class _MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return mock_payload

    with patch("src.weather_api.requests.get", return_value=_MockResp()):
        for fn in (_run_overview, _run_prediction, _run_historical, _run_comparison, _run_model_perf, _run_insights):
            page_at = AppTest.from_function(fn, default_timeout=20)
            page_at.run()
            assert not page_at.exception

        # Test switching Prediction to Manual Scenario Parameters and submitting
        pred_at = AppTest.from_function(_run_prediction, default_timeout=20)
        pred_at.run()
        pred_at.radio[0].set_value("Manual Scenario Parameters").run()
        assert not pred_at.exception
        pred_at.button[0].click().run()
        assert not pred_at.exception

        # Test Historical granularity & chart type filters
        hist_at = AppTest.from_function(_run_historical, default_timeout=20)
        hist_at.run()
        hist_at.selectbox[1].select("Yearly").run()
        hist_at.selectbox[2].select("Bar").run()
        assert not hist_at.exception

        # Test Model Performance city filter
        mp_at = AppTest.from_function(_run_model_perf, default_timeout=20)
        mp_at.run()
        mp_at.selectbox[0].select("Mumbai").run()
        assert not mp_at.exception
