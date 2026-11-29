"""Overview Dashboard page for RainCast."""

from __future__ import annotations

import streamlit as st

from src.analytics import get_city_overview_stats, get_recent_monthly_trend
from src.app_state import get_historical_df, get_live_forecast_cached, get_model
from src.charts import build_overview_trend_chart
from src.predictor import predict_live_forecast
from src.ui_theme import render_metric_card, render_notice, render_page_header, render_section_header


def render() -> None:
    df = get_historical_df()
    model = get_model()
    city = st.session_state.get("selected_city", "Kolkata")
    stats = get_city_overview_stats(df, city)

    render_page_header(
        f"{city} — Overview",
        f"{stats['region']} · Genuine ERA5 historical baseline ({stats['date_start']} to {stats['date_end']}) paired with live forecast ML inference.",
    )

    # Top summary strip: 4 balanced cards without overcrowding
    forecast_bundle, api_error = get_live_forecast_cached(city, forecast_days=7)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(
            "Selected Location",
            city,
            f"{stats['total_days']:,} historical daily records",
        )

    with col2:
        if forecast_bundle and forecast_bundle.get("current"):
            cur = forecast_bundle["current"]
            temp = cur.get("temperature_2m")
            rh = cur.get("relative_humidity_2m")
            clouds = cur.get("cloud_cover")
            temp_str = f"{temp:.1f} °C" if temp is not None else "N/A"
            sub_parts = []
            if rh is not None:
                sub_parts.append(f"{rh:.0f}% RH")
            if clouds is not None:
                sub_parts.append(f"{clouds:.0f}% cloud")
            render_metric_card(
                "Current Conditions",
                temp_str,
                " · ".join(sub_parts) if sub_parts else "Live Open-Meteo snapshot",
            )
        else:
            render_metric_card(
                "Current Conditions",
                "Unavailable",
                "Live Open-Meteo feed offline",
            )

    with col3:
        if forecast_bundle is not None:
            pred_df = predict_live_forecast(model, forecast_bundle)
            next_row = pred_df.iloc[0]
            render_metric_card(
                "Latest ML Prediction",
                f"{next_row['predicted_mm']:.2f} mm",
                f"Forecast input date: {next_row['date']}",
                badge=str(next_row["predicted_category"]),
            )
        else:
            render_metric_card(
                "Latest ML Prediction",
                "Offline",
                "Use Manual Mode on Prediction page",
            )

    with col4:
        render_metric_card(
            "Mean Annual Rain",
            f"{stats['mean_annual_mm']:,.0f} mm",
            f"{stats['rainy_day_pct']:.1f}% rainy days (>= 0.1 mm)",
        )

    if api_error:
        render_notice(
            f"Live weather API notice: {api_error}. Historical analytics and manual ML predictions remain fully available."
        )

    # Section 2: Key Historical Rainfall Statistics
    render_section_header("Historical Rainfall Highlights")
    s1, s2, s3 = st.columns(3)
    with s1:
        render_metric_card(
            "Mean Daily Rainfall",
            f"{stats['mean_daily_mm']:.2f} mm",
            f"Mean temp {stats['mean_temp_c']:.1f} °C · Humidity {stats['mean_humidity_pct']:.1f}%",
        )
    with s2:
        render_metric_card(
            "Peak Observed Day",
            f"{stats['max_daily_mm']:.1f} mm",
            f"Recorded on {stats['max_daily_date']}",
        )
    with s3:
        render_metric_card(
            "Dominant Wet Season",
            stats["dominant_season"],
            f"{stats['heavy_rain_days']} heavy-rain days (>= 64.5 mm) in archive",
        )

    # Section 3: Compact 24-month historical trend preview
    render_section_header("Recent Rainfall Trend Preview")
    monthly_preview = get_recent_monthly_trend(df, city, months=24)
    fig = build_overview_trend_chart(monthly_preview, city)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
