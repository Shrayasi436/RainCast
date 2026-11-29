"""Deterministic, data-grounded AI Weather Insights page for RainCast."""

from __future__ import annotations

import streamlit as st

from config.settings import CITIES
from src.app_state import get_historical_df, get_live_forecast_cached, get_model
from src.insights import (
    explain_prediction_drivers,
    generate_city_historical_insights,
    generate_cross_city_insight,
)
from src.predictor import predict_live_forecast
from src.ui_theme import render_metric_card, render_notice, render_page_header, render_section_header


def render() -> None:
    df = get_historical_df()
    model = get_model()
    city_names = list(CITIES.keys())
    default_city = st.session_state.get("selected_city", city_names[0])

    render_page_header(
        "AI Weather Insights",
        "Deterministic, data-grounded summaries of historical rainfall regimes and plain-language explanations of ML predictions.",
    )

    def _on_insights_city_change() -> None:
        chosen = st.session_state["insights_city_select"]
        st.session_state["selected_city"] = chosen
        st.session_state["sidebar_city_select"] = chosen

    city = st.selectbox(
        "Select City for Analysis",
        city_names,
        index=city_names.index(default_city) if default_city in city_names else 0,
        key="insights_city_select",
        on_change=_on_insights_city_change,
    )

    city_insights = generate_city_historical_insights(df, city)
    m = city_insights["metrics"]

    with st.container(border=True):
        st.markdown(f"### {city_insights['headline']}")
        for item in city_insights["bullets"]:
            st.markdown(f"- {item}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Wettest Complete Year", str(m["wettest_year"]), f"{m['wettest_mm']:,.1f} mm annual total")
    with c2:
        render_metric_card("Driest Complete Year", str(m["driest_year"]), f"{m['driest_mm']:,.1f} mm annual total")
    with c3:
        render_metric_card("Peak Climatology Month", m["peak_month"], f"{m['peak_month_mm']:,.1f} mm monthly avg")
    with c4:
        render_metric_card("Driest Climatology Month", m["dry_month"], f"{m['dry_month_mm']:,.1f} mm monthly avg")

    # Plain-language explanation of the latest forecast ML prediction
    render_section_header(f"Plain-Language Forecast Prediction Explainer — {city}")
    forecast_bundle, api_error = get_live_forecast_cached(city, forecast_days=7)

    if api_error or forecast_bundle is None:
        render_notice(
            f"Live forecast insights are unavailable because Open-Meteo Forecast API could not be reached ({api_error}). "
            "Historical insights above remain computed directly from local ERA5 records."
        )
    else:
        pred_df = predict_live_forecast(model, forecast_bundle)
        selected_date = st.selectbox(
            "Select Forecast Day to Explain",
            pred_df["date"].tolist(),
            index=0,
            key="insights_forecast_date",
        )
        row = pred_df.loc[pred_df["date"] == selected_date].iloc[0]
        exp = explain_prediction_drivers(
            df,
            city,
            str(selected_date),
            float(row["predicted_mm"]),
            str(row["predicted_category"]),
            row,
        )
        with st.container(border=True):
            st.markdown(f"**{exp['summary']}**")
            for drv in exp["drivers"]:
                st.markdown(f"- {drv}")

    # Cross-city cohort synthesis
    render_section_header("Six-City Cohort Synthesis")
    cohort_notes = generate_cross_city_insight(df, city_names)
    with st.container(border=True):
        for note in cohort_notes:
            st.markdown(f"- {note}")
