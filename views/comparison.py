"""Location Comparison page for RainCast."""

from __future__ import annotations

import streamlit as st

from config.settings import CITIES
from src.analytics import (
    compare_cities_monthly_climatology,
    compare_cities_seasonal_profile,
    compare_cities_summary_table,
    filter_historical_data,
)
from src.app_state import get_historical_df
from src.charts import build_city_monthly_comparison_chart, build_city_seasonal_comparison_chart
from src.insights import generate_cross_city_insight
from src.ui_theme import render_page_header, render_section_header


def render() -> None:
    df = get_historical_df()
    city_names = list(CITIES.keys())
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    render_page_header(
        "Location Comparison",
        "Compare monthly climatology, seasonal rainfall distributions, and summary metrics across Indian climates.",
    )

    with st.container(border=True):
        c1, c2 = st.columns([1.6, 1.0])
        with c1:
            selected_cities = st.multiselect(
                "Select Cities to Compare",
                city_names,
                default=city_names,
            )
        with c2:
            date_range = st.date_input(
                "Comparison Date Window",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="comp_date_range",
            )

    if len(selected_cities) < 2:
        st.info("Select at least two cities to display comparative rainfall charts.")
        return

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.info("Please select both a start date and an end date.")
        return

    start_dt, end_dt = date_range
    if start_dt > end_dt:
        st.error("Start date must be on or before end date.")
        return

    filtered = filter_historical_data(df, selected_cities, start_dt, end_dt)
    if filtered.empty:
        st.warning("No records match the selected cities and date window.")
        return

    render_section_header("Monthly Rainfall Profiles")
    monthly_comp = compare_cities_monthly_climatology(filtered)
    st.plotly_chart(
        build_city_monthly_comparison_chart(monthly_comp, selected_cities),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    render_section_header("Seasonal Rainfall Comparison")
    seasonal_comp = compare_cities_seasonal_profile(filtered)
    st.plotly_chart(
        build_city_seasonal_comparison_chart(seasonal_comp, selected_cities),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    render_section_header("Comparative City Metrics")
    summary_table = compare_cities_summary_table(filtered)
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

    render_section_header("Key Comparative Observations")
    notes = generate_cross_city_insight(filtered, selected_cities)
    with st.container(border=True):
        for note in notes:
            st.markdown(f"- {note}")
