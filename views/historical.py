"""Historical Rainfall Analysis page for RainCast."""

from __future__ import annotations

import streamlit as st

from config.settings import CITIES
from src.analytics import (
    aggregate_historical_rainfall,
    compute_seasonal_breakdown,
    filter_historical_data,
)
from src.app_state import get_historical_df
from src.charts import build_historical_trend_chart, build_seasonal_chart
from src.ui_theme import render_metric_card, render_page_header, render_section_header


def render() -> None:
    df = get_historical_df()
    city_names = list(CITIES.keys())
    default_city = st.session_state.get("selected_city", city_names[0])

    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    render_page_header(
        "Historical Rainfall Analysis",
        f"Explore genuine daily, monthly, yearly, and seasonal ERA5 rainfall patterns ({min_date} to {max_date}).",
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.1, 1.3, 1.0, 0.9])
        with f1:
            def _on_hist_city_change() -> None:
                chosen = st.session_state["hist_city_select"]
                st.session_state["selected_city"] = chosen
                st.session_state["sidebar_city_select"] = chosen

            city = st.selectbox(
                "City",
                city_names,
                index=city_names.index(default_city) if default_city in city_names else 0,
                key="hist_city_select",
                on_change=_on_hist_city_change,
            )
        with f2:
            date_range = st.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
        with f3:
            granularity = st.selectbox("Aggregation", ["Monthly", "Daily", "Yearly"], index=0)
        with f4:
            chart_style = st.selectbox("Chart Type", ["Line", "Bar"], index=0)

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.info("Please select both a start date and an end date to display historical rainfall analytics.")
        return

    start_dt, end_dt = date_range
    if start_dt > end_dt:
        st.error("Start date must be on or before end date.")
        return

    filtered = filter_historical_data(df, [city], start_dt, end_dt)
    if filtered.empty:
        st.warning("No historical records found in the selected date window.")
        return

    # Period KPIs
    total_rain = float(filtered["rain_sum"].sum())
    mean_daily = float(filtered["rain_sum"].mean())
    rainy_days = int((filtered["rain_sum"] >= 0.1).sum())
    rainy_pct = float((filtered["rain_sum"] >= 0.1).mean() * 100.0)
    peak_idx = filtered["rain_sum"].idxmax()
    peak_val = float(filtered.loc[peak_idx, "rain_sum"])
    peak_date = filtered.loc[peak_idx, "date"].strftime("%Y-%m-%d")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Period Total", f"{total_rain:,.1f} mm", f"{len(filtered):,} days selected")
    with k2:
        render_metric_card("Mean Daily Rainfall", f"{mean_daily:.2f} mm", f"{start_dt} to {end_dt}")
    with k3:
        render_metric_card("Rainy Days", f"{rainy_days:,}", f"{rainy_pct:.1f}% of selected days")
    with k4:
        render_metric_card("Peak Single Day", f"{peak_val:.1f} mm", f"Observed on {peak_date}")

    # Main trend chart
    render_section_header(f"{granularity} Rainfall Trend")
    agg_df = aggregate_historical_rainfall(filtered, granularity)
    st.plotly_chart(
        build_historical_trend_chart(agg_df, city, granularity, chart_style=chart_style),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # Seasonal Breakdown Section
    render_section_header("Seasonal Rainfall Comparison")
    seasonal_df = compute_seasonal_breakdown(filtered)
    s_left, s_right = st.columns([1.25, 1.0])
    with s_left:
        st.plotly_chart(
            build_seasonal_chart(seasonal_df, city),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with s_right:
        disp_seasonal = seasonal_df.rename(
            columns={
                "season": "Season",
                "total_rain_mm": "Cumulative (mm)",
                "mean_daily_mm": "Mean Daily (mm)",
                "rainy_day_pct": "Rainy Days (%)",
                "mean_humidity": "Mean RH (%)",
                "days": "Days",
            }
        )
        st.dataframe(disp_seasonal, use_container_width=True, hide_index=True)

    # Data table & export
    with st.expander(f"Inspect Aggregated {granularity} Data & Export CSV"):
        st.dataframe(agg_df.tail(250), use_container_width=True, hide_index=True)
        st.download_button(
            label=f"Download {city} {granularity} CSV",
            data=agg_df.to_csv(index=False).encode("utf-8"),
            file_name=f"raincast_{city.lower()}_{granularity.lower()}.csv",
            mime="text/csv",
        )
