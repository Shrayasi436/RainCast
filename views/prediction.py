"""ML-Based Rainfall Prediction page for RainCast."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from config.settings import CITIES, RAINFALL_CATEGORIES
from src.analytics import get_city_monthly_feature_baselines
from src.app_state import get_historical_df, get_live_forecast_cached, get_model
from src.charts import build_forecast_prediction_chart
from src.insights import explain_prediction_drivers
from src.predictor import get_city_geo, predict_live_forecast, predict_single_scenario
from src.ui_theme import (
    category_badge_html,
    render_metric_card,
    render_notice,
    render_page_header,
    render_section_header,
)


def _render_category_reference() -> None:
    rows = [
        {
            "Category": label,
            "Daily Threshold (mm)": f"< {high} mm" if low == 0 else (f">= {low} mm" if high == float("inf") else f"{low} – {high - 0.1:.1f} mm"),
        }
        for label, low, high in RAINFALL_CATEGORIES
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render() -> None:
    df = get_historical_df()
    model = get_model()
    city_names = list(CITIES.keys())
    default_city = st.session_state.get("selected_city", city_names[0])

    render_page_header(
        "ML Rainfall Prediction",
        "Estimate daily rainfall in millimetres using the trained Random Forest Regressor with either live Open-Meteo forecast parameters or manual atmospheric inputs.",
    )

    ctrl_col1, ctrl_col2 = st.columns([1, 2])
    with ctrl_col1:
        def _on_pred_city_change() -> None:
            chosen = st.session_state["pred_city_select"]
            st.session_state["selected_city"] = chosen
            st.session_state["sidebar_city_select"] = chosen

        city = st.selectbox(
            "Location",
            city_names,
            index=city_names.index(default_city) if default_city in city_names else 0,
            key="pred_city_select",
            on_change=_on_pred_city_change,
        )
    with ctrl_col2:
        mode = st.radio(
            "Atmospheric Input Source",
            ["Live Forecast API (Open-Meteo)", "Manual Scenario Parameters"],
            horizontal=True,
        )

    if mode == "Live Forecast API (Open-Meteo)":
        horizon = st.slider("Forecast Horizon (Days)", min_value=3, max_value=7, value=7)
        forecast_bundle, api_error = get_live_forecast_cached(city, forecast_days=horizon)

        if api_error or forecast_bundle is None:
            st.error(
                f"Live forecast retrieval failed for {city}: {api_error or 'Unknown error'}. "
                "Switch to 'Manual Scenario Parameters' above to test the ML model offline."
            )
            return

        pred_df = predict_live_forecast(model, forecast_bundle)
        selected_date = st.selectbox(
            "Inspect Forecast Date",
            pred_df["date"].tolist(),
            index=0,
        )
        sel_row = pred_df.loc[pred_df["date"] == selected_date].iloc[0]

        render_section_header(f"Prediction Result — {city} ({selected_date})")
        r1, r2, r3 = st.columns(3)
        with r1:
            render_metric_card(
                "Predicted Rainfall",
                f"{sel_row['predicted_mm']:.2f} mm",
                "Random Forest ML output from forecast inputs",
                badge=str(sel_row["predicted_category"]),
            )
        with r2:
            nwp_ref = sel_row.get("api_rain_sum")
            nwp_text = f"{float(nwp_ref):.2f} mm" if pd.notna(nwp_ref) else "N/A"
            render_metric_card(
                "Open-Meteo NWP Reference",
                nwp_text,
                "Shown for comparison only (never used as model input)",
            )
        with r3:
            render_metric_card(
                "Key Forecast Conditions",
                f"{sel_row['relative_humidity_2m_mean']:.0f}% RH · {sel_row['cloud_cover_mean']:.0f}% Cloud",
                f"Temp {sel_row['temperature_2m_min']:.1f}–{sel_row['temperature_2m_max']:.1f} °C · Rad {sel_row['shortwave_radiation_sum']:.1f} MJ/m²",
            )

        explanation = explain_prediction_drivers(
            df, city, str(selected_date), float(sel_row["predicted_mm"]), str(sel_row["predicted_category"]), sel_row
        )
        with st.container(border=True):
            st.markdown(f"**Model Explanation:** {explanation['summary']}")
            for driver in explanation["drivers"]:
                st.markdown(f"- {driver}")

        render_section_header(f"{horizon}-Day Forecast Rainfall Trajectory")
        st.plotly_chart(
            build_forecast_prediction_chart(pred_df, city),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        display_cols = [
            "date",
            "predicted_mm",
            "predicted_category",
            "temperature_2m_min",
            "temperature_2m_max",
            "relative_humidity_2m_mean",
            "cloud_cover_mean",
            "pressure_msl_mean",
            "shortwave_radiation_sum",
            "wind_gusts_10m_max",
        ]
        table_df = pred_df[display_cols].rename(
            columns={
                "date": "Date",
                "predicted_mm": "ML Prediction (mm)",
                "predicted_category": "Category",
                "temperature_2m_min": "Min Temp (°C)",
                "temperature_2m_max": "Max Temp (°C)",
                "relative_humidity_2m_mean": "Mean RH (%)",
                "cloud_cover_mean": "Cloud Cover (%)",
                "pressure_msl_mean": "MSL Pressure (hPa)",
                "shortwave_radiation_sum": "Solar Rad (MJ/m²)",
                "wind_gusts_10m_max": "Max Gusts (km/h)",
            }
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        render_notice(
            "Note: Live future predictions combine the trained Random Forest model with Open-Meteo Forecast API atmospheric variables. "
            "Historical out-of-time R² (reported on Model Performance) reflects model fit on ERA5 historical conditions and does not measure multi-day NWP forecast uncertainty."
        )

    else:
        render_section_header("Manual Atmospheric Parameters")
        top_c1, top_c2 = st.columns([1, 2])
        with top_c1:
            target_date = st.date_input("Scenario Date", value=date.today())
        with top_c2:
            st.markdown(
                "<div style='padding-top: 1.65rem; font-size: 0.86rem; color: #5A6572;'>"
                "Defaults below are populated from the selected city's genuine historical monthly averages for the chosen date's month."
                "</div>",
                unsafe_allow_html=True,
            )

        baselines = get_city_monthly_feature_baselines(df, city, target_date.month)

        with st.form(f"manual_prediction_form_{city}_{target_date.month}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Temperature & Dew Point**")
                t_min = st.number_input("Min Temp (°C)", min_value=-15.0, max_value=45.0, value=float(baselines["temperature_2m_min"]), step=0.5)
                t_mean = st.number_input("Mean Temp (°C)", min_value=-12.0, max_value=50.0, value=float(baselines["temperature_2m_mean"]), step=0.5)
                t_max = st.number_input("Max Temp (°C)", min_value=-10.0, max_value=55.0, value=float(baselines["temperature_2m_max"]), step=0.5)
                dew = st.number_input("Mean Dew Point (°C)", min_value=-25.0, max_value=38.0, value=float(baselines["dew_point_2m_mean"]), step=0.5)

            with c2:
                st.markdown("**Humidity & Cloud Cover**")
                rh_min = st.number_input("Min Humidity (%)", min_value=0.0, max_value=100.0, value=float(baselines["relative_humidity_2m_min"]), step=1.0)
                rh_mean = st.number_input("Mean Humidity (%)", min_value=0.0, max_value=100.0, value=float(baselines["relative_humidity_2m_mean"]), step=1.0)
                rh_max = st.number_input("Max Humidity (%)", min_value=0.0, max_value=100.0, value=float(baselines["relative_humidity_2m_max"]), step=1.0)
                clouds = st.number_input("Mean Cloud Cover (%)", min_value=0.0, max_value=100.0, value=float(baselines["cloud_cover_mean"]), step=1.0)

            with c3:
                st.markdown("**Pressure, Wind & Radiation**")
                p_surf = st.number_input("Surface Pressure (hPa)", min_value=700.0, max_value=1060.0, value=float(baselines["surface_pressure_mean"]), step=0.5)
                p_msl = st.number_input("MSL Pressure (hPa)", min_value=940.0, max_value=1060.0, value=float(baselines["pressure_msl_mean"]), step=0.5)
                wind = st.number_input("Max Wind Speed (km/h)", min_value=0.0, max_value=160.0, value=float(baselines["wind_speed_10m_max"]), step=1.0)
                gusts = st.number_input("Max Wind Gusts (km/h)", min_value=0.0, max_value=220.0, value=float(baselines["wind_gusts_10m_max"]), step=1.0)
                rad = st.number_input("Shortwave Radiation (MJ/m²)", min_value=0.0, max_value=40.0, value=float(baselines["shortwave_radiation_sum"]), step=0.5)
                et0 = st.number_input("Reference Evapotranspiration (mm)", min_value=0.0, max_value=15.0, value=float(baselines["et0_fao_evapotranspiration"]), step=0.2)

            submitted = st.form_submit_button("Predict Rainfall", type="primary")

        if submitted:
            manual_inputs = {
                "temperature_2m_max": t_max,
                "temperature_2m_min": t_min,
                "temperature_2m_mean": t_mean,
                "relative_humidity_2m_mean": rh_mean,
                "relative_humidity_2m_max": rh_max,
                "relative_humidity_2m_min": rh_min,
                "dew_point_2m_mean": dew,
                "surface_pressure_mean": p_surf,
                "pressure_msl_mean": p_msl,
                "cloud_cover_mean": clouds,
                "wind_speed_10m_max": wind,
                "wind_gusts_10m_max": gusts,
                "shortwave_radiation_sum": rad,
                "et0_fao_evapotranspiration": et0,
            }
            geo = get_city_geo(city, df)
            try:
                result = predict_single_scenario(model, city, target_date, manual_inputs, geo)
            except ValueError as err:
                st.error(f"Invalid atmospheric inputs: {err}")
            else:
                render_section_header("Scenario Prediction Output")
                o1, o2 = st.columns([1, 2])
                with o1:
                    render_metric_card(
                        "Estimated Daily Rainfall",
                        f"{result['predicted_mm']:.2f} mm",
                        f"{city} · {result['date']}",
                        badge=result["predicted_category"],
                    )
                with o2:
                    exp = explain_prediction_drivers(
                        df,
                        city,
                        result["date"],
                        result["predicted_mm"],
                        result["predicted_category"],
                        result["features_row"],
                    )
                    st.markdown(
                        f"<div class='rc-card'><strong>Driver Analysis</strong><br/>{exp['summary']}<ul class='rc-bullet-list'>"
                        + "".join(f"<li>{d}</li>" for d in exp["drivers"])
                        + "</ul></div>",
                        unsafe_allow_html=True,
                    )

        with st.expander("Rainfall Category Thresholds (IMD Daily Reference)"):
            _render_category_reference()
