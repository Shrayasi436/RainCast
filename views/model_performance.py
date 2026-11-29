"""Model Performance & Accuracy evaluation page for RainCast."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import CITIES
from src.app_state import get_model_metadata, get_test_predictions_df
from src.charts import (
    build_actual_vs_predicted_scatter,
    build_actual_vs_predicted_timeseries,
    build_feature_importance_chart,
)
from src.ui_theme import render_metric_card, render_notice, render_page_header, render_section_header


def render() -> None:
    meta = get_model_metadata()
    eval_df = get_test_predictions_df()
    selected_metrics = meta["selected_metrics"]

    render_page_header(
        "Model Performance & Accuracy",
        "Honest out-of-time evaluation on genuine ERA5 historical test records (2024–2026), separated strictly from live NWP forecast uncertainty.",
    )

    render_notice(
        "Evaluation Scope Notice: Metrics below measure out-of-time generalization on held-out ERA5 historical atmospheric observations "
        f"({meta['test_date_range'][0]} to {meta['test_date_range'][1]}). They quantify ML model accuracy given observed atmospheric conditions—"
        "not multi-day future forecast accuracy, which also depends on Open-Meteo NWP forecast error."
    )

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card(
            "Selected Algorithm",
            meta["selected_model"],
            f"Train: {meta['train_rows']:,} rows ({meta['train_date_range'][0][:4]}–{meta['train_date_range'][1][:4]})",
        )
    with k2:
        render_metric_card(
            "Test MAE",
            f"{selected_metrics['mae']:.2f} mm",
            f"Rainy-day MAE: {selected_metrics['rainy_day_mae']:.2f} mm",
        )
    with k3:
        render_metric_card(
            "Test RMSE",
            f"{selected_metrics['rmse']:.2f} mm",
            f"Out-of-time test rows: {meta['test_rows']:,}",
        )
    with k4:
        render_metric_card(
            "Historical Test R²",
            f"{selected_metrics['r2']:.4f}",
            f"Category Accuracy: {selected_metrics['category_accuracy'] * 100:.1f}%",
        )

    # Candidate model comparison
    render_section_header("Chronological Model Benchmark")
    comp_df = pd.DataFrame(meta["candidate_comparison"]).rename(
        columns={
            "model_name": "Candidate Model",
            "mae": "MAE (mm)",
            "rmse": "RMSE (mm)",
            "r2": "R²",
            "rainy_day_mae": "Rainy-Day MAE (mm)",
            "rainy_day_rmse": "Rainy-Day RMSE (mm)",
            "category_accuracy": "Category Accuracy",
            "category_macro_f1": "Category Macro-F1",
        }
    )
    comp_df["Category Accuracy"] = (comp_df["Category Accuracy"] * 100).round(2).astype(str) + "%"
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Actual vs Predicted interactive filter
    render_section_header("Actual vs. Predicted Rainfall (Test Split 2024–2026)")
    filter_choice = st.selectbox("Filter Evaluation Scope", ["All Cities"] + list(CITIES.keys()))

    if filter_choice == "All Cities":
        scoped_eval = eval_df
        scope_metrics = selected_metrics
    else:
        scoped_eval = eval_df.loc[eval_df["city"] == filter_choice]
        scope_metrics = meta["per_city_test_metrics"][filter_choice]

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_metric_card("Scope MAE", f"{scope_metrics['mae']:.2f} mm", f"Samples: {len(scoped_eval):,}")
    with s2:
        render_metric_card("Scope RMSE", f"{scope_metrics['rmse']:.2f} mm", f"Rainy-day RMSE: {scope_metrics['rainy_day_rmse']:.2f} mm")
    with s3:
        render_metric_card("Scope Test R²", f"{scope_metrics['r2']:.4f}", "Held-out ERA5 evaluation")
    with s4:
        render_metric_card(
            "Category Alignment",
            f"{scope_metrics['category_accuracy'] * 100:.1f}%",
            f"Macro-F1: {scope_metrics['category_macro_f1']:.3f}",
        )

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            build_actual_vs_predicted_scatter(scoped_eval, filter_choice),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with c_right:
        st.plotly_chart(
            build_actual_vs_predicted_timeseries(scoped_eval, filter_choice),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # Feature Importances & Viva Methodology
    render_section_header("Feature Importance & Methodology Notes")
    f_col, n_col = st.columns([1.25, 1.0])
    with f_col:
        st.plotly_chart(
            build_feature_importance_chart(meta["feature_importances"], top_n=12),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with n_col:
        st.markdown(
            f"""
            <div class="rc-card">
                <strong>Why This Pipeline Is Methodologically Sound</strong>
                <ul class="rc-bullet-list">
                    <li><strong>Chronological Split:</strong> Training on {meta['train_date_range'][0][:4]}–{meta['train_date_range'][1][:4]} and testing on {meta['test_date_range'][0][:4]}–{meta['test_date_range'][1][:4]} avoids temporal autocorrelation leakage across adjacent weather days.</li>
                    <li><strong>Zero Target Leakage:</strong> Post-hoc rain indicators (<code>precipitation_hours</code>, <code>precipitation_sum</code>, <code>weather_code</code>) are excluded.</li>
                    <li><strong>Why R² Is {selected_metrics['r2']:.2f} (Not 0.99):</strong> Daily rainfall is zero-inflated and highly skewed by localized convective storms. Random Forest captures synoptic and seasonal humidity/radiation regimes reliably while remaining conservative on rare cloudburst spikes.</li>
                    <li><strong>Per-City Contrast:</strong> Monsoon-driven coastal cities like Mumbai (R² {meta['per_city_test_metrics']['Mumbai']['r2']:.2f}) exhibit stronger synoptic predictability than convective inland regimes like Delhi (R² {meta['per_city_test_metrics']['Delhi']['r2']:.2f}).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
