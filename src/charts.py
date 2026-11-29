"""Reusable, understated Plotly chart builders matching RainCast's editorial light theme."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config.settings import THEME

CITY_PALETTE = [
    "#2C4356",  # Deep storm slate
    "#4A6B82",  # Muted slate blue
    "#7BA7C7",  # Soft powder blue
    "#8C7A6B",  # Warm taupe
    "#5E7D71",  # Muted sage
    "#A18A68",  # Warm ochre-stone
]

CATEGORY_COLORS = {
    "No Rain": THEME["cat_none"],
    "Light": THEME["cat_light"],
    "Moderate": THEME["cat_moderate"],
    "Heavy": THEME["cat_heavy"],
}


def apply_editorial_layout(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 360,
    show_legend: bool = False,
) -> go.Figure:
    """Apply warm-ivory editorial styling with thin gridlines and clean typography."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"family": "Inter, -apple-system, sans-serif", "size": 14, "color": THEME["text_primary"]},
            "x": 0.0,
            "xanchor": "left",
        }
        if title
        else None,
        height=height,
        margin={"l": 16, "r": 16, "t": 44 if title else 20, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, -apple-system, sans-serif", "size": 12, "color": THEME["text_secondary"]},
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": THEME["text_secondary"]},
        },
        hovermode="x unified",
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        showgrid=False,
        linecolor=THEME["border"],
        linewidth=1,
        tickfont={"size": 11, "color": THEME["text_secondary"]},
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        showgrid=True,
        gridcolor=THEME["gridline"],
        gridwidth=1,
        zeroline=False,
        tickfont={"size": 11, "color": THEME["text_secondary"]},
    )
    return fig


def build_overview_trend_chart(monthly_df: pd.DataFrame, city: str) -> go.Figure:
    """Build a subtle 24-month historical rainfall preview curve for the Overview Dashboard."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly_df["year_month"],
            y=monthly_df["total_rain_mm"],
            mode="lines+markers",
            name=f"{city} Monthly Rain",
            line={"color": THEME["accent_slate"], "width": 1.75},
            marker={"size": 4, "color": THEME["accent_slate"]},
            fill="tozeroy",
            fillcolor="rgba(138, 180, 208, 0.16)",
            hovertemplate="%{x|%b %Y}<br>Total: %{y:.1f} mm<extra></extra>",
        )
    )
    return apply_editorial_layout(
        fig,
        title=f"{city} — Recent 24-Month Observed Rainfall (ERA5)",
        yaxis_title="Monthly Total (mm)",
        height=310,
    )


def build_forecast_prediction_chart(forecast_df: pd.DataFrame, city: str) -> go.Figure:
    """Plot 7-day ML-predicted rainfall alongside Open-Meteo NWP reference if available."""
    colors = [CATEGORY_COLORS.get(c, THEME["accent_slate"]) for c in forecast_df["predicted_category"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=forecast_df["date"],
            y=forecast_df["predicted_mm"],
            name="RainCast ML Prediction (mm)",
            marker={"color": colors, "line": {"width": 0}},
            customdata=forecast_df["predicted_category"],
            hovertemplate="%{x}<br>ML Prediction: %{y:.2f} mm (%{customdata})<extra></extra>",
        )
    )
    if "api_rain_sum" in forecast_df.columns and forecast_df["api_rain_sum"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=forecast_df["date"],
                y=forecast_df["api_rain_sum"],
                mode="lines+markers",
                name="Open-Meteo NWP Reference (mm)",
                line={"color": THEME["text_secondary"], "width": 1.4, "dash": "dot"},
                marker={"size": 4},
                hovertemplate="%{x}<br>NWP Reference: %{y:.2f} mm<extra></extra>",
            )
        )
    return apply_editorial_layout(
        fig,
        title=f"{city} — Forecast Period ML Rainfall Estimates",
        yaxis_title="Predicted Rainfall (mm)",
        height=340,
        show_legend=True,
    )


def build_historical_trend_chart(
    agg_df: pd.DataFrame,
    city: str,
    granularity: str,
    chart_style: str = "Line",
) -> go.Figure:
    """Build interactive Daily, Monthly, or Yearly historical rainfall chart."""
    fig = go.Figure()
    if chart_style == "Bar":
        fig.add_trace(
            go.Bar(
                x=agg_df["period"],
                y=agg_df["total_rain_mm"],
                name="Rainfall (mm)",
                marker={"color": THEME["accent_slate"], "opacity": 0.85},
                hovertemplate="%{x}<br>Total: %{y:.1f} mm<extra></extra>",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=agg_df["period"],
                y=agg_df["total_rain_mm"],
                mode="lines",
                name="Rainfall (mm)",
                line={"color": THEME["accent_slate"], "width": 1.6},
                fill="tozeroy" if granularity != "Daily" else None,
                fillcolor="rgba(138, 180, 208, 0.14)",
                hovertemplate="%{x}<br>Total: %{y:.1f} mm<extra></extra>",
            )
        )
    return apply_editorial_layout(
        fig,
        title=f"{city} — {granularity} Historical Rainfall",
        yaxis_title="Rainfall (mm)",
        height=380,
    )


def build_seasonal_chart(seasonal_df: pd.DataFrame, city: str) -> go.Figure:
    """Plot seasonal total and mean daily rainfall for a single city."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=seasonal_df["season"],
            y=seasonal_df["total_rain_mm"],
            name="Cumulative Total (mm)",
            marker={"color": THEME["accent_powder"]},
            hovertemplate="%{x}<br>Cumulative: %{y:,.1f} mm<extra></extra>",
        )
    )
    return apply_editorial_layout(
        fig,
        title=f"{city} — Seasonal Cumulative Rainfall",
        yaxis_title="Cumulative Rainfall (mm)",
        height=340,
    )


def build_city_monthly_comparison_chart(comp_monthly_df: pd.DataFrame, cities: list[str]) -> go.Figure:
    """Plot multi-city average monthly rainfall climatology lines."""
    fig = go.Figure()
    for idx, city in enumerate(cities):
        sub = comp_monthly_df.loc[comp_monthly_df["city"] == city]
        color = CITY_PALETTE[idx % len(CITY_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sub["month_name"],
                y=sub["avg_monthly_rain_mm"],
                mode="lines+markers",
                name=city,
                line={"color": color, "width": 1.75},
                marker={"size": 4.5, "color": color},
                hovertemplate=f"{city} (%{{x}}): %{{y:.1f}} mm<extra></extra>",
            )
        )
    return apply_editorial_layout(
        fig,
        title="Average Monthly Rainfall Profile Across Selected Cities",
        yaxis_title="Mean Monthly Rainfall (mm)",
        height=390,
        show_legend=True,
    )


def build_city_seasonal_comparison_chart(comp_seasonal_df: pd.DataFrame, cities: list[str]) -> go.Figure:
    """Plot grouped bars comparing average seasonal rainfall across selected cities."""
    fig = go.Figure()
    for idx, city in enumerate(cities):
        sub = comp_seasonal_df.loc[comp_seasonal_df["city"] == city]
        color = CITY_PALETTE[idx % len(CITY_PALETTE)]
        fig.add_trace(
            go.Bar(
                x=sub["season"],
                y=sub["avg_seasonal_rain_mm"],
                name=city,
                marker={"color": color},
                hovertemplate=f"{city} (%{{x}}): %{{y:.1f}} mm/season<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return apply_editorial_layout(
        fig,
        title="Average Annual Seasonal Rainfall by City",
        yaxis_title="Mean Seasonal Total (mm)",
        height=380,
        show_legend=True,
    )


def build_actual_vs_predicted_scatter(eval_df: pd.DataFrame, city_label: str) -> go.Figure:
    """Plot actual vs. predicted daily rainfall on the held-out 2024-2026 test set."""
    sampled = eval_df.sample(n=min(len(eval_df), 1200), random_state=42) if len(eval_df) > 1200 else eval_df
    max_val = float(max(sampled["actual_mm"].max(), sampled["predicted_mm"].max(), 10.0))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sampled["actual_mm"],
            y=sampled["predicted_mm"],
            mode="markers",
            name="Test Observations",
            marker={"size": 5, "color": THEME["accent_slate"], "opacity": 0.45},
            text=sampled["date"].dt.strftime("%Y-%m-%d") + " · " + sampled["city"],
            hovertemplate="%{text}<br>Actual: %{x:.2f} mm<br>Predicted: %{y:.2f} mm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, max_val],
            y=[0.0, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line={"color": THEME["text_secondary"], "width": 1.2, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    fig.update_layout(hovermode="closest")
    return apply_editorial_layout(
        fig,
        title=f"Out-of-Time Test Set: Actual vs. Predicted Rainfall ({city_label})",
        xaxis_title="Observed ERA5 Rainfall (mm)",
        yaxis_title="Predicted Rainfall (mm)",
        height=380,
        show_legend=True,
    )


def build_actual_vs_predicted_timeseries(eval_df: pd.DataFrame, city_label: str) -> go.Figure:
    """Compare monthly aggregated observed vs. predicted rainfall across the test window."""
    work = eval_df.copy()
    work["month_period"] = work["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        work.groupby("month_period", as_index=False)
        .agg(actual_mm=("actual_mm", "mean"), predicted_mm=("predicted_mm", "mean"))
        .sort_values("month_period")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["month_period"],
            y=monthly["actual_mm"],
            mode="lines+markers",
            name="Observed Mean Daily (mm)",
            line={"color": THEME["accent_deep"], "width": 1.8},
            marker={"size": 4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month_period"],
            y=monthly["predicted_mm"],
            mode="lines+markers",
            name="Predicted Mean Daily (mm)",
            line={"color": THEME["accent_powder"], "width": 1.8, "dash": "solid"},
            marker={"size": 4},
        )
    )
    return apply_editorial_layout(
        fig,
        title=f"Out-of-Time Monthly Mean Tracking ({city_label}, 2024–2026)",
        yaxis_title="Mean Daily Rainfall (mm)",
        height=340,
        show_legend=True,
    )


def build_feature_importance_chart(importances: list[dict], top_n: int = 12) -> go.Figure:
    """Plot top permutation feature importances (RMSE reduction on held-out test data)."""
    top = list(reversed(importances[:top_n]))
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[item["importance_rmse_drop"] for item in top],
            y=[item["feature"] for item in top],
            orientation="h",
            marker={"color": THEME["accent_slate"]},
            hovertemplate="%{y}<br>RMSE Impact: %{x:.3f} mm<extra></extra>",
        )
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=THEME["gridline"])
    return apply_editorial_layout(
        fig,
        title="Top Model Drivers (Permutation Importance on Held-Out Test Set)",
        xaxis_title="RMSE Increase When Feature Permuted (mm)",
        height=380,
    )
