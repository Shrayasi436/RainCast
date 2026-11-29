"""Deterministic, data-grounded weather insights and plain-language prediction explainers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config.settings import SEASON_ORDER, TARGET_COLUMN
from src.analytics import get_city_monthly_feature_baselines, get_city_overview_stats


MONTH_FULL_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December",
}


def generate_city_historical_insights(df: pd.DataFrame, city: str) -> dict[str, Any]:
    """Generate factual, data-grounded climate insights for a city from historical ERA5 records."""
    stats = get_city_overview_stats(df, city)
    city_df = df.loc[df["city"] == city].copy()

    # Complete years only (2016-2025) for fair annual ranking
    complete_df = city_df.loc[city_df["year"] <= 2025]
    annual = complete_df.groupby("year")[TARGET_COLUMN].sum()
    wettest_year = int(annual.idxmax())
    wettest_mm = round(float(annual.max()), 1)
    driest_year = int(annual.idxmin())
    driest_mm = round(float(annual.min()), 1)

    # Monthly climatology
    monthly_totals = (
        city_df.groupby(["year", "month"], as_index=False)[TARGET_COLUMN]
        .sum()
        .groupby("month")[TARGET_COLUMN]
        .mean()
    )
    peak_month_num = int(monthly_totals.idxmax())
    peak_month_mm = round(float(monthly_totals.max()), 1)
    dry_month_num = int(monthly_totals.idxmin())
    dry_month_mm = round(float(monthly_totals.min()), 1)

    # Seasonal share across complete years
    seasonal_totals = complete_df.groupby("season")[TARGET_COLUMN].sum()
    total_complete_mm = float(seasonal_totals.sum())
    dominant_season = str(seasonal_totals.idxmax())
    dominant_share_pct = round(float(seasonal_totals.max() / total_complete_mm * 100.0), 1) if total_complete_mm > 0 else 0.0

    # Cohort comparison across all 6 cities (complete years)
    cohort_annual = df.loc[df["year"] <= 2025].groupby(["city", "year"])[TARGET_COLUMN].sum().groupby("city").mean()
    cohort_mean = float(cohort_annual.mean())
    city_vs_cohort_pct = round((stats["mean_annual_mm"] - cohort_mean) / cohort_mean * 100.0, 1)

    # Recent vs earlier window shift
    earlier = city_df.loc[city_df["year"] <= 2023, TARGET_COLUMN].mean()
    recent = city_df.loc[city_df["year"] >= 2024, TARGET_COLUMN].mean()
    recent_diff_pct = round(float((recent - earlier) / earlier * 100.0), 1) if earlier > 0 else 0.0

    bullets = [
        (
            f"{city} records an average of {stats['mean_annual_mm']:,.1f} mm of rain per complete year "
            f"(2016–2025), which is {abs(city_vs_cohort_pct):.1f}% "
            f"{'above' if city_vs_cohort_pct >= 0 else 'below'} the six-city cohort average "
            f"of {cohort_mean:,.1f} mm/year."
        ),
        (
            f"Rainfall is concentrated in the {dominant_season} season, accounting for {dominant_share_pct:.1f}% "
            f"of total observed precipitation. {MONTH_FULL_NAMES[peak_month_num]} is historically the wettest month "
            f"({peak_month_mm:,.1f} mm average), while {MONTH_FULL_NAMES[dry_month_num]} is the driest "
            f"({dry_month_mm:,.1f} mm average)."
        ),
        (
            f"Across complete years, {wettest_year} was the wettest year ({wettest_mm:,.1f} mm) and "
            f"{driest_year} was the driest ({driest_mm:,.1f} mm). The single wettest day in the archive "
            f"reached {stats['max_daily_mm']:.1f} mm on {stats['max_daily_date']}."
        ),
        (
            f"During the recent 2024–2026 evaluation period, mean daily rainfall in {city} averaged "
            f"{recent:.2f} mm/day compared with {earlier:.2f} mm/day in 2016–2023 "
            f"({'+' if recent_diff_pct >= 0 else ''}{recent_diff_pct:.1f}%)."
        ),
    ]

    return {
        "city": city,
        "headline": f"{city} receives {stats['mean_annual_mm']:,.0f} mm/year, led by {dominant_season} ({dominant_share_pct:.0f}% share).",
        "bullets": bullets,
        "metrics": {
            "wettest_year": wettest_year,
            "wettest_mm": wettest_mm,
            "driest_year": driest_year,
            "driest_mm": driest_mm,
            "peak_month": MONTH_FULL_NAMES[peak_month_num],
            "peak_month_mm": peak_month_mm,
            "dry_month": MONTH_FULL_NAMES[dry_month_num],
            "dry_month_mm": dry_month_mm,
            "dominant_season": dominant_season,
            "dominant_share_pct": dominant_share_pct,
        },
    }


def explain_prediction_drivers(
    df: pd.DataFrame,
    city: str,
    target_date_str: str,
    predicted_mm: float,
    category: str,
    feature_row: pd.Series | dict[str, Any],
) -> dict[str, Any]:
    """Explain an ML prediction in plain language by comparing inputs to the city's monthly norms."""
    month = int(pd.Timestamp(target_date_str).month)
    month_name = MONTH_FULL_NAMES[month]
    baseline = get_city_monthly_feature_baselines(df, city, month)

    rh_mean = float(feature_row["relative_humidity_2m_mean"])
    rh_min = float(feature_row["relative_humidity_2m_min"])
    rad = float(feature_row["shortwave_radiation_sum"])
    clouds = float(feature_row["cloud_cover_mean"])
    dp_dep = float(feature_row["dew_point_depression"])
    pressure = float(feature_row["pressure_msl_mean"])
    gusts = float(feature_row["wind_gusts_10m_max"])

    drivers: list[str] = []

    rh_diff = rh_mean - baseline["relative_humidity_2m_mean"]
    if rh_mean >= 78 or rh_diff >= 8:
        drivers.append(
            f"Elevated mean humidity ({rh_mean:.0f}%, vs {baseline['relative_humidity_2m_mean']:.0f}% {month_name} norm) "
            f"and minimum humidity of {rh_min:.0f}% indicate abundant atmospheric moisture."
        )
    elif rh_mean <= 50 or rh_diff <= -8:
        drivers.append(
            f"Relatively dry air (mean humidity {rh_mean:.0f}%, vs {baseline['relative_humidity_2m_mean']:.0f}% {month_name} norm) "
            f"suppresses sustained condensation."
        )
    else:
        drivers.append(
            f"Mean humidity ({rh_mean:.0f}%) is close to {city}'s typical {month_name} level ({baseline['relative_humidity_2m_mean']:.0f}%)."
        )

    rad_diff = rad - baseline["shortwave_radiation_sum"]
    if rad_diff <= -3.0 or clouds >= 70:
        drivers.append(
            f"Dense cloud cover ({clouds:.0f}%) reduces incoming solar radiation to {rad:.1f} MJ/m² "
            f"(below the {month_name} average of {baseline['shortwave_radiation_sum']:.1f} MJ/m²), a strong rain signal in the Random Forest model."
        )
    elif rad_diff >= 2.5 or clouds <= 30:
        drivers.append(
            f"High solar radiation ({rad:.1f} MJ/m²) and limited cloud cover ({clouds:.0f}%) align with drier conditions."
        )

    if dp_dep <= 3.5:
        drivers.append(
            f"Narrow dew-point depression ({dp_dep:.1f} °C between mean temperature and dew point) signals near-saturated surface air."
        )
    elif dp_dep >= 10.0:
        drivers.append(
            f"Wide dew-point depression ({dp_dep:.1f} °C) reflects unsaturated boundary-layer air."
        )

    p_diff = pressure - baseline["pressure_msl_mean"]
    if p_diff <= -3.0:
        drivers.append(
            f"Mean sea-level pressure ({pressure:.1f} hPa) sits {abs(p_diff):.1f} hPa below the {month_name} norm, consistent with trough or cyclonic lift."
        )
    elif gusts >= 40.0:
        drivers.append(
            f"Stronger peak wind gusts ({gusts:.1f} km/h vs {baseline['wind_gusts_10m_max']:.1f} km/h norm) support convective or monsoon inflow."
        )

    summary = (
        f"For {city} on {target_date_str}, the Random Forest model estimates {predicted_mm:.2f} mm "
        f"({category}). Historically in {month_name}, {city} averages {baseline[TARGET_COLUMN]:.2f} mm/day."
    )
    return {
        "summary": summary,
        "drivers": drivers,
        "monthly_baseline_mm": baseline[TARGET_COLUMN],
    }


def generate_cross_city_insight(df: pd.DataFrame, cities: list[str]) -> list[str]:
    """Generate grounded comparative insights across multiple selected cities."""
    subset = df.loc[(df["city"].isin(cities)) & (df["year"] <= 2025)]
    if subset.empty or len(cities) < 2:
        return ["Select at least two cities to generate comparative climate regime takeaways."]

    annual_by_city = subset.groupby(["city", "year"])[TARGET_COLUMN].sum().groupby("city").mean()
    wettest_city = str(annual_by_city.idxmax())
    driest_city = str(annual_by_city.idxmin())

    rainy_freq = subset.groupby("city")[TARGET_COLUMN].apply(lambda s: float((s >= 0.1).mean() * 100.0))
    most_frequent_city = str(rainy_freq.idxmax())

    season_peak = (
        subset.groupby(["city", "season"])[TARGET_COLUMN]
        .mean()
        .reset_index()
        .sort_values(TARGET_COLUMN, ascending=False)
        .drop_duplicates("city")
    )
    season_notes = ", ".join(f"{r['city']} ({r['season']})" for _, r in season_peak.iterrows())

    return [
        (
            f"Among the selected cities, {wettest_city} records the highest mean annual rainfall "
            f"({annual_by_city[wettest_city]:,.1f} mm/year), while {driest_city} records the lowest "
            f"({annual_by_city[driest_city]:,.1f} mm/year)."
        ),
        (
            f"Rain occurrence frequency is highest in {most_frequent_city}, where {rainy_freq[most_frequent_city]:.1f}% "
            f"of days receive at least 0.1 mm of rain."
        ),
        f"Peak seasonal rainfall regimes differ by geography: {season_notes}.",
    ]
