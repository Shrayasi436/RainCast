"""Historical rainfall analytics and multi-city comparison computations."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from config.settings import PROCESSED_DATASET_PATH, SEASON_ORDER, TARGET_COLUMN


def load_historical_dataset() -> pd.DataFrame:
    """Load the cleaned, feature-engineered historical weather dataset."""
    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(f"Processed historical dataset not found at {PROCESSED_DATASET_PATH}")
    df = pd.read_csv(PROCESSED_DATASET_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_city_overview_stats(df: pd.DataFrame, city: str) -> dict[str, Any]:
    """Compute genuine historical rainfall and climate summary statistics for a city."""
    city_df = df.loc[df["city"] == city].sort_values("date")
    if city_df.empty:
        raise ValueError(f"No historical records available for {city}")

    complete_years_df = city_df.loc[city_df["year"] <= 2025]
    annual_totals = complete_years_df.groupby("year")[TARGET_COLUMN].sum()
    mean_annual_mm = float(annual_totals.mean()) if not annual_totals.empty else float(city_df[TARGET_COLUMN].mean() * 365.25)

    peak_idx = city_df[TARGET_COLUMN].idxmax()
    peak_row = city_df.loc[peak_idx]

    seasonal_means = city_df.groupby("season")[TARGET_COLUMN].mean()
    dominant_season = str(seasonal_means.idxmax())

    return {
        "city": city,
        "region": str(city_df["region"].iloc[0]),
        "total_days": int(len(city_df)),
        "date_start": city_df["date"].min().strftime("%Y-%m-%d"),
        "date_end": city_df["date"].max().strftime("%Y-%m-%d"),
        "mean_annual_mm": round(mean_annual_mm, 1),
        "mean_daily_mm": round(float(city_df[TARGET_COLUMN].mean()), 2),
        "rainy_day_pct": round(float((city_df[TARGET_COLUMN] >= 0.1).mean() * 100.0), 1),
        "heavy_rain_days": int((city_df[TARGET_COLUMN] >= 64.5).sum()),
        "max_daily_mm": round(float(peak_row[TARGET_COLUMN]), 1),
        "max_daily_date": peak_row["date"].strftime("%Y-%m-%d"),
        "dominant_season": dominant_season,
        "mean_humidity_pct": round(float(city_df["relative_humidity_2m_mean"].mean()), 1),
        "mean_temp_c": round(float(city_df["temperature_2m_mean"].mean()), 1),
    }


def get_recent_monthly_trend(df: pd.DataFrame, city: str, months: int = 24) -> pd.DataFrame:
    """Return monthly rainfall totals for the most recent N months in the historical archive."""
    city_df = df.loc[df["city"] == city].copy()
    city_df["year_month"] = city_df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        city_df.groupby("year_month", as_index=False)
        .agg(
            total_rain_mm=(TARGET_COLUMN, "sum"),
            rainy_days=(TARGET_COLUMN, lambda s: int((s >= 0.1).sum())),
            mean_humidity=("relative_humidity_2m_mean", "mean"),
        )
        .sort_values("year_month")
    )
    return monthly.tail(months).reset_index(drop=True)


def filter_historical_data(
    df: pd.DataFrame,
    cities: list[str],
    start_date: date | str,
    end_date: date | str,
) -> pd.DataFrame:
    """Filter historical dataset by selected cities and date boundaries."""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    mask = (df["city"].isin(cities)) & (df["date"] >= start_ts) & (df["date"] <= end_ts)
    return df.loc[mask].sort_values("date").copy()


def aggregate_historical_rainfall(filtered_df: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """Aggregate filtered single-city historical rainfall by Daily, Monthly, or Yearly cadence."""
    if filtered_df.empty:
        return pd.DataFrame(columns=["period", "total_rain_mm", "mean_daily_mm", "rainy_days", "max_daily_mm"])

    work = filtered_df.copy()
    if granularity == "Daily":
        return pd.DataFrame(
            {
                "period": work["date"],
                "total_rain_mm": work[TARGET_COLUMN].round(2),
                "mean_daily_mm": work[TARGET_COLUMN].round(2),
                "rainy_days": (work[TARGET_COLUMN] >= 0.1).astype(int),
                "max_daily_mm": work[TARGET_COLUMN].round(2),
                "mean_humidity": work["relative_humidity_2m_mean"].round(1),
                "mean_temp_c": work["temperature_2m_mean"].round(1),
            }
        ).reset_index(drop=True)

    if granularity == "Monthly":
        work["period"] = work["date"].dt.to_period("M").dt.to_timestamp()
    elif granularity == "Yearly":
        work["period"] = pd.to_datetime(work["year"].astype(str) + "-01-01")
    else:
        raise ValueError(f"Unsupported granularity: {granularity}")

    agg = (
        work.groupby("period", as_index=False)
        .agg(
            total_rain_mm=(TARGET_COLUMN, "sum"),
            mean_daily_mm=(TARGET_COLUMN, "mean"),
            rainy_days=(TARGET_COLUMN, lambda s: int((s >= 0.1).sum())),
            max_daily_mm=(TARGET_COLUMN, "max"),
            mean_humidity=("relative_humidity_2m_mean", "mean"),
            mean_temp_c=("temperature_2m_mean", "mean"),
        )
        .sort_values("period")
        .reset_index(drop=True)
    )
    for col in ("total_rain_mm", "mean_daily_mm", "max_daily_mm", "mean_humidity", "mean_temp_c"):
        agg[col] = agg[col].round(2)
    return agg


def compute_seasonal_breakdown(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize rainfall metrics across Indian meteorological seasons."""
    if filtered_df.empty:
        return pd.DataFrame(columns=["season", "total_rain_mm", "mean_daily_mm", "rainy_day_pct", "days"])

    grouped = (
        filtered_df.groupby("season", as_index=False)
        .agg(
            total_rain_mm=(TARGET_COLUMN, "sum"),
            mean_daily_mm=(TARGET_COLUMN, "mean"),
            rainy_day_pct=(TARGET_COLUMN, lambda s: float((s >= 0.1).mean() * 100.0)),
            mean_humidity=("relative_humidity_2m_mean", "mean"),
            days=(TARGET_COLUMN, "count"),
        )
    )
    grouped["season"] = pd.Categorical(grouped["season"], categories=SEASON_ORDER, ordered=True)
    grouped = grouped.sort_values("season").reset_index(drop=True)
    grouped["total_rain_mm"] = grouped["total_rain_mm"].round(1)
    grouped["mean_daily_mm"] = grouped["mean_daily_mm"].round(2)
    grouped["rainy_day_pct"] = grouped["rainy_day_pct"].round(1)
    grouped["mean_humidity"] = grouped["mean_humidity"].round(1)
    return grouped


def compare_cities_monthly_climatology(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Compute average monthly rainfall (mm) per city across the selected period."""
    if filtered_df.empty:
        return pd.DataFrame(columns=["city", "month", "month_name", "avg_monthly_rain_mm", "mean_daily_mm"])

    per_year_month = (
        filtered_df.groupby(["city", "year", "month"], as_index=False)[TARGET_COLUMN]
        .sum()
        .rename(columns={TARGET_COLUMN: "monthly_total_mm"})
    )
    climatology = (
        per_year_month.groupby(["city", "month"], as_index=False)["monthly_total_mm"]
        .mean()
        .rename(columns={"monthly_total_mm": "avg_monthly_rain_mm"})
    )
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    climatology["month_name"] = climatology["month"].map(month_names)
    climatology["avg_monthly_rain_mm"] = climatology["avg_monthly_rain_mm"].round(1)
    return climatology.sort_values(["city", "month"]).reset_index(drop=True)


def compare_cities_seasonal_profile(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Compute average seasonal rainfall (mm per year-season) across multiple cities."""
    if filtered_df.empty:
        return pd.DataFrame(columns=["city", "season", "avg_seasonal_rain_mm", "mean_daily_mm", "rainy_day_pct"])

    per_year_season = (
        filtered_df.groupby(["city", "year", "season"], as_index=False)[TARGET_COLUMN]
        .sum()
        .rename(columns={TARGET_COLUMN: "seasonal_total_mm"})
    )
    avg_season = (
        per_year_season.groupby(["city", "season"], as_index=False)["seasonal_total_mm"]
        .mean()
        .rename(columns={"seasonal_total_mm": "avg_seasonal_rain_mm"})
    )
    daily_stats = (
        filtered_df.groupby(["city", "season"], as_index=False)
        .agg(
            mean_daily_mm=(TARGET_COLUMN, "mean"),
            rainy_day_pct=(TARGET_COLUMN, lambda s: float((s >= 0.1).mean() * 100.0)),
        )
    )
    merged = avg_season.merge(daily_stats, on=["city", "season"])
    merged["season"] = pd.Categorical(merged["season"], categories=SEASON_ORDER, ordered=True)
    merged = merged.sort_values(["city", "season"]).reset_index(drop=True)
    merged["avg_seasonal_rain_mm"] = merged["avg_seasonal_rain_mm"].round(1)
    merged["mean_daily_mm"] = merged["mean_daily_mm"].round(2)
    merged["rainy_day_pct"] = merged["rainy_day_pct"].round(1)
    return merged


def compare_cities_summary_table(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean comparative summary table across selected cities."""
    if filtered_df.empty:
        return pd.DataFrame()

    rows = []
    for city, grp in filtered_df.groupby("city"):
        yearly = grp.groupby("year")[TARGET_COLUMN].sum()
        rows.append(
            {
                "City": city,
                "Days": int(len(grp)),
                "Mean Daily (mm)": round(float(grp[TARGET_COLUMN].mean()), 2),
                "Mean Annual/Period-Yr (mm)": round(float(yearly.mean()), 1),
                "Rainy Days (%)": round(float((grp[TARGET_COLUMN] >= 0.1).mean() * 100.0), 1),
                "Max Daily (mm)": round(float(grp[TARGET_COLUMN].max()), 1),
                "Mean Humidity (%)": round(float(grp["relative_humidity_2m_mean"].mean()), 1),
                "Mean Temp (°C)": round(float(grp["temperature_2m_mean"].mean()), 1),
            }
        )
    return pd.DataFrame(rows).sort_values("Mean Daily (mm)", ascending=False).reset_index(drop=True)


def get_city_monthly_feature_baselines(df: pd.DataFrame, city: str, month: int) -> dict[str, float]:
    """Return historical monthly mean meteorological parameters for scenario defaults and comparison."""
    subset = df.loc[(df["city"] == city) & (df["month"] == month)]
    if subset.empty:
        subset = df.loc[df["city"] == city]
    numeric_cols = subset.select_dtypes(include="number").columns
    return {col: round(float(subset[col].mean()), 2) for col in numeric_cols}
