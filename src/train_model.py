"""Model training, chronological evaluation, and serialization for RainCast."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import (
    MODEL_FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_DATASET_PATH,
    TARGET_COLUMN,
    classify_rainfall,
)

DEFAULT_SPLIT_DATE = "2024-01-01"


def compute_regression_and_category_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute honest regression metrics and derived rainfall-category metrics."""
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    mae = float(mean_absolute_error(y_true, y_pred_clipped))
    rmse = float(root_mean_squared_error(y_true, y_pred_clipped))
    r2 = float(r2_score(y_true, y_pred_clipped))

    rainy_mask = y_true >= 0.1
    if int(rainy_mask.sum()) > 0:
        rainy_mae = float(mean_absolute_error(y_true[rainy_mask], y_pred_clipped[rainy_mask]))
        rainy_rmse = float(root_mean_squared_error(y_true[rainy_mask], y_pred_clipped[rainy_mask]))
    else:
        rainy_mae = 0.0
        rainy_rmse = 0.0

    true_cats = [classify_rainfall(v) for v in y_true]
    pred_cats = [classify_rainfall(v) for v in y_pred_clipped]
    cat_acc = float(accuracy_score(true_cats, pred_cats))
    cat_f1 = float(f1_score(true_cats, pred_cats, average="macro", zero_division=0))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "rainy_day_mae": round(rainy_mae, 4),
        "rainy_day_rmse": round(rainy_rmse, 4),
        "category_accuracy": round(cat_acc, 4),
        "category_macro_f1": round(cat_f1, 4),
    }


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Construct reproducible scikit-learn pipelines for model comparison."""
    return {
        "Ridge Regression (Baseline)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=18,
                        min_samples_leaf=4,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting Regressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    split_date: str = DEFAULT_SPLIT_DATE,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train candidate models on a chronological split, evaluate, and persist the best model."""
    if df is None:
        df = pd.read_csv(PROCESSED_DATASET_PATH)

    working = df.sort_values(["date", "city"]).reset_index(drop=True)
    train_mask = working["date"] < split_date
    test_mask = working["date"] >= split_date

    train_df = working.loc[train_mask].copy()
    test_df = working.loc[test_mask].copy()
    if train_df.empty or test_df.empty:
        raise ValueError(f"Chronological split at {split_date} produced an empty train or test partition.")

    X_train = train_df[MODEL_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    X_test = test_df[MODEL_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    # Feature-target Pearson correlations on training partition only (no test leakage)
    train_correlations = {
        col: round(float(train_df[col].corr(train_df[TARGET_COLUMN])), 4)
        for col in MODEL_FEATURE_COLUMNS
    }

    candidates = build_candidate_pipelines()
    comparison_results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    test_predictions_by_model: dict[str, np.ndarray] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        raw_preds = pipeline.predict(X_test)
        preds = np.clip(raw_preds, 0.0, None)
        metrics = compute_regression_and_category_metrics(y_test, preds)
        comparison_results.append({"model_name": name, **metrics})
        fitted_models[name] = pipeline
        test_predictions_by_model[name] = preds

    comparison_results.sort(key=lambda item: item["rmse"])
    best_entry = comparison_results[0]
    best_name = best_entry["model_name"]
    best_pipeline = fitted_models[best_name]
    best_preds = test_predictions_by_model[best_name]

    # Model-agnostic permutation importance on the held-out test set (subsampled if large)
    sample_size = min(len(X_test), 2000)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test), size=sample_size, replace=False)
    perm = permutation_importance(
        best_pipeline,
        X_test.iloc[sample_idx],
        y_test[sample_idx],
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
        scoring="neg_root_mean_squared_error",
    )
    feature_importances = sorted(
        [
            {
                "feature": col,
                "importance_rmse_drop": round(float(perm.importances_mean[i]), 4),
                "std": round(float(perm.importances_std[i]), 4),
                "train_corr_with_rain": train_correlations[col],
            }
            for i, col in enumerate(MODEL_FEATURE_COLUMNS)
        ],
        key=lambda item: item["importance_rmse_drop"],
        reverse=True,
    )

    # Per-city test performance breakdown for the winning model
    eval_df = test_df[["date", "city", "season"]].copy()
    eval_df["actual_mm"] = y_test
    eval_df["predicted_mm"] = np.round(best_preds, 3)
    eval_df["actual_category"] = [classify_rainfall(v) for v in y_test]
    eval_df["predicted_category"] = [classify_rainfall(v) for v in best_preds]

    per_city_metrics: dict[str, dict[str, Any]] = {}
    for city_name, grp in eval_df.groupby("city"):
        city_m = compute_regression_and_category_metrics(
            grp["actual_mm"].to_numpy(), grp["predicted_mm"].to_numpy()
        )
        per_city_metrics[city_name] = {
            **city_m,
            "test_rows": int(len(grp)),
            "actual_mean_mm": round(float(grp["actual_mm"].mean()), 3),
            "predicted_mean_mm": round(float(grp["predicted_mm"].mean()), 3),
        }

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": "Open-Meteo ERA5 Historical Weather Reanalysis",
        "target_column": TARGET_COLUMN,
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "excluded_leaky_columns": ["precipitation_hours", "precipitation_sum", "weather_code"],
        "split_strategy": "Chronological out-of-time split (prevents temporal autocorrelation leakage)",
        "split_date": split_date,
        "train_date_range": [str(train_df["date"].min()), str(train_df["date"].max())],
        "test_date_range": [str(test_df["date"].min()), str(test_df["date"].max())],
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "selected_model": best_name,
        "selected_metrics": {k: v for k, v in best_entry.items() if k != "model_name"},
        "candidate_comparison": comparison_results,
        "per_city_test_metrics": per_city_metrics,
        "feature_importances": feature_importances,
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, MODEL_PATH)
        eval_df.to_csv(MODELS_DIR / "test_predictions.csv", index=False)
        with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

    return metadata
