# RainCast — AI-Powered Rainfall Prediction & Weather Analytics Platform

RainCast is an academic machine-learning and weather analytics web application built with **Python 3.12, Streamlit, Pandas, NumPy, Scikit-learn, and Plotly**.

## Project Structure

```text
raincast/
├── app.py                      # Streamlit entry point & st.navigation sidebar router
├── run_pipeline.py             # Stage 2 API compatibility check, data download & ML training runner
├── requirements.txt            # Python dependencies
├── config/settings.py          # City coordinates, IMD thresholds, feature bounds, editorial theme
├── data/
│   ├── raw/                    # Genuine Open-Meteo ERA5 historical CSV (2016–2026)
│   └── processed/              # Cleaned, feature-engineered daily dataset (23,874 rows)
├── models/
│   ├── raincast_model.joblib   # Trained Random Forest Regressor pipeline
│   ├── model_metadata.json     # Chronological split metrics, comparisons & feature importances
│   └── test_predictions.csv    # Held-out 2024–2026 test-set Actual vs. Predicted records
├── src/
│   ├── data_pipeline.py        # Archive/Forecast schema checks, cleaning & feature engineering
│   ├── train_model.py          # Chronological out-of-time training, evaluation & serialization
│   ├── predictor.py            # Input validation, inference & IMD rainfall categorization
│   ├── weather_api.py          # Open-Meteo Live Forecast API client
│   ├── analytics.py            # Historical & multi-city aggregations
│   ├── insights.py             # Deterministic, data-grounded climate & prediction explainers
│   ├── charts.py               # Editorial Plotly figure builders
│   ├── app_state.py            # Cached Streamlit loaders
│   └── ui_theme.py             # Warm ivory & slate editorial styling
├── views/                      # Six dedicated application pages
└── tests/test_raincast.py      # Automated unit and integration test suite
```

## Dataset & Machine Learning Methodology

- **Historical Dataset:** Genuine daily meteorological reanalysis from the **Open-Meteo ERA5 Historical Archive** (`2016-01-01` to `2026-11-22`, 23,874 daily rows across Kolkata, Mumbai, Delhi, Bengaluru, Chennai, and Shillong).
- **Live Forecast Compatibility:** All 14 daily predictors are verified identical in variable names and physical units between the Open-Meteo Archive API and Forecast API, and processed through the same `engineer_features()` pipeline.
- **No Target Leakage:** Post-hoc indicators (`precipitation_hours`, `precipitation_sum`, `weather_code`) are excluded.
- **Chronological Split:** Trained on `2016–2023` (17,532 rows) and evaluated out-of-time on `2024–2026` (6,342 rows).
- **Selected Model:** **Random Forest Regressor** (Test MAE `2.31 mm`, RMSE `5.76 mm`, R² `0.7050`, IMD category accuracy `77.4%`), outperforming HistGradientBoosting and Ridge Regression baselines.

## Running the Application

```zsh
/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast/.venv/bin/streamlit run /Users/shrayasibiswas/.gemini/antigravity/scratch/raincast/app.py
```

## Running Tests

```zsh
/Users/shrayasibiswas/.gemini/antigravity/scratch/raincast/.venv/bin/pytest -v /Users/shrayasibiswas/.gemini/antigravity/scratch/raincast/tests/test_raincast.py
```
