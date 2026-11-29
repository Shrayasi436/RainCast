"""Central configuration for the RainCast application."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATASET_PATH = DATA_RAW_DIR / "open_meteo_historical_daily.csv"
PROCESSED_DATASET_PATH = DATA_PROCESSED_DIR / "raincast_features_daily.csv"
MODEL_PATH = MODELS_DIR / "raincast_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"

HISTORICAL_START_DATE = "2016-01-01"

CITIES = {
    "Kolkata": {
        "latitude": 22.5726,
        "longitude": 88.3639,
        "region": "Eastern Plains (Tropical Wet-Dry)",
        "timezone": "Asia/Kolkata",
    },
    "Mumbai": {
        "latitude": 19.0760,
        "longitude": 72.8777,
        "region": "Western Coast (Tropical Monsoon)",
        "timezone": "Asia/Kolkata",
    },
    "Delhi": {
        "latitude": 28.6139,
        "longitude": 77.2090,
        "region": "Northern Plains (Semi-Arid Monsoon)",
        "timezone": "Asia/Kolkata",
    },
    "Bengaluru": {
        "latitude": 12.9716,
        "longitude": 77.5946,
        "region": "Deccan Plateau (Tropical Savanna)",
        "timezone": "Asia/Kolkata",
    },
    "Chennai": {
        "latitude": 13.0827,
        "longitude": 80.2707,
        "region": "Coromandel Coast (Northeast Monsoon)",
        "timezone": "Asia/Kolkata",
    },
    "Shillong": {
        "latitude": 25.5788,
        "longitude": 91.8933,
        "region": "Northeast Hills (Subtropical Highland)",
        "timezone": "Asia/Kolkata",
    },
}

# Daily predictors requested from both Open-Meteo Archive and Forecast APIs.
# Kept strictly free of target leakage (no precipitation_hours or weather_code).
API_DAILY_PREDICTORS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "relative_humidity_2m_max",
    "relative_humidity_2m_min",
    "dew_point_2m_mean",
    "surface_pressure_mean",
    "pressure_msl_mean",
    "cloud_cover_mean",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
]

TARGET_COLUMN = "rain_sum"
ARCHIVE_DAILY_VARIABLES = API_DAILY_PREDICTORS + [TARGET_COLUMN]

# Engineered model feature columns (identical across historical and live forecast inputs)
MODEL_FEATURE_COLUMNS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "temp_range",
    "relative_humidity_2m_mean",
    "relative_humidity_2m_max",
    "relative_humidity_2m_min",
    "humidity_spread",
    "dew_point_2m_mean",
    "dew_point_depression",
    "surface_pressure_mean",
    "pressure_msl_mean",
    "cloud_cover_mean",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "latitude",
    "longitude",
    "elevation",
]

# Physical bounds used for validation of historical rows and manual user inputs
FEATURE_BOUNDS = {
    "temperature_2m_max": (-10.0, 55.0),
    "temperature_2m_min": (-15.0, 45.0),
    "temperature_2m_mean": (-12.0, 50.0),
    "relative_humidity_2m_mean": (0.0, 100.0),
    "relative_humidity_2m_max": (0.0, 100.0),
    "relative_humidity_2m_min": (0.0, 100.0),
    "dew_point_2m_mean": (-25.0, 38.0),
    "surface_pressure_mean": (700.0, 1060.0),
    "pressure_msl_mean": (940.0, 1060.0),
    "cloud_cover_mean": (0.0, 100.0),
    "wind_speed_10m_max": (0.0, 160.0),
    "wind_gusts_10m_max": (0.0, 220.0),
    "shortwave_radiation_sum": (0.0, 40.0),
    "et0_fao_evapotranspiration": (0.0, 15.0),
}

# Daily rainfall category thresholds (mm/day), adapted from IMD daily classifications
RAINFALL_CATEGORIES = [
    ("No Rain", 0.0, 0.1),
    ("Light", 0.1, 15.6),
    ("Moderate", 15.6, 64.5),
    ("Heavy", 64.5, float("inf")),
]

SEASON_ORDER = [
    "Winter",
    "Pre-Monsoon",
    "Southwest Monsoon",
    "Post-Monsoon",
]

THEME = {
    "bg_primary": "#FAF8F5",
    "bg_sidebar": "#F3EFE8",
    "bg_card": "#FFFFFF",
    "bg_subtle": "#F6F3EC",
    "border": "#E6E1D6",
    "text_primary": "#1F242B",
    "text_secondary": "#5A6572",
    "accent_powder": "#8AB4D0",
    "accent_slate": "#4A6B82",
    "accent_deep": "#2C4356",
    "cat_none": "#8C8A82",
    "cat_light": "#7BA7C7",
    "cat_moderate": "#4A6B82",
    "cat_heavy": "#2C4356",
    "gridline": "#EAE5DC",
}


def classify_rainfall(mm: float) -> str:
    """Map predicted or observed daily rainfall (mm) to a meteorological category."""
    value = max(0.0, float(mm))
    for label, lower, upper in RAINFALL_CATEGORIES:
        if lower <= value < upper:
            return label
    return "Heavy"


def map_month_to_season(month: int) -> str:
    """Map calendar month (1-12) to Indian meteorological season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-Monsoon"
    if month in (6, 7, 8, 9):
        return "Southwest Monsoon"
    return "Post-Monsoon"
