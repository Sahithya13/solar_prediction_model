#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
solar_prediction_model.py
=========================
A prototype machine-learning pipeline that predicts solar-panel power output
from historical weather features (irradiation, ambient temperature, module
temperature) and time-of-day information.

WORKFLOW
--------
1. Load a publicly available solar generation + weather dataset.
2. Clean / preprocess the data (datetime parsing, merging, missing values).
3. Engineer time-based features.
4. Train a RandomForestRegressor to predict AC power output.
5. Evaluate with MAE and RMSE on a held-out (chronological) test set.
6. Generate and print predictions for a sample "future" day.

DATASET (publicly accessible)
-----------------------------
Source : "Solar Power Generation Data" by Ani Kannal (Kaggle), collected from
         two solar plants in India over ~34 days at 15-minute resolution.
Kaggle : https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
Mirror : Raw CSVs are fetched at runtime from a public GitHub mirror:
         https://github.com/Vigneshsab/Solar-Power-Generation-Prediction-and-Maintenance
Files  : Plant_1_Generation_Data.csv      (DC/AC power per inverter)
         Plant_1_Weather_Sensor_Data.csv  (irradiation + temperatures)
License: Public dataset, free for educational/research use.

If the dataset cannot be downloaded (e.g. no internet access), the script
automatically falls back to a physically-grounded SYNTHETIC dataset so it
always runs end-to-end without errors.

USAGE
-----
    python solar_prediction_model.py

DEPENDENCIES
------------
    pandas, numpy, scikit-learn   (e.g. pip install pandas numpy scikit-learn)
"""

import io
import sys
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_FRACTION = 0.20          # last 20% of the timeline is held out for testing
DOWNLOAD_TIMEOUT = 20         # seconds

_MIRROR = ("https://raw.githubusercontent.com/Vigneshsab/"
           "Solar-Power-Generation-Prediction-and-Maintenance/main")
GENERATION_URL = f"{_MIRROR}/Plant_1_Generation_Data.csv"
WEATHER_URL = f"{_MIRROR}/Plant_1_Weather_Sensor_Data.csv"

FEATURES = [
    "IRRADIATION",            # solar irradiance (kW/m^2) -- dominant driver
    "AMBIENT_TEMPERATURE",    # ambient air temperature (deg C)
    "MODULE_TEMPERATURE",     # panel/module temperature (deg C)
    "hour_sin", "hour_cos",   # cyclical encoding of time of day
    "day_of_year",            # captures seasonal position
]
TARGET = "AC_POWER"           # usable AC power output (kW) -- what we predict


# --------------------------------------------------------------------------- #
# 1. Data loading
# --------------------------------------------------------------------------- #
def _fetch_csv(url: str) -> pd.DataFrame:
    """Download a CSV into a DataFrame, raising on any failure."""
    req = urllib.request.Request(url, headers={"User-Agent": "solar-prototype"})
    with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp:
        raw = resp.read().decode("utf-8")
    return pd.read_csv(io.StringIO(raw))


def load_real_dataset():
    """Try to load the public Kaggle solar dataset from the GitHub mirror."""
    print("Attempting to download the public solar dataset ...")
    gen = _fetch_csv(GENERATION_URL)
    wx = _fetch_csv(WEATHER_URL)
    print(f"  -> generation rows: {len(gen):,} | weather rows: {len(wx):,}")
    return gen, wx


def generate_synthetic_dataset(days: int = 34, seed: int = RANDOM_STATE):
    """
    Build a physically-plausible fallback dataset at 15-minute resolution.

    Irradiation follows a daytime sinusoid scaled by random cloud cover.
    AC power is roughly proportional to irradiation with a high-temperature
    derating effect plus noise -- mirroring real PV behaviour.
    """
    print("Network unavailable -> generating synthetic solar dataset instead.")
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2020-05-15 00:00:00")
    periods = days * 96  # 96 fifteen-minute slots per day
    ts = pd.date_range(start, periods=periods, freq="15min")

    hour = ts.hour + ts.minute / 60.0
    # Clear-sky bell curve between sunrise (~6h) and sunset (~18h)
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    cloud = rng.uniform(0.35, 1.0, size=periods)          # cloud transmissivity
    irradiation = daylight * cloud                         # 0..~1 kW/m^2
    ambient = 22 + 8 * daylight + rng.normal(0, 1.0, periods)
    module = ambient + 18 * irradiation + rng.normal(0, 1.5, periods)

    # Output: scales with irradiation, derated when modules run hot (>25C)
    derate = 1.0 - 0.004 * np.clip(module - 25, 0, None)
    ac_power = np.clip(1300 * irradiation * derate
                       + rng.normal(0, 8, periods), 0, None)

    gen = pd.DataFrame({
        "DATE_TIME": ts.strftime("%d-%m-%Y %H:%M"),       # mimic real format
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "synthetic_inverter",
        "DC_POWER": ac_power * 1.02,
        "AC_POWER": ac_power,
        "DAILY_YIELD": 0.0,
        "TOTAL_YIELD": 0.0,
    })
    wx = pd.DataFrame({
        "DATE_TIME": ts.strftime("%Y-%m-%d %H:%M:%S"),    # different format!
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "synthetic_sensor",
        "AMBIENT_TEMPERATURE": ambient,
        "MODULE_TEMPERATURE": module,
        "IRRADIATION": irradiation,
    })
    return gen, wx


def load_dataset():
    """Load real data if possible, otherwise fall back to synthetic data."""
    try:
        return load_real_dataset()
    except (urllib.error.URLError, urllib.error.HTTPError,
            TimeoutError, OSError) as exc:
        print(f"  -> download failed ({exc}).")
        return generate_synthetic_dataset()


# --------------------------------------------------------------------------- #
# 2. Cleaning & preprocessing
# --------------------------------------------------------------------------- #
def preprocess(gen: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, merge generation with weather, handle missing values."""
    # The two source files store DATE_TIME in DIFFERENT formats -- parse each.
    gen = gen.copy()
    wx = wx.copy()
    gen["DATE_TIME"] = pd.to_datetime(
        gen["DATE_TIME"], format="%d-%m-%Y %H:%M", errors="coerce")
    wx["DATE_TIME"] = pd.to_datetime(
        wx["DATE_TIME"], format="%Y-%m-%d %H:%M:%S", errors="coerce")

    # Drop rows whose timestamp could not be parsed.
    gen = gen.dropna(subset=["DATE_TIME"])
    wx = wx.dropna(subset=["DATE_TIME"])

    # Generation has many inverters per timestamp -> average to plant level.
    gen_agg = (gen.groupby("DATE_TIME", as_index=False)[TARGET]
                  .mean())

    # Merge on the shared timestamp (inner join keeps aligned records only).
    wx_cols = ["DATE_TIME", "AMBIENT_TEMPERATURE",
               "MODULE_TEMPERATURE", "IRRADIATION"]
    df = pd.merge(gen_agg, wx[wx_cols], on="DATE_TIME", how="inner")

    # Handle missing weather values: time-ordered interpolation + edge fill.
    df = df.sort_values("DATE_TIME").reset_index(drop=True)
    numeric = ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION", TARGET]
    df[numeric] = (df[numeric]
                   .interpolate(method="linear", limit_direction="both")
                   .ffill()
                   .bfill())

    # Remove any residual rows that are still incomplete.
    df = df.dropna(subset=numeric).reset_index(drop=True)

    df = add_time_features(df)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer cyclical time-of-day and seasonal features."""
    hour = df["DATE_TIME"].dt.hour + df["DATE_TIME"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["day_of_year"] = df["DATE_TIME"].dt.dayofyear
    return df


# --------------------------------------------------------------------------- #
# 3-4. Model training (chronological split to avoid leakage in time series)
# --------------------------------------------------------------------------- #
def train_model(df: pd.DataFrame):
    """Split chronologically, train a RandomForest, return model + test set."""
    X = df[FEATURES]
    y = df[TARGET]

    split = int(len(df) * (1.0 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    print(f"\nTraining RandomForestRegressor on {len(X_train):,} samples "
          f"(holding out {len(X_test):,} for testing) ...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test


# --------------------------------------------------------------------------- #
# 5. Evaluation
# --------------------------------------------------------------------------- #
def evaluate(model, X_test, y_test):
    """Print MAE and RMSE on the held-out test set."""
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    print("\n================ MODEL EVALUATION ================")
    print(f"  Test samples           : {len(y_test):,}")
    print(f"  Target range (kW)      : {y_test.min():.1f} - {y_test.max():.1f}")
    print(f"  Mean Absolute Error    : {mae:.2f} kW")
    print(f"  Root Mean Sq. Error    : {rmse:.2f} kW")
    print("==================================================")

    importances = sorted(zip(FEATURES, model.feature_importances_),
                         key=lambda kv: kv[1], reverse=True)
    print("  Feature importances:")
    for name, imp in importances:
        print(f"    {name:<20} {imp:6.3f}")
    return mae, rmse


# --------------------------------------------------------------------------- #
# 6. Sample future-period prediction
# --------------------------------------------------------------------------- #
def predict_future_day(model, df: pd.DataFrame):
    """
    Build a plausible 'forecast' weather profile for the day AFTER the data
    ends and predict hourly solar output. This demonstrates how the trained
    model would be used operationally with a weather forecast as input.
    """
    last_day = df["DATE_TIME"].max().normalize()
    future_day = last_day + pd.Timedelta(days=1)
    future_ts = pd.date_range(future_day, periods=96, freq="15min")

    hour = future_ts.hour + future_ts.minute / 60.0
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)

    # Forecasted conditions for a mostly-clear day (scaled to data's range).
    irr_scale = float(df["IRRADIATION"].quantile(0.99))
    future = pd.DataFrame({"DATE_TIME": future_ts})
    future["IRRADIATION"] = daylight * irr_scale * 0.9
    future["AMBIENT_TEMPERATURE"] = 24 + 7 * daylight
    future["MODULE_TEMPERATURE"] = future["AMBIENT_TEMPERATURE"] + 16 * daylight
    future = add_time_features(future)

    future["PREDICTED_AC_POWER"] = model.predict(future[FEATURES]).clip(min=0)

    # Summarise to an hourly view for readability.
    hourly = (future.set_index("DATE_TIME")["PREDICTED_AC_POWER"]
                    .resample("1h").mean())

    print("\n========== SAMPLE FUTURE-DAY PREDICTION ==========")
    print(f"  Forecast date: {future_day.date()} (clear-sky scenario)")
    print("  Hour   Predicted AC Power (kW)")
    print("  ----   -----------------------")
    for stamp, value in hourly.items():
        bar = "#" * int(value / max(hourly.max(), 1e-9) * 30)
        print(f"  {stamp.strftime('%H:%M')}   {value:8.1f}   {bar}")
    total_kwh = future["PREDICTED_AC_POWER"].sum() * 0.25  # 15-min -> kWh
    print(f"\n  Predicted daily energy (per inverter): {total_kwh:,.0f} kWh")
    print("==================================================")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 50)
    print(" SOLAR OUTPUT PREDICTION MODEL - PROTOTYPE")
    print("=" * 50)

    gen, wx = load_dataset()
    df = preprocess(gen, wx)
    print(f"\nClean, merged dataset: {len(df):,} rows | "
          f"{df['DATE_TIME'].min()} -> {df['DATE_TIME'].max()}")

    model, X_test, y_test = train_model(df)
    evaluate(model, X_test, y_test)
    predict_future_day(model, df)

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())
