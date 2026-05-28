# solar_prediction_model
# Solar Output Prediction Model

A prototype machine-learning pipeline that predicts solar panel power output from historical weather data (irradiation, ambient temperature, module temperature) using a Random Forest regressor.

## Dataset

Public dataset: **["Solar Power Generation Data"](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)** by Ani Kannal on Kaggle — real measurements from a solar plant in India at 15-minute resolution over ~34 days. The script downloads the CSVs at runtime from a public GitHub mirror, and falls back to a physically-grounded synthetic dataset if no internet is available.

## How to run

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv solar-env
source solar-env/bin/activate

# 2. Install dependencies
python3 -m pip install pandas numpy scikit-learn

# 3. Run the script
python3 solar_prediction_model.py
```

## What the script does

1. Downloads the public solar generation + weather dataset.
2. Cleans and merges the two files (which use different datetime formats), handles missing values via time-ordered interpolation.
3. Engineers cyclical time-of-day features (sin/cos of hour) and day-of-year.
4. Trains a `RandomForestRegressor` on a chronological 80/20 train/test split (no time-series leakage).
5. Evaluates with **MAE** and **RMSE**, prints feature importances.
6. Generates a sample next-day forecast and prints the hourly predicted output profile.

## Sample results

On the real dataset:

- **MAE:** ~11.4 kW
- **RMSE:** ~24.7 kW
- Target range: 0–1,320 kW
- Irradiation dominates feature importance (~0.996), which is physically expected — solar output tracks sunlight first and foremost.

## Dependencies

- Python 3.9+
- pandas
- numpy
- scikit-learn

