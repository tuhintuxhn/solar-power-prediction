"""
Solar Power Prediction using Linear Regression
----------------------------------------------
Predicts AC power output of a solar plant from weather-sensor readings
(irradiation, ambient temperature, module temperature, hour of day).

Dataset: "Solar Power Generation Data" (Kaggle, Anil Kannan), Plant 1
  - Plant_1_Generation_Data.csv
  - Plant_1_Weather_Sensor_Data.csv
Place both files in the data/ folder.

Usage:
    python solar_prediction.py
    python solar_prediction.py --data-dir data --out-dir results
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

FEATURES = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "HOUR"]
TARGET = "AC_POWER"


def load_data(data_dir):
    """Load generation + weather files and merge them on timestamp."""
    gen = pd.read_csv(os.path.join(data_dir, "Plant_1_Generation_Data.csv"))
    wea = pd.read_csv(os.path.join(data_dir, "Plant_1_Weather_Sensor_Data.csv"))

    # The two files use different date formats
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="%d-%m-%Y %H:%M")
    wea["DATE_TIME"] = pd.to_datetime(wea["DATE_TIME"])

    # Generation data has one row per inverter -> sum to plant-level power
    gen = gen.groupby("DATE_TIME", as_index=False)[TARGET].sum()
    wea = wea[["DATE_TIME", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]]

    df = pd.merge(gen, wea, on="DATE_TIME", how="inner").sort_values("DATE_TIME")
    df["HOUR"] = df["DATE_TIME"].dt.hour + df["DATE_TIME"].dt.minute / 60
    return df.reset_index(drop=True)


def time_split(df, test_fraction=0.2):
    """Chronological split: train on earlier days, test on later days.
    (Avoids leaking future information, unlike a random split.)"""
    cut = int(len(df) * (1 - test_fraction))
    return df.iloc[:cut], df.iloc[cut:]


def evaluate(model, X, y, name):
    pred = model.predict(X)
    pred = np.clip(pred, 0, None)  # power cannot be negative
    m = {
        "set": name,
        "MAE": mean_absolute_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": r2_score(y, pred),
    }
    return m, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = load_data(args.data_dir)
    print(f"Merged dataset: {len(df)} rows, "
          f"{df['DATE_TIME'].min()} to {df['DATE_TIME'].max()}")

    # Daytime only: at night irradiation is ~0 and so is power
    df = df[df["IRRADIATION"] > 0].reset_index(drop=True)
    print(f"Daytime rows used: {len(df)}")

    train, test = time_split(df)
    model = LinearRegression().fit(train[FEATURES], train[TARGET])

    m_train, _ = evaluate(model, train[FEATURES], train[TARGET], "train")
    m_test, pred = evaluate(model, test[FEATURES], test[TARGET], "test")

    results = pd.DataFrame([m_train, m_test])
    print("\n=== Linear Regression results ===")
    print(results.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\nCoefficients:")
    for f, c in zip(FEATURES, model.coef_):
        print(f"  {f:22s}{c:12.4f}")
    print(f"  {'intercept':22s}{model.intercept_:12.4f}")
    results.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)

    # Plot 1: actual vs predicted scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(test[TARGET], pred, s=8, alpha=0.5)
    lim = [0, max(test[TARGET].max(), pred.max())]
    plt.plot(lim, lim, "r--", label="Perfect prediction")
    plt.xlabel("Actual AC power (kW)")
    plt.ylabel("Predicted AC power (kW)")
    plt.title(f"Actual vs Predicted (test set, R² = {m_test['R2']:.3f})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    # Plot 2: time series on the last 3 test days
    last = test["DATE_TIME"].dt.normalize().unique()[-3:]
    mask = test["DATE_TIME"].dt.normalize().isin(last)
    plt.figure(figsize=(11, 4))
    plt.plot(test.loc[mask, "DATE_TIME"], test.loc[mask, TARGET], ".-", label="Actual")
    plt.plot(test.loc[mask, "DATE_TIME"], pred[mask.values], ".-", label="Predicted")
    plt.ylabel("AC power (kW)")
    plt.title("Actual vs Predicted power, last 3 test days")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "timeseries.png"), dpi=150)
    plt.close()

    print(f"\nSaved metrics and plots to '{args.out_dir}/'")


if __name__ == "__main__":
    main()
