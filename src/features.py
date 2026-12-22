"""Build model features from the daily table."""
import numpy as np
import pandas as pd


def build_features(df, with_target=True):
    feat = pd.DataFrame(index=df.index)
    if with_target:
        feat["target"] = df["pm25"].shift(-1)          # tomorrow's PM2.5

    feat["pm25"] = df["pm25"]
    for lag in [1, 2, 3, 7]:
        feat[f"pm25_lag{lag}"] = df["pm25"].shift(lag)
    for window in [3, 7, 14]:
        feat[f"pm25_mean{window}"] = df["pm25"].rolling(window).mean()
    feat["pm25_diff1"] = df["pm25"].diff()

    feat[["temp", "humidity", "wind", "rain"]] = df[["temp", "humidity", "wind", "rain"]]
    feat["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    return feat.dropna()