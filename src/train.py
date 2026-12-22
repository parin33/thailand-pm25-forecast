"""Train the final model and report results. Run from the repo root: python -m src.train"""
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_features
from src.model import evaluate, fit_change_model, predict_next_day


def main():
    df = pd.read_csv("data/processed/bangkok_daily.csv", index_col="date", parse_dates=True)
    feat = build_features(df)
    features = [c for c in feat.columns if c != "target"]

    train, test = feat.loc[:"2025-12-31"], feat.loc["2026-01-01":]

    model = fit_change_model(train, features)
    mae, rmse = evaluate(test["target"], predict_next_day(model, test[features]))
    base_mae, base_rmse = evaluate(test["target"], test["pm25"])

    results = pd.DataFrame(
        {"MAE": [base_mae, mae], "RMSE": [base_rmse, rmse]},
        index=["Persistence (baseline)", "XGBoost, predicting change"],
    ).round(2)
    print(results)
    results.to_csv("reports/final_results.csv")

    # Refit on all available data for the dashboard
    Path("models").mkdir(exist_ok=True)
    final = fit_change_model(feat, features)
    joblib.dump({"model": final, "features": features}, "models/xgb_change.joblib")


if __name__ == "__main__":
    main()