# Thailand PM2.5 Forecasting

Forecasting next-day PM2.5 in Bangkok with Python, scikit-learn and XGBoost, built entirely on free data and free tools.

**Live dashboard:** _add your Streamlit link here after deploying_ · **Full report:** [reports/project_report.pdf](reports/project_report.pdf)

## Overview

PM2.5 is a recurring air quality problem in Bangkok, especially in the cooler, drier months. This project builds an end-to-end pipeline that predicts **tomorrow's mean PM2.5** from today's and recent PM2.5 values plus weather and season.

The pipeline covers data collection from public APIs, cleaning, exploratory analysis, feature engineering, time-aware validation, model comparison and an interactive Streamlit dashboard.

The question is not just "can a model predict PM2.5?" but "can it beat simply repeating today's value?", because PM2.5 changes slowly from day to day.

## Results

Evaluated on a held-out test set (forecasts made from 1 Jan to 16 Dec 2026, 350 days), with models trained on 2023-2025. Lower is better.

| Model | MAE (µg/m³) | RMSE (µg/m³) |
|---|---|---|
| Persistence baseline (tomorrow = today) | 5.27 | 7.51 |
| 7-day average | 6.29 | 8.20 |
| Linear Regression | 5.31 | 7.11 |
| Random Forest | 5.27 | 7.29 |
| XGBoost | 5.14 | 7.19 |
| **XGBoost, predicting the daily change (final)** | **5.02** | **7.08** |

The final model is **4.7% lower in MAE and 5.7% lower in RMSE** than the baseline.

### Key findings

- **Strong seasonality.** PM2.5 is highest in January to March (monthly averages of about 37 to 49 µg/m³), lowest in July and August (about 10), with a second rise from October to December.
- **Frequent guideline exceedance.** 60% to 73% of days each year are above the WHO 24-hour guideline of 15 µg/m³.
- **Same-day weather is a weak predictor.** Humidity (-0.36), rain (-0.24) and wind (-0.18) correlate only modestly with PM2.5. Today's PM2.5 dominates the model.
- **Persistence is a hard baseline.** Gains are modest, and they are not consistent: across five expanding-window time-series folds, the final model beat the baseline only in the last fold, the one with the most training data (MAE 4.21 vs 4.52). With about four years of data, the evidence for a real improvement is limited.
- **Predicting the change helps a little.** Modelling tomorrow minus today, then adding today's value back, beat predicting the level directly (MAE 5.02 vs 5.14).

## Selected figures

![Average PM2.5 by month](reports/pm25_by_month.png)

![PM2.5 by month and year](reports/pm25_heatmap.png)

![Correlations](reports/correlations.png)

![XGBoost forecast vs actual, 2026](reports/model_forecast.png)

_Forecast plot above is from the XGBoost level model, before the final change-based model was chosen._

![Error by month](reports/error_by_month.png)

![Feature importance](reports/feature_importance.png)

## How it works

1. **Collect** hourly PM2.5, PM10 and weather for Bangkok (2023-01-01 to 2026-12-17) from the Open-Meteo APIs.
2. **Clean** and aggregate to daily values (means, with rainfall summed), then merge into one table of 1,447 days.
3. **Explore** seasonality, year-to-year variation, WHO guideline exceedance and correlations.
4. **Engineer features** (15): today's PM2.5, lags (1, 2, 3, 7 days), rolling means (3, 7, 14 days), day-over-day change, today's weather, and month encoded as sine and cosine. The target is the next day's PM2.5. Every feature uses only information available by the end of today, so there is no leakage.
5. **Validate** with a chronological split (train 2023-2025, test 2026) and five-fold expanding-window time-series cross-validation.
6. **Model** with Linear Regression, Random Forest and XGBoost against two baselines, then test XGBoost variants (level vs change target, with and without day of week).
7. **Deploy** a Streamlit dashboard with the latest value, a next-day forecast, history, backtest and model comparison.

## Project structure

```
thailand-pm25-forecast/
├── app.py                  # Streamlit dashboard
├── .streamlit/config.toml  # dashboard theme
├── data/
│   ├── raw/                # hourly PM2.5 and weather CSVs
│   └── processed/          # daily table
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_features.ipynb
│   └── 05_modeling.ipynb   # baselines, models, evaluation, cross-validation
├── src/
│   ├── data.py             # download and clean data
│   ├── features.py         # feature engineering
│   ├── model.py            # model and metrics
│   └── train.py            # train and report results
├── reports/                # figures and result tables
├── requirements.txt        # packages for src/ and the app
└── requirements-dev.txt    # full pinned environment (generated on Windows)
```

## Getting started

```bash
git clone https://github.com/YOUR-USERNAME/thailand-pm25-forecast.git
cd thailand-pm25-forecast

python -m venv venv
venv\Scripts\activate          # Windows; on macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python -m src.train            # prints baseline vs model results
streamlit run app.py           # opens the dashboard
```

To run the notebooks, install the full environment instead (`pip install -r requirements-dev.txt`) and select the `venv` kernel in Jupyter or VS Code.

To re-download the data (optional, the processed data is already in the repo):

```bash
python -m src.data
```

## Limitations

- PM2.5 is **modelled** (CAMS), not measured by ground sensors, so absolute levels may differ from station readings.
- One location, about four years of data and a single test year (2026).
- Gains over persistence are modest and not consistent across time windows.
- The final configuration was chosen after viewing the 2026 results, and four XGBoost variants were compared, so the reported test score is slightly optimistic.
- The training years include the unusually severe 2023 season, so the test period differs from the training period.
- Hyperparameters were set by hand and not tuned.
- The forecast is one day ahead only and is not intended for health decisions.

## Future work

- Add ground-station data (for example Air4Thai) and compare it with the modelled data.
- Extend the history and add more cities.
- Add predictors related to PM2.5 sources, such as fire hotspot counts, and forecast several days ahead.
- Reframe the task as classifying high-pollution days and report precision and recall.
- Tune hyperparameters with time-series cross-validation and add prediction intervals.

## Data and credits

- Air quality: CAMS ENSEMBLE data provider, accessed through the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api).
- Weather: [Open-Meteo](https://open-meteo.com/) Historical Weather API.
- WHO reference value: 2021 air quality guideline, 15 µg/m³ 24-hour mean for PM2.5.