# Thailand PM2.5 Forecasting

## Overview
Fine particulate matter (PM2.5) is a recurring health problem in Thailand, especially during the burning season from January to April. This project builds an end-to-end machine learning pipeline that predicts **next-day PM2.5 levels in Bangkok** from historical air quality and weather data.

## Problem Statement
Can we accurately forecast tomorrow's PM2.5 concentration from recent PM2.5 readings and weather conditions (temperature, humidity, wind, rainfall)?

## Objectives
- Collect and combine public air quality and weather data from 2-3 years.
- Explore seasonal patterns and the factors that drive PM2.5.
- Build and compare forecasting models against a simple baseline ("tomorrow = today").
- Present the results in an interactive dashboard.

## Data Sources
- Air4Thai / OpenAQ: daily PM2.5 measurements
- Open-Meteo API: historical weather data
- PM2.5: CAMS ENSEMBLE data via Open-Meteo Air Quality API (modelled, not ground-station)
- Weather: Open-Meteo Historical Weather API

## Methods
Data cleaning, exploratory analysis, lag and calendar feature engineering, time-based train/test split, and model comparison (Linear Regression, Random Forest, XGBoost).

## Evaluation
Mean Absolute Error (MAE) and RMSE, compared against the baseline model.

## Tools
Python, pandas, NumPy, scikit-learn, matplotlib, Jupyter, Streamlit, Git/GitHub.

## Project Structure