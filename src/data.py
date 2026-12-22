"""Download and clean Bangkok air quality and weather data."""
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 13.7563, 100.5018
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_hourly(url, variables, start, end):
    params = {
        "latitude": LAT, "longitude": LON,
        "hourly": ",".join(variables),
        "start_date": start, "end_date": end,
        "timezone": "Asia/Bangkok",
    }
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return pd.DataFrame(response.json()["hourly"])


def fetch_by_year(url, variables, start_year, end_date):
    frames = []
    last_year = int(end_date[:4])
    for year in range(start_year, last_year + 1):
        end = f"{year}-12-31" if year < last_year else end_date
        frames.append(fetch_hourly(url, variables, f"{year}-01-01", end))
    return pd.concat(frames, ignore_index=True)


def to_daily(air, weather):
    air = air.assign(time=pd.to_datetime(air["time"])).set_index("time")
    weather = weather.assign(time=pd.to_datetime(weather["time"])).set_index("time")
    air_daily = air.resample("D").agg({"pm2_5": "mean", "pm10": "mean"})
    weather_daily = weather.resample("D").agg({
        "temperature_2m": "mean", "relative_humidity_2m": "mean",
        "wind_speed_10m": "mean", "precipitation": "sum",
    })
    df = air_daily.join(weather_daily).rename(columns={
        "pm2_5": "pm25", "temperature_2m": "temp",
        "relative_humidity_2m": "humidity", "wind_speed_10m": "wind",
        "precipitation": "rain",
    })
    df.index.name = "date"
    return df


def main(start_year=2023, end_date="2026-12-17"):
    raw, processed = Path("data/raw"), Path("data/processed")
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    air = fetch_by_year(AIR_URL, ["pm2_5", "pm10"], start_year, end_date)
    weather = fetch_by_year(
        WEATHER_URL,
        ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"],
        start_year, end_date,
    )
    air.to_csv(raw / "bangkok_pm25_hourly.csv", index=False)
    weather.to_csv(raw / "bangkok_weather_hourly.csv", index=False)
    to_daily(air, weather).to_csv(processed / "bangkok_daily.csv")


if __name__ == "__main__":
    main()