"""Streamlit dashboard: Bangkok PM2.5 history, 2026 backtest and next-day forecast."""
import altair as alt
import pandas as pd
import streamlit as st

from src.features import build_features
from src.model import evaluate, fit_change_model, predict_next_day

WHO_LIMIT = 15  # WHO 2021 24-hour guideline, µg/m³
INK, MUTED, RULE, ACCENT = "#1C1C1A", "#6B675F", "#E4DFD4", "#B5472B"

st.set_page_config(page_title="Bangkok PM2.5 forecast", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500&family=Newsreader:wght@400;500;600&display=swap');

html, body, .stApp, .stMarkdown, p, li, label, button {font-family: 'IBM Plex Sans', sans-serif;}

#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 880px; padding-top: 3.5rem;}

.title {font-family: 'Newsreader', serif; font-size: 2.7rem; font-weight: 500;
    line-height: 1.1; letter-spacing: -0.01em; color: #1C1C1A; margin: 0 0 0.5rem;}

[data-testid="stMetric"] {background: none; border: none; border-radius: 0;
    border-top: 1px solid #1C1C1A; padding: 10px 0 0 0;}
[data-testid="stMetricLabel"] p {color: #6B675F; font-size: 0.85rem;}
[data-testid="stMetricValue"] {font-family: 'Newsreader', serif; font-weight: 500;
    font-size: 2.4rem; font-variant-numeric: lining-nums tabular-nums;}
</style>
""",
    unsafe_allow_html=True,
)


def style(chart):
    return (
        chart.properties(height=300, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor=RULE, domain=False, tickColor=RULE,
                        labelColor=MUTED, titleColor=MUTED,
                        labelFont="IBM Plex Sans", titleFont="IBM Plex Sans")
        .configure_axisX(grid=False)
        .configure_legend(labelColor=MUTED, labelFont="IBM Plex Sans")
    )


def level(v):
    """Simplified display bands (my own cutoffs, not an official AQI)."""
    if v <= 15:
        return "Low", "#5B8C5A"
    if v <= 35:
        return "Moderate", "#C9A227"
    if v <= 55:
        return "High", "#D2691E"
    return "Very high", "#A63A2B"


@st.cache_data
def load_data():
    return pd.read_csv(
        "data/processed/bangkok_daily.csv", index_col="date", parse_dates=True
    )


@st.cache_data
def run_model():
    df = load_data()
    feat = build_features(df)
    features = [c for c in feat.columns if c != "target"]
    train, test = feat.loc[:"2025-12-31"], feat.loc["2026-01-01":]

    # Backtest: train on 2023-2025, predict 2026
    backtest_model = fit_change_model(train, features)
    pred = predict_next_day(backtest_model, test[features])
    mae, rmse = evaluate(test["target"], pred)
    base_mae, base_rmse = evaluate(test["target"], test["pm25"])
    backtest = pd.DataFrame(
        {"Actual": test["target"].values, "Forecast": pred},
        index=test.index + pd.Timedelta(days=1),  # the date each value applies to
    )

    # Final model: train on everything, forecast the day after the latest data
    final_model = fit_change_model(feat, features)
    latest = build_features(df, with_target=False).iloc[[-1]]
    forecast = float(predict_next_day(final_model, latest[features])[0])

    return {
        "backtest": backtest,
        "mae": mae, "rmse": rmse,
        "base_mae": base_mae, "base_rmse": base_rmse,
        "last_date": latest.index[0],
        "last_value": float(latest["pm25"].iloc[0]),
        "forecast_date": latest.index[0] + pd.Timedelta(days=1),
        "forecast": forecast,
    }


df = load_data()
res = run_model()
label, color = level(res["forecast"])

st.markdown("<div class='title'>Bangkok PM2.5, one day ahead</div>", unsafe_allow_html=True)
st.caption(
    "A machine-learning forecast built on modelled air quality and weather data "
    f"(CAMS via Open-Meteo, 2023 to {res['last_date']:%d %B %Y}). It predicts the day "
    "after the latest data in the project and is not a live feed."
)
st.write("")

c1, c2, c3 = st.columns(3, gap="large")
c1.metric(f"Latest data, {res['last_date']:%d %b %Y}", f"{res['last_value']:.1f} µg/m³")
c2.metric(
    f"Forecast for {res['forecast_date']:%d %b %Y}",
    f"{res['forecast']:.1f} µg/m³",
    f"{res['forecast'] - res['last_value']:+.1f} vs latest",
    delta_color="inverse",
)
c3.metric(
    "Test error in 2026 (MAE)",
    f"{res['mae']:.2f} µg/m³",
    f"{res['mae'] - res['base_mae']:+.2f} vs baseline",
    delta_color="inverse",
)

st.markdown(
    f"<p style='margin:1.2rem 0 0.2rem;font-size:0.95rem;'>"
    f"<span style='display:inline-block;width:10px;height:10px;background:{color};"
    f"margin-right:8px;'></span>Forecast level: <b>{label}</b></p>"
    f"<p style='color:{MUTED};font-size:0.8rem;margin:0 0 1.5rem;'>"
    f"Simplified bands, not an official AQI. WHO 24-hour guideline: {WHO_LIMIT} µg/m³.</p>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["History", "2026 backtest", "Model"])

with tab1:
    hist = df["pm25"].rename("pm25").reset_index()
    line = alt.Chart(hist).mark_line(color=INK, strokeWidth=1.1).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)"),
    )
    rule = alt.Chart(pd.DataFrame({"y": [WHO_LIMIT]})).mark_rule(
        color=ACCENT, strokeDash=[4, 4]
    ).encode(y="y:Q")
    note = alt.Chart(
        pd.DataFrame({"y": [WHO_LIMIT], "t": [f"WHO guideline, {WHO_LIMIT}"]})
    ).mark_text(align="left", dx=4, dy=-7, color=ACCENT, fontSize=11).encode(
        y="y:Q", text="t:N", x=alt.value(2)
    )
    st.altair_chart(style(line + rule + note), theme=None)

with tab2:
    bt = (
        res["backtest"].rename_axis("date").reset_index()
        .melt("date", var_name="Series", value_name="pm25")
    )
    chart = alt.Chart(bt).mark_line(strokeWidth=1.2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)"),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(domain=["Actual", "Forecast"], range=[INK, ACCENT]),
            legend=alt.Legend(orient="top", title=None),
        ),
    )
    st.altair_chart(style(chart), theme=None)
    st.caption("Model trained on 2023 to 2025 and tested on 2026.")

with tab3:
    st.dataframe(
        pd.DataFrame(
            {"MAE": [res["base_mae"], res["mae"]], "RMSE": [res["base_rmse"], res["rmse"]]},
            index=["Persistence (baseline)", "XGBoost, predicting change"],
        ).round(2)
    )
    st.markdown(
        "- PM2.5 is **modelled** (CAMS), not measured by ground sensors.\n"
        "- About four years of data and a single test year (2026).\n"
        "- The model beats the 'tomorrow = today' baseline by only about 5% in MAE, "
        "and not in every time window.\n"
        "- Not for health decisions."
    )