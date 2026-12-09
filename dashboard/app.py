"""
Phase 5: Minimalist Interactive Streamlit Dashboard.
- Displays historical South African Petrol 95 Inland trends from PostgreSQL.
- Calls the live FastAPI /predict endpoint for next-month forecasts (cents/liter).
- Includes interactive What-If sliders (Brent Crude & USD/ZAR) and SHAP driver charts.
"""

import os
import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

st.set_page_config(
    page_title="SA Fuel & Macro-Economic Forecast",
    page_icon="⛽",
    layout="wide",
)


def get_secret(key: str, default: str = "") -> str:
    """Read from local .env first; only fall back to st.secrets on Streamlit Cloud."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        return str(st.secrets[key]).strip()
    except Exception:
        return default

API_BASE_URL = get_secret("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
RAW_DB_URL = get_secret("DATABASE_URL", "")


@st.cache_data(ttl=600)
def load_historical_data(db_url: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load monthly SA fuel prices and daily macro indicators from PostgreSQL."""
    if not db_url:
        return pd.DataFrame(), pd.DataFrame()

    normalized_url = re.sub(
        r"^postgres(?:ql)?(?:\+\w+)?://", "postgresql+psycopg2://", db_url
    )
    engine = create_engine(normalized_url, pool_pre_ping=True)

    fuel_df = pd.read_sql(
        """
        SELECT price_date, petrol_95_inland_cents, petrol_95_coastal_cents,
               diesel_50ppm_inland_cents, petrol_95_inland_change_cents
        FROM raw_sa_fuel_monthly
        ORDER BY price_date;
        """,
        engine,
    )
    macro_df = pd.read_sql(
        "SELECT trade_date, brent_usd, usdzar FROM raw_macro_daily ORDER BY trade_date;",
        engine,
    )
    fuel_df["price_date"] = pd.to_datetime(fuel_df["price_date"])
    macro_df["trade_date"] = pd.to_datetime(macro_df["trade_date"])
    return fuel_df, macro_df


def build_latest_feature_payload(
    fuel_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    brent_override: Optional[float] = None,
    usdzar_override: Optional[float] = None,
) -> Dict[str, float]:
    """Build the 16 strictly lagged features for next month's prediction."""
    if fuel_df.empty or macro_df.empty:
        brent = brent_override if brent_override is not None else 78.5
        usdzar = usdzar_override if usdzar_override is not None else 18.25
        zar_bbl = brent * usdzar
        return {
            "brent_lag1": round(brent, 2),
            "usdzar_lag1": round(usdzar, 4),
            "zar_per_bbl_lag1": round(zar_bbl, 2),
            "brent_mom_pct_lag1": 1.5,
            "usdzar_mom_pct_lag1": 0.8,
            "zar_per_bbl_diff_lag1": 35.0,
            "brent_roll3_mean": round(brent * 0.98, 2),
            "usdzar_roll3_mean": round(usdzar * 0.99, 4),
            "zar_per_bbl_roll3_mean": round(zar_bbl * 0.97, 2),
            "zar_per_bbl_roll6_mean": round(zar_bbl * 0.96, 2),
            "brent_volatility_lag1": 2.1,
            "usdzar_volatility_lag1": 0.22,
            "zar_per_bbl_roll3_std": 42.0,
            "fuel_change_lag1": 15.0,
            "month_sin": 0.5,
            "month_cos": 0.866,
        }

    m = macro_df.copy()
    m["price_date"] = m["trade_date"].dt.to_period("M").dt.to_timestamp()
    m["zar_per_bbl"] = m["brent_usd"] * m["usdzar"]

    monthly = (
        m.groupby("price_date", as_index=False)
        .agg(
            brent_mean=("brent_usd", "mean"),
            usdzar_mean=("usdzar", "mean"),
            zar_per_bbl_mean=("zar_per_bbl", "mean"),
            brent_std=("brent_usd", "std"),
            usdzar_std=("usdzar", "std"),
        )
        .sort_values("price_date")
        .reset_index(drop=True)
    )
    monthly["brent_std"] = monthly["brent_std"].fillna(0.0)
    monthly["usdzar_std"] = monthly["usdzar_std"].fillna(0.0)

    # Apply What-If scenario overrides to the latest month if provided
    if brent_override is not None:
        monthly.loc[monthly.index[-1], "brent_mean"] = brent_override
    if usdzar_override is not None:
        monthly.loc[monthly.index[-1], "usdzar_mean"] = usdzar_override
    monthly["zar_per_bbl_mean"] = monthly["brent_mean"] * monthly["usdzar_mean"]

    latest = monthly.iloc[-1]
    prev = monthly.iloc[-2] if len(monthly) > 1 else latest
    next_month = (latest["price_date"] + pd.DateOffset(months=1)).month

    brent_mom = ((latest["brent_mean"] - prev["brent_mean"]) / prev["brent_mean"]) * 100.0
    usdzar_mom = ((latest["usdzar_mean"] - prev["usdzar_mean"]) / prev["usdzar_mean"]) * 100.0
    zar_bbl_diff = latest["zar_per_bbl_mean"] - prev["zar_per_bbl_mean"]

    return {
        "brent_lag1": round(float(latest["brent_mean"]), 2),
        "usdzar_lag1": round(float(latest["usdzar_mean"]), 4),
        "zar_per_bbl_lag1": round(float(latest["zar_per_bbl_mean"]), 2),
        "brent_mom_pct_lag1": round(float(brent_mom), 2),
        "usdzar_mom_pct_lag1": round(float(usdzar_mom), 2),
        "zar_per_bbl_diff_lag1": round(float(zar_bbl_diff), 2),
        "brent_roll3_mean": round(float(monthly["brent_mean"].tail(3).mean()), 2),
        "usdzar_roll3_mean": round(float(monthly["usdzar_mean"].tail(3).mean()), 4),
        "zar_per_bbl_roll3_mean": round(float(monthly["zar_per_bbl_mean"].tail(3).mean()), 2),
        "zar_per_bbl_roll6_mean": round(float(monthly["zar_per_bbl_mean"].tail(6).mean()), 2),
        "brent_volatility_lag1": round(float(latest["brent_std"]), 3),
        "usdzar_volatility_lag1": round(float(latest["usdzar_std"]), 4),
        "zar_per_bbl_roll3_std": round(float(monthly["zar_per_bbl_mean"].tail(3).std() or 0.0), 2),
        "fuel_change_lag1": round(float(fuel_df["petrol_95_inland_change_cents"].iloc[-1]), 2),
        "month_sin": round(float(np.sin(2 * np.pi * next_month / 12.0)), 4),
        "month_cos": round(float(np.cos(2 * np.pi * next_month / 12.0)), 4),
    }


def call_prediction_api(payload: Dict[str, float]) -> Dict:
    """Call FastAPI /predict endpoint with a 60s timeout for cloud cold starts."""
    resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


# --- UI HEADER ---
st.title("⛽ SA Fuel & Macro-Economic Forecasting System")
st.caption(
    "Next-month South African Petrol 95 (Inland) price adjustment forecast powered by PostgreSQL, XGBoost, FastAPI & SHAP."
)

# Load database history
try:
    fuel_df, macro_df = load_historical_data(RAW_DB_URL)
except Exception as db_exc:
    st.warning(f"Database connection unavailable ({db_exc}). Showing scenario mode only.")
    fuel_df, macro_df = pd.DataFrame(), pd.DataFrame()

# --- SIDEBAR: WHAT-IF SCENARIO CONTROLS ---
st.sidebar.header("Macro Scenario Controls")
default_brent = float(macro_df["brent_usd"].tail(20).mean()) if not macro_df.empty else 78.5
default_usdzar = float(macro_df["usdzar"].tail(20).mean()) if not macro_df.empty else 18.25

use_what_if = st.sidebar.toggle("Enable What-If Simulator", value=False)
if use_what_if:
    brent_input = st.sidebar.slider("Brent Crude Oil (USD/bbl)", 40.0, 130.0, round(default_brent, 1), 0.5)
    usdzar_input = st.sidebar.slider("USD/ZAR Exchange Rate (R)", 13.0, 22.0, round(default_usdzar, 2), 0.05)
else:
    brent_input = None
    usdzar_input = None
    st.sidebar.info(
        f"**Latest Market Averages**\n\n"
        f"- Brent Crude: **${default_brent:.2f}/bbl**\n"
        f"- USD/ZAR: **R{default_usdzar:.2f}**"
    )

payload = build_latest_feature_payload(fuel_df, macro_df, brent_input, usdzar_input)

# --- CALL FASTAPI ---
with st.spinner("Generating next-month forecast & SHAP explanation (waking cloud API if idle)..."):
    try:
        prediction = call_prediction_api(payload)
    except Exception as api_exc:
        st.error(f"Could not reach FastAPI at `{API_BASE_URL}/predict`. Error: {api_exc}")
        st.stop()

# --- TOP KPI METRICS ---
pred_cents = prediction["predicted_change_cents"]
sign = "+" if pred_cents > 0 else ""
latest_price = float(fuel_df["petrol_95_inland_cents"].iloc[-1]) if not fuel_df.empty else 2250.0
projected_price = latest_price + pred_cents

col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Predicted Next-Month Change",
    f"{sign}{pred_cents:.1f} c/L",
    delta=prediction["direction"],
    delta_color="inverse",
)
col2.metric(
    "Projected Petrol 95 (Inland)",
    f"R{projected_price / 100:.2f} / L",
    delta=f"{sign}{pred_cents:.1f} c/L",
    delta_color="inverse",
)
col3.metric("Primary Macro Driver", prediction["primary_driver"])
col4.metric(
    "Brent vs. Rand SHAP",
    f"Oil: {prediction['brent_shap_impact']:+.1f} c",
    delta=f"ZAR: {prediction['usdzar_shap_impact']:+.1f} c",
    delta_color="off",
)

st.divider()

# --- CHARTS ROW ---
left_col, right_col = st.columns([1.3, 1.0])

with left_col:
    st.subheader("Historical SA Petrol 95 Inland Price (R/Liter)")
    if not fuel_df.empty:
        plot_df = fuel_df.copy()
        plot_df["petrol_95_rands"] = plot_df["petrol_95_inland_cents"] / 100.0
        fig_price = px.line(
            plot_df,
            x="price_date",
            y="petrol_95_rands",
            labels={"price_date": "Month", "petrol_95_rands": "Price (ZAR / Liter)"},
            template="plotly_white",
        )
        fig_price.update_traces(line=dict(color="#1f77b4", width=2.5))
        fig_price.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360)
        st.plotly_chart(fig_price, use_container_width=True)
    else:
        st.info("Connect DATABASE_URL to display historical price trends.")

with right_col:
    st.subheader("SHAP Driver Breakdown (Cents/Liter Impact)")
    shap_items = sorted(
        prediction["shap_breakdown"].items(),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:8]
    shap_df = pd.DataFrame(shap_items, columns=["Feature", "SHAP Impact (c/L)"])
    shap_df["Color"] = shap_df["SHAP Impact (c/L)"].apply(
        lambda v: "#d62728" if v > 0 else "#2ca02c"
    )
    shap_df = shap_df.iloc[::-1]  # Largest impact at top

    fig_shap = go.Figure(
        go.Bar(
            x=shap_df["SHAP Impact (c/L)"],
            y=shap_df["Feature"],
            orientation="h",
            marker_color=shap_df["Color"],
        )
    )
    fig_shap.update_layout(
        xaxis_title="Impact on Next-Month Change (c/L)",
        yaxis_title="",
        template="plotly_white",
        margin=dict(l=10, r=10, t=10, b=10),
        height=360,
    )
    st.plotly_chart(fig_shap, use_container_width=True)