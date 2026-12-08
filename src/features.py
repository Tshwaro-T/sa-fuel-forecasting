"""
Phase 2: Exploratory Data Analysis & Time-Series Feature Engineering.
- Pulls raw_macro_daily and raw_sa_fuel_monthly from PostgreSQL.
- Aggregates daily macro data to monthly means and intra-month volatility (std).
- Engineers strictly lagged features (lags, rolling averages, volatility, seasonality)
  with ZERO data leakage.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd
from src.db import get_engine

TARGET_COL = "petrol_95_inland_change_cents"

FEATURE_COLS: List[str] = [
    "brent_lag1",
    "usdzar_lag1",
    "zar_per_bbl_lag1",
    "brent_mom_pct_lag1",
    "usdzar_mom_pct_lag1",
    "zar_per_bbl_diff_lag1",
    "brent_roll3_mean",
    "usdzar_roll3_mean",
    "zar_per_bbl_roll3_mean",
    "zar_per_bbl_roll6_mean",
    "brent_volatility_lag1",
    "usdzar_volatility_lag1",
    "zar_per_bbl_roll3_std",
    "fuel_change_lag1",
    "month_sin",
    "month_cos",
]


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily macro and monthly SA fuel tables from PostgreSQL."""
    engine = get_engine()
    macro_df = pd.read_sql(
        "SELECT trade_date, brent_usd, usdzar FROM raw_macro_daily ORDER BY trade_date;",
        engine,
    )
    fuel_df = pd.read_sql(
        """
        SELECT
            price_date,
            petrol_95_inland_cents,
            petrol_95_coastal_cents,
            diesel_50ppm_inland_cents,
            petrol_95_inland_change_cents
        FROM raw_sa_fuel_monthly
        ORDER BY price_date;
        """,
        engine,
    )
    return macro_df, fuel_df


def build_feature_dataset() -> pd.DataFrame:
    """
    Merge monthly macro aggregates with SA fuel prices and engineer
    strictly lagged time-series features (no data leakage).
    """
    macro_df, fuel_df = load_raw_data()

    if macro_df.empty or fuel_df.empty:
        raise ValueError("Database tables are empty. Run `python -m src.ingest` first.")

    # 1. Align daily macro data to month-start timestamps
    macro_df["trade_date"] = pd.to_datetime(macro_df["trade_date"])
    macro_df["price_date"] = macro_df["trade_date"].dt.to_period("M").dt.to_timestamp()
    macro_df["zar_per_bbl"] = macro_df["brent_usd"] * macro_df["usdzar"]

    monthly_macro = (
        macro_df.groupby("price_date", as_index=False)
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
    # Fill single-day month std NaNs with 0.0
    monthly_macro["brent_std"] = monthly_macro["brent_std"].fillna(0.0)
    monthly_macro["usdzar_std"] = monthly_macro["usdzar_std"].fillna(0.0)

    # 2. Align fuel table dates to month-start and merge chronologically
    fuel_df["price_date"] = pd.to_datetime(fuel_df["price_date"]).dt.to_period("M").dt.to_timestamp()
    df = pd.merge(fuel_df, monthly_macro, on="price_date", how="inner")
    df = df.sort_values("price_date").reset_index(drop=True)

    # 3. Engineer strictly lagged features (shift(1) ensures we only use info known BEFORE month t)
    df["brent_lag1"] = df["brent_mean"].shift(1)
    df["usdzar_lag1"] = df["usdzar_mean"].shift(1)
    df["zar_per_bbl_lag1"] = df["zar_per_bbl_mean"].shift(1)

    # Month-over-month momentum (change from t-2 to t-1)
    df["brent_mom_pct_lag1"] = df["brent_mean"].pct_change().shift(1) * 100.0
    df["usdzar_mom_pct_lag1"] = df["usdzar_mean"].pct_change().shift(1) * 100.0
    df["zar_per_bbl_diff_lag1"] = df["zar_per_bbl_mean"].diff().shift(1)

    # Rolling averages (shifted by 1 so current month is never included)
    df["brent_roll3_mean"] = df["brent_mean"].rolling(window=3).mean().shift(1)
    df["usdzar_roll3_mean"] = df["usdzar_mean"].rolling(window=3).mean().shift(1)
    df["zar_per_bbl_roll3_mean"] = df["zar_per_bbl_mean"].rolling(window=3).mean().shift(1)
    df["zar_per_bbl_roll6_mean"] = df["zar_per_bbl_mean"].rolling(window=6).mean().shift(1)

    # Volatility indicators (intra-month daily std & 3-month rolling std, shifted by 1)
    df["brent_volatility_lag1"] = df["brent_std"].shift(1)
    df["usdzar_volatility_lag1"] = df["usdzar_std"].shift(1)
    df["zar_per_bbl_roll3_std"] = df["zar_per_bbl_mean"].rolling(window=3).std().shift(1)

    # Autoregressive target lag (prior month's fuel adjustment)
    df["fuel_change_lag1"] = df[TARGET_COL].shift(1)

    # Cyclical calendar encoding (captures seasonal refinery/demand cycles)
    month_num = df["price_date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month_num / 12.0)

    # 4. Drop initial warm-up rows with NaNs created by lags & 6-month rolling windows
    clean_df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).reset_index(drop=True)
    return clean_df


def run_eda_summary() -> None:
    """Print EDA summary, top feature correlations, and verify zero NaNs / leakage."""
    df = build_feature_dataset()

    print("=== SA FUEL FEATURE DATASET SUMMARY ===")
    print(f"Total clean monthly rows : {len(df)}")
    print(f"Date range               : {df['price_date'].min().date()} -> {df['price_date'].max().date()}")
    print(f"Feature count            : {len(FEATURE_COLS)}")
    print(f"Missing values (NaNs)    : {int(df[FEATURE_COLS + [TARGET_COL]].isna().sum().sum())}")

    # Verify strict chronological ordering
    assert df["price_date"].is_monotonic_increasing, "Dates are not strictly sorted!"

    print("\n=== TARGET STATS (petrol_95_inland_change_cents) ===")
    print(df[TARGET_COL].describe().round(2).to_string())

    print("\n=== TOP CORRELATIONS WITH NEXT-MONTH FUEL ADJUSTMENT ===")
    corrs = df[FEATURE_COLS].corrwith(df[TARGET_COL]).sort_values(key=abs, ascending=False)
    print(corrs.round(3).to_string())


if __name__ == "__main__":
    run_eda_summary()