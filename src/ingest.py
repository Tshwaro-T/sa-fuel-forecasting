"""
Live automated ETL ingestion pipeline:
1. Fetches daily Brent Crude (BZ=F) and USD/ZAR (USDZAR=X) from Yahoo Finance.
2. Cleans, aligns dates, and forward-fills market holiday gaps.
3. Upserts into PostgreSQL (raw_macro_daily & raw_sa_fuel_monthly).
4. Gracefully falls back to seed_fallback.py if Yahoo Finance is unavailable.
"""

import pandas as pd
import yfinance as yf
from src.seed_fallback import (
    build_sa_fuel_monthly_from_macro,
    generate_fallback_macro_daily,
    upsert_macro_daily,
    upsert_sa_fuel_monthly,
)


def _extract_close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Safely extract the Close price series across yfinance single or MultiIndex formats."""
    if df.empty:
        raise ValueError(f"No data returned from Yahoo Finance for {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        if ("Close", ticker) in df.columns:
            series = df[("Close", ticker)]
        elif "Close" in df.columns.get_level_values(0):
            series = df["Close"].iloc[:, 0]
        else:
            raise KeyError(f"Could not find Close column for {ticker}")
    else:
        series = df["Close"]

    return pd.to_numeric(series, errors="coerce")


def fetch_live_macro_daily(start_date: str = "2019-01-01") -> pd.DataFrame:
    """Download and align Brent Crude and USD/ZAR daily closing prices."""
    print(f"Fetching live Brent Crude (BZ=F) and USD/ZAR (USDZAR=X) from {start_date}...")
    brent_raw = yf.download("BZ=F", start=start_date, progress=False, auto_adjust=True)
    usdzar_raw = yf.download("USDZAR=X", start=start_date, progress=False, auto_adjust=True)

    brent_s = _extract_close_series(brent_raw, "BZ=F").rename("brent_usd")
    usdzar_s = _extract_close_series(usdzar_raw, "USDZAR=X").rename("usdzar")

    # Combine on date index, sort chronologically, forward-fill holiday gaps, drop leading NaNs
    combined = pd.concat([brent_s, usdzar_s], axis=1).sort_index()
    combined = combined.ffill().dropna()

    combined = combined.reset_index()
    date_col = combined.columns[0]
    combined = combined.rename(columns={date_col: "trade_date"})
    combined["trade_date"] = pd.to_datetime(combined["trade_date"]).dt.date
    combined["brent_usd"] = combined["brent_usd"].round(2)
    combined["usdzar"] = combined["usdzar"].round(4)

    return combined[["trade_date", "brent_usd", "usdzar"]]


def run_ingestion() -> None:
    """Execute the full live ETL pipeline with automatic fallback."""
    try:
        macro_df = fetch_live_macro_daily(start_date="2019-01-01")
        if len(macro_df) < 100:
            raise ValueError(f"Unexpectedly small dataset ({len(macro_df)} rows).")
        source_label = "live_yfinance"
    except Exception as exc:
        print(f"Live fetch failed ({exc}). Switching to deterministic fallback...")
        macro_df = generate_fallback_macro_daily()
        source_label = "offline_fallback"

    n_macro = upsert_macro_daily(macro_df)
    print(f"[{source_label}] Upserted {n_macro} daily rows into raw_macro_daily.")

    fuel_df = build_sa_fuel_monthly_from_macro(macro_df)
    n_fuel = upsert_sa_fuel_monthly(fuel_df)
    print(f"[{source_label}] Upserted {n_fuel} monthly rows into raw_sa_fuel_monthly.")
    print("ETL pipeline completed successfully!")


if __name__ == "__main__":
    run_ingestion()