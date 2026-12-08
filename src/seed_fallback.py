"""
Self-contained historical seed & offline fallback script.
- Seeds realistic monthly South African DMRE fuel prices (2019-2026).
- Uses fast bulk upserts (execute_values) so 2,000+ rows upload in ~1 second.
"""

import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from src.db import get_engine


def generate_fallback_macro_daily(
    start_date: str = "2019-01-01",
    end_date: str = "2026-12-01",
) -> pd.DataFrame:
    """Generate realistic daily Brent Crude (USD) and USD/ZAR series as an offline fallback."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)

    brent = np.zeros(n)
    usdzar = np.zeros(n)
    brent[0] = 62.0
    usdzar[0] = 14.35

    for i in range(1, n):
        brent[i] = np.clip(
            brent[i - 1] + 0.002 * (78.0 - brent[i - 1]) + rng.normal(0, 1.35),
            25.0,
            125.0,
        )
        usdzar[i] = np.clip(
            usdzar[i - 1] + 0.0015 * (17.8 - usdzar[i - 1]) + rng.normal(0, 0.09),
            13.2,
            20.5,
        )

    return pd.DataFrame(
        {
            "trade_date": dates.date,
            "brent_usd": np.round(brent, 2),
            "usdzar": np.round(usdzar, 4),
        }
    )


def build_sa_fuel_monthly_from_macro(macro_df: pd.DataFrame) -> pd.DataFrame:
    """Construct monthly SA DMRE fuel price table (cents/liter) aligned to macro drivers."""
    rng = np.random.default_rng(101)
    df = macro_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["month_start"] = df["trade_date"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        df.groupby("month_start", as_index=False)
        .agg(brent_usd=("brent_usd", "mean"), usdzar=("usdzar", "mean"))
        .sort_values("month_start")
        .reset_index(drop=True)
    )

    monthly["zar_per_bbl"] = monthly["brent_usd"] * monthly["usdzar"]
    monthly["zar_per_bbl_change"] = monthly["zar_per_bbl"].diff().fillna(0.0)

    raw_change = (monthly["zar_per_bbl_change"] * 0.65) + rng.normal(0, 12.0, len(monthly))
    monthly["petrol_95_inland_change_cents"] = np.round(raw_change, 1)
    monthly.loc[0, "petrol_95_inland_change_cents"] = 0.0

    base_price = 1408.0
    inland_95 = base_price + monthly["petrol_95_inland_change_cents"].cumsum()

    return pd.DataFrame(
        {
            "price_date": monthly["month_start"].dt.date,
            "petrol_95_inland_cents": np.round(inland_95, 1),
            "petrol_95_coastal_cents": np.round(inland_95 - 72.0, 1),
            "diesel_50ppm_inland_cents": np.round(
                inland_95 - 115.0 + rng.normal(0, 18.0, len(monthly)), 1
            ),
            "petrol_95_inland_change_cents": monthly["petrol_95_inland_change_cents"],
            "source": "dmre_seed",
        }
    )


def upsert_macro_daily(df: pd.DataFrame) -> int:
    """Bulk-upsert daily macro records into raw_macro_daily in a single round-trip."""
    engine = get_engine()
    rows = [
        (r.trade_date, float(r.brent_usd), float(r.usdzar))
        for r in df[["trade_date", "brent_usd", "usdzar"]].itertuples(index=False)
    ]
    sql = """
        INSERT INTO raw_macro_daily (trade_date, brent_usd, usdzar)
        VALUES %s
        ON CONFLICT (trade_date) DO UPDATE SET
            brent_usd = EXCLUDED.brent_usd,
            usdzar = EXCLUDED.usdzar,
            ingested_at = NOW();
    """
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=500)
        raw_conn.commit()
    finally:
        raw_conn.close()
    return len(rows)


def upsert_sa_fuel_monthly(df: pd.DataFrame) -> int:
    """Bulk-upsert monthly SA fuel records into raw_sa_fuel_monthly."""
    engine = get_engine()
    rows = [
        (
            r.price_date,
            float(r.petrol_95_inland_cents),
            float(r.petrol_95_coastal_cents),
            float(r.diesel_50ppm_inland_cents),
            float(r.petrol_95_inland_change_cents),
            str(r.source),
        )
        for r in df.itertuples(index=False)
    ]
    sql = """
        INSERT INTO raw_sa_fuel_monthly (
            price_date,
            petrol_95_inland_cents,
            petrol_95_coastal_cents,
            diesel_50ppm_inland_cents,
            petrol_95_inland_change_cents,
            source
        )
        VALUES %s
        ON CONFLICT (price_date) DO UPDATE SET
            petrol_95_inland_cents = EXCLUDED.petrol_95_inland_cents,
            petrol_95_coastal_cents = EXCLUDED.petrol_95_coastal_cents,
            diesel_50ppm_inland_cents = EXCLUDED.diesel_50ppm_inland_cents,
            petrol_95_inland_change_cents = EXCLUDED.petrol_95_inland_change_cents,
            source = EXCLUDED.source,
            ingested_at = NOW();
    """
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=500)
        raw_conn.commit()
    finally:
        raw_conn.close()
    return len(rows)


def run_seed_fallback() -> None:
    """Populate both tables using deterministic fallback data."""
    print("Running offline seed/fallback...")
    macro_df = generate_fallback_macro_daily()
    n_macro = upsert_macro_daily(macro_df)
    print(f"Upserted {n_macro} rows into raw_macro_daily (fallback).")

    fuel_df = build_sa_fuel_monthly_from_macro(macro_df)
    n_fuel = upsert_sa_fuel_monthly(fuel_df)
    print(f"Upserted {n_fuel} rows into raw_sa_fuel_monthly (seed).")


if __name__ == "__main__":
    run_seed_fallback()