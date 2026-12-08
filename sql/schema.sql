-- 1. Daily macro-economic indicators (Brent Crude & USD/ZAR)
CREATE TABLE IF NOT EXISTS raw_macro_daily (
    trade_date DATE PRIMARY KEY,
    brent_usd DOUBLE PRECISION NOT NULL,
    usdzar DOUBLE PRECISION NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

-- 2. Monthly South African DMRE fuel prices (cents per liter)
CREATE TABLE IF NOT EXISTS raw_sa_fuel_monthly (
    price_date DATE PRIMARY KEY,
    petrol_95_inland_cents DOUBLE PRECISION NOT NULL,
    petrol_95_coastal_cents DOUBLE PRECISION,
    diesel_50ppm_inland_cents DOUBLE PRECISION,
    petrol_95_inland_change_cents DOUBLE PRECISION NOT NULL,
    source VARCHAR(50) DEFAULT 'dmre_seed',
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Stored model predictions & SHAP attribution
CREATE TABLE IF NOT EXISTS model_predictions (
    id SERIAL PRIMARY KEY,
    prediction_month DATE UNIQUE NOT NULL,
    predicted_change_cents DOUBLE PRECISION NOT NULL,
    model_name VARCHAR(50) NOT NULL,
    brent_shap_impact DOUBLE PRECISION,
    usdzar_shap_impact DOUBLE PRECISION,
    created_at TIMESTAMPTZ DEFAULT NOW()
);