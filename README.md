# ⛽ SA Fuel & Macro-Economic Forecasting System

An end-to-end **MLOps & Time-Series Forecasting** system that predicts next-month South African **Petrol 95 (Inland)** price adjustments (in cents/liter) and explains whether **Brent Crude Oil** or the **USD/ZAR exchange rate** drove the change using **SHAP**.

- **Live Interactive Dashboard:** `https://sa-fuel-forecasting-mha6p65vwqkuutfqodblyt.streamlit.app/`
- **Live FastAPI Swagger Docs:** `https://sa-fuel-api.braveplant-e13cff59.southafricanorth.azurecontainerapps.io/docs`

---

## 1. Business Problem

South African logistics fleets, retail distributors, and consumers face volatile monthly fuel price adjustments announced by the DMRE on the first Wednesday of every month. Because these adjustments are heavily driven by global Brent Crude oil (`BZ=F`) and USD/ZAR (`USDZAR=X`) fluctuations, budgeting fuel costs without an early, explainable forecast leads to margin erosion and reactive pricing.

**Solution:** An automated pipeline that ingests macro indicators weekly into PostgreSQL, engineers strictly leakage-free lagged features, evaluates time-series models via walk-forward cross-validation in MLflow, serves predictions with live SHAP explanations through a Dockerized FastAPI service, and surfaces interactive What-If scenarios in Streamlit.

---

## 2. System Architecture

```mermaid
flowchart LR
    A[Yahoo Finance<br/>BZ=F & USDZAR=X] -->|Weekly GitHub Actions| B[Python ETL<br/>src/ingest.py]
    B -->|Bulk Upsert| C[(Supabase PostgreSQL<br/>raw_macro_daily &<br/>raw_sa_fuel_monthly)]
    C -->|Strictly Lagged Features| D[Feature Engineering<br/>src/features.py]
    D -->|5-Fold Walk-Forward CV| E[Training & MLflow<br/>src/train.py]
    E -->|Saved Artifact| F[XGBoost + SHAP<br/>models/xgb_model.joblib]
    F -->|Docker Container| G[FastAPI Service<br/>Azure Container Apps / Render]
    C -->|Historical Trends| H[Streamlit Dashboard<br/>Plotly + What-If Simulator]
    G -->|POST /predict + SHAP| H
```

---

## 3. Model Evaluation (5-Fold Walk-Forward Cross-Validation)

To prevent time-series data leakage, all models were evaluated using `sklearn.model_selection.TimeSeriesSplit(n_splits=5)` with strictly lagged features (`shift(1)`). Every run was tracked in **MLflow**.

| Model | Walk-Forward RMSE (c/L) | Walk-Forward MAE (c/L) | Notes |
| :--- | :---: | :---: | :--- |
| **XGBoost (Engineered Lags & Volatility)** | **77.03** | **61.13** | **Champion model** — lowest error; deployed to FastAPI with SHAP |
| Persistence Baseline (`y_hat_t = y_{t-1}`) | 91.44 | 72.88 | Benchmark assuming next month repeats last month |
| Prophet (with Macro Regressors) | 410.75 | 356.77 | Overfit short-term monthly difference shocks |

**Key Takeaway:** Engineered domain features—specifically lagged Rand-per-barrel (`brent_usd * usdzar`), 3- and 6-month rolling averages, and intra-month volatility—enabled **XGBoost** to reduce walk-forward RMSE by **15.8%** compared to the persistence baseline.

---

## 4. Tech Stack

- **Data & Storage:** Python 3.11, pandas, numpy, PostgreSQL (Supabase), SQLAlchemy, psycopg2 (`execute_values` bulk upserts), yfinance
- **ML & Explainability:** scikit-learn, XGBoost, Prophet, SHAP (`TreeExplainer`), MLflow
- **API & Testing:** FastAPI, Pydantic v2, Uvicorn, pytest, httpx
- **DevOps & Cloud:** GitHub Actions (scheduled cron ETL), Docker, Microsoft Azure Container Apps / Render, Streamlit Community Cloud, Plotly

---

## 5. Project Structure

```text
sa-fuel-forecasting/
├── .github/workflows/ingest.yml   # Weekly automated ETL (Mondays 06:00 UTC)
├── api/main.py                    # FastAPI service (/health, /model-info, /predict + SHAP)
├── dashboard/app.py               # Interactive Streamlit dashboard + What-If simulator
├── models/                        # Trained XGBoost model & backtest metadata.json
├── sql/schema.sql                 # PostgreSQL table definitions
├── src/
│   ├── db.py                      # SQLAlchemy engine & connection normalizer
│   ├── seed_fallback.py           # Historical SA fuel seed & offline fallback
│   ├── ingest.py                  # Live yfinance ETL with bulk upsert & fallback
│   ├── features.py                # Strictly lagged feature engineering (0 NaNs, 0 leakage)
│   └── train.py                   # 5-fold walk-forward backtesting & MLflow tracking
├── tests/test_api.py              # Automated pytest API & Pydantic validation tests
├── Dockerfile                     # Lightweight production API container
└── requirements.txt               # Full local development dependencies
```

---

## 6. Run Locally

```bash
# 1. Clone and enter the repository
git clone [https://github.com/Tshwaro-T/sa-fuel-forecasting.git](https://github.com/Tshwaro-T/sa-fuel-forecasting.git)
cd sa-fuel-forecasting

# 2. Create and activate Python 3.11 virtual environment
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env with your PostgreSQL DATABASE_URL

# 4. Run ETL, feature check, model training, and unit tests
python -m src.ingest
python -m src.features
python -m src.train
python -m pytest -v

# 5. Start FastAPI (Terminal 1) and Streamlit (Terminal 2)
uvicorn api.main:app --reload --port 8000
streamlit run dashboard/app.py
```
