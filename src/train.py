"""
Phase 3: Modeling, Walk-Forward Backtesting & Experiment Tracking with MLflow.
- Evaluates 3 models using strict 5-fold TimeSeriesSplit (zero data leakage):
  1. Persistence Baseline (predicts prior month's fuel change)
  2. Facebook Prophet (with lagged Brent Crude & USD/ZAR regressors)
  3. XGBoost Regressor (all 16 engineered lag, rolling & volatility features)
- Logs RMSE and MAE for all models to MLflow.
- Trains the final XGBoost model on all available history and saves it to models/
  for FastAPI + SHAP serving in Phases 4 & 5.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.features import FEATURE_COLS, TARGET_COL, build_feature_dataset

# Silence verbose Prophet / cmdstanpy terminal logs
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

load_dotenv()

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    """Return (RMSE, MAE) in cents per liter."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return rmse, mae


def evaluate_baseline(df: pd.DataFrame, tscv: TimeSeriesSplit) -> Dict[str, float]:
    """Walk-forward evaluation of a simple persistence baseline (y_hat_t = y_{t-1})."""
    rmses, maes = [], []
    for _, test_idx in tscv.split(df):
        test = df.iloc[test_idx]
        y_true = test[TARGET_COL].values
        y_pred = test["fuel_change_lag1"].values
        rmse, mae = compute_metrics(y_true, y_pred)
        rmses.append(rmse)
        maes.append(mae)
    return {"cv_rmse": float(np.mean(rmses)), "cv_mae": float(np.mean(maes))}


def evaluate_prophet(df: pd.DataFrame, tscv: TimeSeriesSplit) -> Dict[str, float]:
    """Walk-forward evaluation of Prophet with lagged Brent & USD/ZAR regressors."""
    rmses, maes = [], []
    prophet_df = pd.DataFrame(
        {
            "ds": pd.to_datetime(df["price_date"]),
            "y": df[TARGET_COL].values,
            "brent_lag1": df["brent_lag1"].values,
            "usdzar_lag1": df["usdzar_lag1"].values,
            "zar_per_bbl_diff_lag1": df["zar_per_bbl_diff_lag1"].values,
        }
    )

    for train_idx, test_idx in tscv.split(prophet_df):
        train = prophet_df.iloc[train_idx]
        test = prophet_df.iloc[test_idx]

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
        )
        model.add_regressor("brent_lag1")
        model.add_regressor("usdzar_lag1")
        model.add_regressor("zar_per_bbl_diff_lag1")
        model.fit(train)

        forecast = model.predict(
            test[["ds", "brent_lag1", "usdzar_lag1", "zar_per_bbl_diff_lag1"]]
        )
        rmse, mae = compute_metrics(test["y"].values, forecast["yhat"].values)
        rmses.append(rmse)
        maes.append(mae)

    return {"cv_rmse": float(np.mean(rmses)), "cv_mae": float(np.mean(maes))}


def evaluate_xgboost(
    df: pd.DataFrame, tscv: TimeSeriesSplit, params: Dict
) -> Dict[str, float]:
    """Walk-forward evaluation of XGBoost across all engineered features."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].values
    rmses, maes = [], []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = XGBRegressor(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rmse, mae = compute_metrics(y_test, y_pred)
        rmses.append(rmse)
        maes.append(mae)

    return {"cv_rmse": float(np.mean(rmses)), "cv_mae": float(np.mean(maes))}


def run_training_pipeline() -> None:
    """Run walk-forward backtests, log to MLflow, and save the production model."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("sa-fuel-forecasting")

    print("Loading leakage-free feature dataset from PostgreSQL...")
    df = build_feature_dataset()
    tscv = TimeSeriesSplit(n_splits=5)

    results = {}

    # 1. Baseline Model
    print("\n[1/3] Evaluating Persistence Baseline (5-fold walk-forward)...")
    with mlflow.start_run(run_name="baseline_persistence"):
        mlflow.log_param("model_type", "persistence_lag1")
        mlflow.log_param("cv_splits", 5)
        base_metrics = evaluate_baseline(df, tscv)
        mlflow.log_metrics(base_metrics)
        results["baseline"] = base_metrics
        print(
            f"  Baseline -> RMSE: {base_metrics['cv_rmse']:.2f} c/L | MAE: {base_metrics['cv_mae']:.2f} c/L"
        )

    # 2. Prophet Model
    print("\n[2/3] Evaluating Prophet with Macro Regressors (5-fold walk-forward)...")
    with mlflow.start_run(run_name="prophet_macro"):
        mlflow.log_param("model_type", "prophet")
        mlflow.log_param("regressors", "brent_lag1,usdzar_lag1,zar_per_bbl_diff_lag1")
        mlflow.log_param("cv_splits", 5)
        prophet_metrics = evaluate_prophet(df, tscv)
        mlflow.log_metrics(prophet_metrics)
        results["prophet"] = prophet_metrics
        print(
            f"  Prophet  -> RMSE: {prophet_metrics['cv_rmse']:.2f} c/L | MAE: {prophet_metrics['cv_mae']:.2f} c/L"
        )

    # 3. XGBoost Model
    xgb_params = {
        "n_estimators": 150,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }
    print("\n[3/3] Evaluating XGBoost Regressor (5-fold walk-forward)...")
    with mlflow.start_run(run_name="xgboost_engineered"):
        mlflow.log_param("model_type", "xgboost")
        mlflow.log_params(xgb_params)
        mlflow.log_param("cv_splits", 5)
        xgb_metrics = evaluate_xgboost(df, tscv, xgb_params)
        mlflow.log_metrics(xgb_metrics)
        results["xgboost"] = xgb_metrics
        print(
            f"  XGBoost  -> RMSE: {xgb_metrics['cv_rmse']:.2f} c/L | MAE: {xgb_metrics['cv_mae']:.2f} c/L"
        )

        # Fit final production XGBoost model on full dataset for FastAPI + SHAP
        final_model = XGBRegressor(**xgb_params)
        final_model.fit(df[FEATURE_COLS], df[TARGET_COL].values)

        model_path = MODELS_DIR / "xgb_model.joblib"
        joblib.dump(final_model, model_path)
        mlflow.log_artifact(str(model_path))

    # Save model metadata (metrics + feature list) for API & Dashboard
    best_model_name = min(results, key=lambda k: results[k]["cv_rmse"])
    metadata = {
        "champion_model": best_model_name,
        "serving_model": "xgboost",
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "metrics": results,
        "trained_rows": int(len(df)),
        "last_training_date": str(df["price_date"].max().date()),
    }
    metadata_path = MODELS_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== BACKTEST COMPLETE ===")
    print(f"Lowest Walk-Forward RMSE : {best_model_name.upper()}")
    print(f"Saved production model   : {model_path}")
    print(f"Saved model metadata     : {metadata_path}")


if __name__ == "__main__":
    run_training_pipeline()