"""Ultimate financial time-series forecasting pipeline.

Forecasts one quarter ahead for Turnover, EBIT and Profit After Tax (PAT) for a
panel of companies. The design combines the strongest ideas from four team
implementations while adding explicit leakage controls, walk-forward CV,
baselines, conservative model selection, interval calibration, explainability,
robustness diagnostics, plots and dashboard-ready outputs.

Candidates: nine scikit-learn configurations on the engineered features, plus
three classical per-company time-series models (SARIMA airline, damped ETS and
a basic structural model) that compete under the same walk-forward CV and
baseline guardrail.

Run:
    python ultimate_financial_forecasting_pipeline.py

Environment variables:
    DATA_PATH      CSV/XLSX dataset path
    OUTPUT_DIR     output directory
    FAST_MODE=1    smaller CV grid for smoke tests
    TEST_TARGET_START=2021Q1
    DEV_TARGET_END=2020Q4
    USE_LIGHTGBM=1 (optional, off by default because it is not needed for a
                   small five-company panel)
    USE_SHAP=1    (optional, on by default if shap is installed)
    USE_XGBOOST=1 (optional; off by default to keep the five-company panel lightweight)
"""
from __future__ import annotations

import json
import math
import os
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

SEED = 42
FAST_MODE = os.environ.get("FAST_MODE", "0") == "1"
USE_LIGHTGBM = os.environ.get("USE_LIGHTGBM", "0") == "1"
USE_XGBOOST = os.environ.get("USE_XGBOOST", "0") == "1"
USE_SHAP = os.environ.get("USE_SHAP", "1") == "1"
DATA_PATH = os.environ.get("DATA_PATH", "FINAL_MODEL_READY_CLEANED_DATASET.csv")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "ultimate_model_output"))
TABLE_DIR = OUTPUT_DIR / "tables"
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = OUTPUT_DIR / "models"
TEST_TARGET_START = os.environ.get("TEST_TARGET_START", "2021Q1")
DEV_TARGET_END = os.environ.get("DEV_TARGET_END", "2020Q4")
N_WALK_FOLDS = 3 if FAST_MODE else 4
VAL_WINDOW = 4
MIN_TRAIN_ROWS = 40
PRED_INTERVAL_LEVELS = (0.80, 0.95)

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing as StateSpaceETS
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False

# Univariate per-company time-series candidates (no feature matrix; see ts_predict).
TS_KINDS = {"ts_sarima", "ts_ets", "ts_bsm"}

REQUIRED_COLUMNS = [
    "Company_Ticker", "Company_Name", "Year", "Quarter", "Turnover", "Cost_of_Sales",
    "Gross_Profit", "EBIT", "Finance_Cost", "Profit_Before_Tax", "Taxation",
    "Profit_After_Tax", "Property_Plant_Equipment", "Inventories", "Trade_Debtors",
    "Cash_and_Equivalents", "Total_Current_Assets", "Total_Assets", "Current_Liabilities",
    "Non_Current_Liabilities", "Total_Liabilities", "Stated_Capital",
    "Total_Shareholders_Equity", "Working_Capital", "ROA_Pct", "ROE_Pct", "Current_Ratio",
    "Debt_to_Equity", "Altman_Z_Score", "Inflation_Rate", "GDP_Growth", "Lending_Rate",
    "Exchange_Rate", "Period_Index", "Period_Date", "Year_Quarter_Calc"
]

MACRO = ["Inflation_Rate", "GDP_Growth", "Lending_Rate", "Exchange_Rate"]
CORE_FINANCIALS = ["Turnover", "Gross_Profit", "EBIT", "Profit_After_Tax", "Total_Assets", "Working_Capital"]
TARGETS = {
    "Turnover": {"raw": "Turnover", "mode": "log_growth"},
    "EBIT": {"raw": "EBIT", "mode": "log_growth"},
    "PAT": {"raw": "Profit_After_Tax", "mode": "scaled_diff"},
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def section(title: str) -> None:
    log("\n" + "=" * 88)
    log(title)
    log("=" * 88)


def qlabel(idx: int) -> str:
    return f"{int(idx)//4}Q{int(idx)%4 + 1}"


def qindex(label: str) -> int:
    y, q = label.split("Q")
    return int(y) * 4 + int(q) - 1


def safe_div(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-12, a / b, np.nan)


def safe_log_ratio(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a > 0) & (b > 0), np.log(a / b), np.nan)


def safe_pct_change(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-12, (a - b) / np.abs(b), np.nan)


def metrics(frame: pd.DataFrame) -> Dict[str, float]:
    y = np.asarray(frame["actual"], float)
    p = np.asarray(frame["predicted"], float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if y.size == 0:
        return {k: np.nan for k in ["MAE", "RMSE", "WAPE", "sMAPE", "MAPE", "R2", "Directional_Accuracy", "Bias", "n"]}
    e = y - p
    wape = np.sum(np.abs(e)) / max(np.sum(np.abs(y)), 1e-12) * 100
    smape_den = np.abs(y) + np.abs(p)
    smape = np.mean(np.where(smape_den > 1e-12, 2 * np.abs(e) / smape_den, 0)) * 100
    mape_mask = np.abs(y) > 1e-12
    mape = np.mean(np.abs(e[mape_mask] / y[mape_mask])) * 100 if mape_mask.any() else np.nan
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(e ** 2) / ss_tot if ss_tot > 1e-12 else np.nan
    out = {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "WAPE": float(wape),
        "sMAPE": float(smape),
        "MAPE": float(mape),
        "R2": float(r2),
        "Bias": float(np.mean(e)),
        "n": int(y.size),
    }
    if "previous" in frame.columns:
        prev = np.asarray(frame.loc[ok, "previous"], float)
        ad = y - prev
        pdlt = p - prev
        out["Directional_Accuracy"] = float(np.mean(np.sign(ad) == np.sign(pdlt)) * 100)
    else:
        out["Directional_Accuracy"] = np.nan
    return out


@dataclass
class Candidate:
    name: str
    kind: str
    params: Dict[str, Any]


@dataclass
class SelectedModel:
    target: str
    name: str
    kind: str
    params: Dict[str, Any]
    primary_metric: str
    baseline_reference: str
    baseline_primary: float
    cv_metrics: Dict[str, float]
    selection_score: float
    reason: str


def build_pipeline(kind: str, params: Dict[str, Any]) -> Pipeline:
    p = dict(params)
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if kind in {"ridge", "lasso"}:
        steps.append(("scaler", StandardScaler()))
    if kind == "ridge":
        est = Ridge(alpha=p.get("alpha", 100.0), random_state=SEED)
    elif kind == "lasso":
        est = Lasso(alpha=p.get("alpha", 0.01), max_iter=50000, random_state=SEED)
    elif kind == "rf":
        est = RandomForestRegressor(
            n_estimators=p.get("n_estimators", 180), max_depth=p.get("max_depth", 6),
            min_samples_leaf=p.get("min_samples_leaf", 3), max_features=p.get("max_features", 0.7),
            random_state=SEED, n_jobs=-1,
        )
    elif kind == "extra_trees":
        est = ExtraTreesRegressor(
            n_estimators=p.get("n_estimators", 180), max_depth=p.get("max_depth", 6),
            min_samples_leaf=p.get("min_samples_leaf", 3), max_features=p.get("max_features", 0.7),
            random_state=SEED, n_jobs=-1,
        )
    elif kind == "hist_gb":
        est = HistGradientBoostingRegressor(
            max_iter=p.get("max_iter", 180), learning_rate=p.get("learning_rate", 0.05),
            max_leaf_nodes=p.get("max_leaf_nodes", 15), l2_regularization=p.get("l2_regularization", 0.5),
            random_state=SEED,
        )
    elif kind == "xgboost":
        est = XGBRegressor(
            n_estimators=p.get("n_estimators", 180), max_depth=p.get("max_depth", 3),
            learning_rate=p.get("learning_rate", 0.03), subsample=p.get("subsample", 0.8),
            colsample_bytree=p.get("colsample_bytree", 0.7), min_child_weight=p.get("min_child_weight", 3),
            reg_lambda=p.get("reg_lambda", 1.0), reg_alpha=p.get("reg_alpha", 0.0),
            random_state=SEED, n_jobs=-1, tree_method="hist", verbosity=0,
        )
    elif kind == "lightgbm":
        est = LGBMRegressor(
            n_estimators=p.get("n_estimators", 180), num_leaves=p.get("num_leaves", 15),
            learning_rate=p.get("learning_rate", 0.03), min_child_samples=p.get("min_child_samples", 15),
            subsample=p.get("subsample", 0.8), colsample_bytree=p.get("colsample_bytree", 0.8),
            reg_lambda=p.get("reg_lambda", 1.0), random_state=SEED, n_jobs=-1, verbosity=-1,
        )
    else:
        raise ValueError(kind)
    steps.append(("model", est))
    return Pipeline(steps)


def candidate_grid() -> List[Candidate]:
    if FAST_MODE:
        n = 100
        c = [
            Candidate("Ridge", "ridge", {"alpha": 100}),
            Candidate("Lasso", "lasso", {"alpha": 0.01}),
            Candidate("Random Forest", "rf", {"n_estimators": n, "max_depth": 6, "min_samples_leaf": 3, "max_features": 0.7}),
            Candidate("Extra Trees", "extra_trees", {"n_estimators": n, "max_depth": 6, "min_samples_leaf": 3, "max_features": 0.7}),
            Candidate("HistGradientBoosting", "hist_gb", {"max_iter": n, "learning_rate": 0.05, "max_leaf_nodes": 15}),
        ]
    else:
        n = 120
        c = [
            Candidate("Ridge", "ridge", {"alpha": 10}),
            Candidate("Ridge", "ridge", {"alpha": 100}),
            Candidate("Lasso", "lasso", {"alpha": 0.003}),
            Candidate("Lasso", "lasso", {"alpha": 0.01}),
            Candidate("Random Forest", "rf", {"n_estimators": n, "max_depth": 5, "min_samples_leaf": 3, "max_features": 0.6}),
            Candidate("Random Forest", "rf", {"n_estimators": n, "max_depth": 8, "min_samples_leaf": 3, "max_features": 0.7}),
            Candidate("Extra Trees", "extra_trees", {"n_estimators": n, "max_depth": 5, "min_samples_leaf": 3, "max_features": 0.6}),
            Candidate("Extra Trees", "extra_trees", {"n_estimators": n, "max_depth": 8, "min_samples_leaf": 3, "max_features": 0.7}),
            Candidate("HistGradientBoosting", "hist_gb", {"max_iter": n, "learning_rate": 0.05, "max_leaf_nodes": 15}),
        ]
        if USE_XGBOOST and HAS_XGB:
            c.append(Candidate("XGBoost", "xgboost", {"n_estimators": n, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8}))
        if USE_LIGHTGBM and HAS_LGBM:
            c.append(Candidate("LightGBM", "lightgbm", {"n_estimators": n, "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 15}))
    if HAS_STATSMODELS:
        # Classical time-series candidates, one model per company (see ts_predict).
        c += [
            Candidate("SARIMA", "ts_sarima", {"order": [0, 1, 1], "seasonal_order": [0, 1, 1, 4]}),
            Candidate("ETS", "ts_ets", {"trend": True, "damped_trend": True, "seasonal": 4}),
            Candidate("BSM", "ts_bsm", {"level": "local linear trend", "seasonal": 4}),
        ]
    return c


def load_data(path: str) -> pd.DataFrame:
    section("STEP 1 — DATA LOADING AND VALIDATION")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    d = pd.read_excel(p) if p.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(p)
    missing = [c for c in REQUIRED_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    d = d.copy()
    d["Company_Ticker"] = d["Company_Ticker"].astype(str)
    d["Company_Name"] = d["Company_Name"].astype(str)
    d["Year"] = pd.to_numeric(d["Year"], errors="coerce")
    d["Quarter"] = pd.to_numeric(d["Quarter"], errors="coerce")
    d["Period_Date"] = pd.to_datetime(d["Period_Date"], errors="coerce")
    d["t_idx"] = d["Year"].astype(int) * 4 + d["Quarter"].astype(int) - 1
    d = d.sort_values(["Company_Ticker", "t_idx"]).reset_index(drop=True)
    if d[["Company_Ticker", "t_idx"]].duplicated().any():
        raise ValueError("Duplicate company-quarter observations detected.")
    for co, g in d.groupby("Company_Ticker"):
        if (g["t_idx"].diff().dropna() != 1).any():
            raise ValueError(f"Quarterly gap detected for {co}.")
    numeric = [c for c in REQUIRED_COLUMNS if c not in {"Company_Ticker", "Company_Name", "Period_Date", "Year_Quarter_Calc"}]
    missing_cells = int(d[numeric].isna().sum().sum())
    if missing_cells:
        log(f"WARNING: {missing_cells} numeric cells contain missing values; model pipelines will impute inside each training fold.")
    if (d["Turnover"] <= 0).any():
        raise ValueError("Turnover must be positive because Turnover forecasts use a log-growth target.")
    identity_error = float(np.nanmax(np.abs(d["Turnover"] - d["Cost_of_Sales"] - d["Gross_Profit"])))
    log(f"Rows: {len(d)} | Companies: {d.Company_Ticker.nunique()} | Range: {qlabel(d.t_idx.min())} -> {qlabel(d.t_idx.max())}")
    log(f"EBIT <= 0: {(d.EBIT <= 0).sum()} | PAT <= 0: {(d.Profit_After_Tax <= 0).sum()}")
    log(f"Gross-profit identity max abs error: {identity_error:.6f}")
    return d


def create_targets(d: pd.DataFrame) -> pd.DataFrame:
    section("STEP 2 — NEXT-QUARTER TARGET CONSTRUCTION")
    out = d.copy()
    g = out.groupby("Company_Ticker", sort=False)
    for target, meta in TARGETS.items():
        raw = meta["raw"]
        out[f"_future_{target}"] = g[raw].shift(-1)
        if target == "EBIT":
            ok = out[f"_future_{target}"].notna()
            if ok.any() and not ((out.loc[ok, raw] > 0) & (out.loc[ok, f"_future_{target}"] > 0)).all():
                meta["mode"] = "scaled_diff"
        if meta["mode"] == "log_growth":
            out[f"z_{target}"] = np.clip(safe_log_ratio(out[f"_future_{target}"], out[raw]), -2.5, 2.5)
        else:
            out[f"z_{target}"] = (out[f"_future_{target}"] - out[raw]) / np.maximum(np.abs(out["Turnover"]), 1e-9)
        log(f"{target}: transform={meta['mode']}")
    out["target_idx"] = out["t_idx"] + 1
    out["target_label"] = out["target_idx"].map(qlabel)
    out["target_Q"] = (out["target_idx"] % 4) + 1
    return out


def build_features(d: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    section("STEP 3 — LEAKAGE-SAFE FEATURE ENGINEERING")
    out = d.copy()
    G = out.groupby("Company_Ticker", sort=False)
    F: Dict[str, pd.Series] = {}

    # Current company fundamentals at t. This is a deliberate information-cutoff
    # assumption: quarter-t financial statements are available when producing t+1.
    F["log_turnover"] = np.log(np.maximum(out["Turnover"], 1e-9))
    F["log_assets"] = np.log(np.maximum(out["Total_Assets"], 1e-9))
    F["log_inventory"] = np.log(np.maximum(out["Inventories"], 1e-9))
    F["log_debtors"] = np.log(np.maximum(out["Trade_Debtors"], 1e-9))
    F["cash_to_assets"] = safe_div(out["Cash_and_Equivalents"], out["Total_Assets"])
    F["asset_turnover"] = safe_div(out["Turnover"], out["Total_Assets"])
    F["working_capital_to_assets"] = safe_div(out["Working_Capital"], out["Total_Assets"])
    F["gp_margin"] = safe_div(out["Gross_Profit"], out["Turnover"])
    F["ebit_margin"] = safe_div(out["EBIT"], out["Turnover"])
    F["pat_margin"] = safe_div(out["Profit_After_Tax"], out["Turnover"])
    F["finance_cost_ratio"] = safe_div(out["Finance_Cost"], out["Turnover"])
    F["tax_ratio"] = safe_div(out["Taxation"], out["Turnover"])
    F["inventory_to_sales"] = safe_div(out["Inventories"], out["Turnover"])
    F["debtors_to_sales"] = safe_div(out["Trade_Debtors"], out["Turnover"])
    F["liab_to_assets"] = safe_div(out["Total_Liabilities"], out["Total_Assets"])
    for c in ["ROA_Pct", "ROE_Pct", "Current_Ratio", "Debt_to_Equity", "Altman_Z_Score"]:
        F[f"current_{c}"] = out[c].astype(float)

    # Company dynamics: lags, growth and rolling statistics use t-1 or earlier.
    for c in CORE_FINANCIALS:
        for lag in (1, 2, 4):
            F[f"{c}_lag{lag}"] = G[c].shift(lag)
        p1 = G[c].shift(1)
        p4 = G[c].shift(4)
        F[f"{c}_qoq_growth"] = safe_pct_change(out[c], p1)
        F[f"{c}_yoy_growth"] = safe_pct_change(out[c], p4)
        F[f"{c}_roll4_mean"] = G[c].transform(lambda s: s.shift(1).rolling(4, min_periods=4).mean())
        F[f"{c}_roll8_mean"] = G[c].transform(lambda s: s.shift(1).rolling(8, min_periods=8).mean())

    # Historical ratios confirm trend without introducing future values.
    ratio_series = {
        "gp_margin": safe_div(out["Gross_Profit"], out["Turnover"]),
        "ebit_margin": safe_div(out["EBIT"], out["Turnover"]),
        "pat_margin": safe_div(out["Profit_After_Tax"], out["Turnover"]),
        "current_ratio": out["Current_Ratio"],
        "debt_to_equity": out["Debt_to_Equity"],
        "altman_z": out["Altman_Z_Score"],
    }
    for name, s in ratio_series.items():
        s = pd.Series(s, index=out.index)
        F[f"{name}_lag1"] = s.groupby(out["Company_Ticker"], sort=False).shift(1)
        F[f"{name}_lag4"] = s.groupby(out["Company_Ticker"], sort=False).shift(4)

    # Lagged macro only. Using t-1/t-4 is conservative because release/revision
    # dates are not stored in the supplied dataset.
    for c in MACRO:
        F[f"{c}_lag1"] = G[c].shift(1)
        F[f"{c}_lag4"] = G[c].shift(4)
        F[f"{c}_change_lag1"] = G[c].shift(1) - G[c].shift(2)

    # Sector context uses only the quarter-t observations and their history.
    sector = out.groupby("t_idx")["Turnover"].sum().sort_index()
    sector_qoq = pd.Series(safe_log_ratio(sector.to_numpy(float), sector.shift(1).to_numpy(float)), index=sector.index)
    sector_yoy = pd.Series(safe_log_ratio(sector.to_numpy(float), sector.shift(4).to_numpy(float)), index=sector.index)
    sector_roll8 = pd.Series(np.log(np.maximum(sector, 1e-9) / np.maximum(sector.rolling(8).mean(), 1e-9)), index=sector.index)
    F["sector_qoq"] = out["t_idx"].map(sector_qoq)
    F["sector_yoy"] = out["t_idx"].map(sector_yoy)
    F["sector_vs_roll8"] = out["t_idx"].map(sector_roll8)
    F["sector_qoq_lag1"] = out["t_idx"].map(sector_qoq.shift(1))
    total_sector = out["t_idx"].map(sector)
    company_share = safe_div(out["Turnover"], total_sector)
    F["sector_share"] = company_share
    F["sector_share_change"] = company_share - G["Turnover"].shift(1).div(out["t_idx"].map(sector.shift(1)))
    F["relative_growth_vs_sector"] = F["Turnover_qoq_growth"] - F["sector_qoq"]

    # Forecast-quarter seasonality is known in advance.
    for q in (1, 2, 3, 4):
        F[f"target_Q{q}"] = (out["target_Q"] == q).astype(float)

    company_dummies = pd.get_dummies(out["Company_Ticker"], prefix="company", dtype=float)
    for c in company_dummies.columns:
        F[c] = company_dummies[c]

    X = pd.DataFrame(F, index=out.index).replace([np.inf, -np.inf], np.nan)
    # Structural leakage audit by naming convention.
    suspicious = [c for c in X.columns if any(x in c.lower() for x in ["future", "lead", "shift_-", "target_actual"])]
    if suspicious:
        raise ValueError(f"Suspicious future-looking features found: {suspicious}")
    out = pd.concat([out, X], axis=1)
    features = list(X.columns)
    log(f"Features: {len(features)}")
    log("Information policy: current company fundamentals at t; macro lagged; no t+1 target values as predictors.")
    return out, features


def usable(d: pd.DataFrame, features: List[str], target: str, require_target: bool = True) -> pd.DataFrame:
    cols = [
        "Company_Ticker", "Company_Name", "t_idx", "target_idx", "target_label", "target_Q",
        "Quarter", "Turnover", TARGETS[target]["raw"], "Altman_Z_Score", *features,
    ]
    if require_target:
        cols += [f"z_{target}", f"_future_{target}"]
    cols = list(dict.fromkeys(cols))
    out = d[cols].copy()
    if require_target:
        out = out.dropna(subset=[f"z_{target}", f"_future_{target}"])
    return out


def make_walk_forward_folds(dev: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
    periods = np.sort(dev["target_idx"].unique())
    n = min(N_WALK_FOLDS, max(2, len(periods) // VAL_WINDOW - 1))
    start = len(periods) - n * VAL_WINDOW
    folds = []
    for i in range(n):
        val_periods = periods[start + i * VAL_WINDOW:start + (i + 1) * VAL_WINDOW]
        train_periods = periods[:start + i * VAL_WINDOW]
        if len(train_periods) < 12:
            continue
        tr = np.where(dev["target_idx"].isin(train_periods).to_numpy())[0]
        va = np.where(dev["target_idx"].isin(val_periods).to_numpy())[0]
        folds.append((tr, va))
    log(f"Walk-forward folds: {len(folds)}")
    for i, (tr, va) in enumerate(folds):
        log(f"  Fold {i}: train {qlabel(dev.iloc[tr].target_idx.min())}..{qlabel(dev.iloc[tr].target_idx.max())} -> "
            f"validate {qlabel(dev.iloc[va].target_idx.min())}..{qlabel(dev.iloc[va].target_idx.max())}")
    return folds


def seasonal_reference(frame: pd.DataFrame, target: str, years: int = 5) -> np.ndarray:
    """Forecast t+1 from historical same-quarter growth only."""
    raw = TARGETS[target]["raw"]
    series = frame[["Company_Ticker", "t_idx", raw, "Turnover"]].sort_values(["Company_Ticker", "t_idx"])
    G = series.groupby("Company_Ticker", sort=False)[raw]
    current = frame[raw].to_numpy(float)
    growths = []
    for k in range(1, years + 1):
        prev_q = G.shift(4 * k).to_numpy(float)
        next_q = G.shift(4 * k - 1).to_numpy(float)
        if target == "PAT":
            growths.append((next_q - prev_q) / np.maximum(np.abs(series["Turnover"].to_numpy(float)), 1e-9))
        else:
            growths.append(safe_log_ratio(next_q, prev_q))
    gm = np.nanmedian(np.column_stack(growths), axis=1)
    # Re-map sorted predictions to the caller's order.
    tmp = series[["Company_Ticker", "t_idx"]].copy()
    if target == "PAT":
        # Build current from sorted series to avoid relying on frame ordering.
        current_sorted = series[raw].to_numpy(float)
        pred_sorted = current_sorted + np.nan_to_num(gm, nan=0.0) * series["Turnover"].to_numpy(float)
    else:
        current_sorted = series[raw].to_numpy(float)
        pred_sorted = current_sorted * np.exp(np.nan_to_num(gm, nan=0.0))
    tmp["pred"] = pred_sorted
    key = frame[["Company_Ticker", "t_idx"]].copy()
    return key.merge(tmp, on=["Company_Ticker", "t_idx"], how="left", validate="one_to_one")["pred"].to_numpy(float)


def baseline_predictions(history: pd.DataFrame, query: pd.DataFrame, target: str) -> Dict[str, np.ndarray]:
    """Compute time-series baselines using full available history, aligned to query rows.

    This matters for the test window and final forecast: a seasonal baseline must
    be allowed to look back into pre-test history, while it must not look forward.
    """
    raw = TARGETS[target]["raw"]
    cols = list(dict.fromkeys(["Company_Ticker", "t_idx", raw, "Turnover"]))
    hist = history[cols].sort_values(["Company_Ticker", "t_idx"]).copy()
    G = hist.groupby("Company_Ticker", sort=False)[raw]
    current_map = hist.set_index(["Company_Ticker", "t_idx"])[raw]
    query_keys = pd.MultiIndex.from_frame(query[["Company_Ticker", "t_idx"]])
    out: Dict[str, np.ndarray] = {}
    out["Naive"] = query[raw].to_numpy(float)

    hist["seasonal_naive"] = G.shift(3)
    hist["season_last_year_log"] = pd.Series(
        safe_log_ratio(G.shift(3).to_numpy(float), G.shift(4).to_numpy(float)), index=hist.index
    )
    growth_cols = []
    for k in range(1, 6):
        prev_q = G.shift(4*k)
        next_q = G.shift(4*k - 1)
        if target == "PAT":
            growth_cols.append(pd.Series(next_q.to_numpy(float) - prev_q.to_numpy(float), index=hist.index))
        else:
            growth_cols.append(pd.Series(safe_log_ratio(next_q.to_numpy(float), prev_q.to_numpy(float)), index=hist.index))
    hist["seasonal_growth_med5"] = pd.concat(growth_cols, axis=1).median(axis=1, skipna=True)
    hist["seasonal_growth_last_year"] = hist["season_last_year_log"]

    pred_maps = {}
    pred_maps["SeasonalNaive"] = hist.set_index(["Company_Ticker", "t_idx"])["seasonal_naive"]
    if target == "PAT":
        pred_maps["SeasonalGrowthLastYear"] = (hist[raw] + hist["seasonal_growth_last_year"].fillna(0.0)).set_axis(pd.MultiIndex.from_frame(hist[["Company_Ticker", "t_idx"]]))
        med = hist["seasonal_growth_med5"].fillna(0.0)
        pred_maps["SeasonalGrowthMedian5Y"] = (hist[raw] + med).set_axis(pd.MultiIndex.from_frame(hist[["Company_Ticker", "t_idx"]]))
    else:
        pred_maps["SeasonalGrowthLastYear"] = (hist[raw] * np.exp(hist["seasonal_growth_last_year"].fillna(0.0))).set_axis(pd.MultiIndex.from_frame(hist[["Company_Ticker", "t_idx"]]))
        pred_maps["SeasonalGrowthMedian5Y"] = (hist[raw] * np.exp(hist["seasonal_growth_med5"].fillna(0.0))).set_axis(pd.MultiIndex.from_frame(hist[["Company_Ticker", "t_idx"]]))
    for name, mp in pred_maps.items():
        out[name] = mp.reindex(query_keys).to_numpy(float)
    return out


def build_ts_model(kind: str, params: Dict[str, Any], endog: np.ndarray):
    p = dict(params)
    if kind == "ts_sarima":
        return SARIMAX(endog, order=tuple(p.get("order", (0, 1, 1))), seasonal_order=tuple(p.get("seasonal_order", (0, 1, 1, 4))))
    if kind == "ts_ets":
        return StateSpaceETS(endog, trend=p.get("trend", True), damped_trend=p.get("damped_trend", True), seasonal=p.get("seasonal", 4))
    if kind == "ts_bsm":
        return UnobservedComponents(endog, level=p.get("level", "local linear trend"), seasonal=p.get("seasonal", 4))
    raise ValueError(kind)


def ts_predict(kind: str, params: Dict[str, Any], history: pd.DataFrame, query: pd.DataFrame, target: str) -> np.ndarray:
    """One-step-ahead forecasts from a univariate model fitted separately for each company.

    Parameters are estimated only on observations up to the last target quarter of
    `history` (the same information as the ML training rows). The fitted model is then
    run forward over the series with those parameters fixed, and the forecast for each
    query origin t uses observations up to t only. Turnover and EBIT are modelled in
    logs; PAT in levels (scaled by 1e3), because it changes sign.
    """
    raw = TARGETS[target]["raw"]
    log_mode = TARGETS[target]["mode"] == "log_growth"
    fit_end = int(history["target_idx"].max())
    obs = pd.concat([
        history[["Company_Ticker", "t_idx", raw]],
        history[["Company_Ticker", "target_idx", f"_future_{target}"]].set_axis(["Company_Ticker", "t_idx", raw], axis=1),
        query[["Company_Ticker", "t_idx", raw]],
    ], ignore_index=True).dropna(subset=[raw]).drop_duplicates(["Company_Ticker", "t_idx"])
    preds: Dict[Tuple[str, int], float] = {}
    for co, q in query.groupby("Company_Ticker", sort=False):
        s = obs[(obs["Company_Ticker"] == co) & (obs["t_idx"] <= max(int(q["t_idx"].max()), fit_end))].sort_values("t_idx")
        idx = s["t_idx"].to_numpy(int)
        if (np.diff(idx) != 1).any():
            raise ValueError(f"Non-contiguous series for {co} in ts_predict.")
        y = s[raw].to_numpy(float)
        yy = np.log(y) if log_mode else y / 1e3
        n_fit = int((idx <= fit_end).sum())
        # maxiter=200: the statsmodels default of 50 stops many damped-ETS fits before convergence.
        # Convergence of every fit is audited in the notebook (Part D), so the warning is not printed here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = build_ts_model(kind, params, yy[:n_fit]).fit(disp=False, maxiter=200)
        # Position i of the one-step predictions uses yy[:i]; position len(yy) is the forecast beyond the data.
        one_step = np.asarray(fitted.apply(yy).predict(start=0, end=len(yy)), float)
        level = np.exp(one_step) if log_mode else one_step * 1e3
        pos = {t: i for i, t in enumerate(idx)}
        for t in q["t_idx"].to_numpy(int):
            preds[(co, int(t))] = float(level[pos[int(t)] + 1])
    return np.array([preds[(co, int(t))] for co, t in zip(query["Company_Ticker"], query["t_idx"])], float)


def fit_predict(candidate: Candidate, train: pd.DataFrame, val: pd.DataFrame, features: List[str], target: str) -> np.ndarray:
    if candidate.kind in TS_KINDS:
        return ts_predict(candidate.kind, candidate.params, train, val, target)
    pipe = build_pipeline(candidate.kind, candidate.params)
    pipe.fit(train[features], train[f"z_{target}"])
    zhat = pipe.predict(val[features])
    raw = TARGETS[target]["raw"]
    base = val[raw].to_numpy(float)
    if TARGETS[target]["mode"] == "log_growth":
        return base * np.exp(np.clip(zhat, -3, 3))
    return base + zhat * val["Turnover"].to_numpy(float)


def oof_for_candidate(candidate: Candidate, dev: pd.DataFrame, folds, features: List[str], target: str) -> pd.DataFrame:
    rows = []
    for f, (tr_idx, va_idx) in enumerate(folds):
        tr = dev.iloc[tr_idx]
        va = dev.iloc[va_idx]
        if len(tr) < MIN_TRAIN_ROWS:
            continue
        try:
            pred = fit_predict(candidate, tr, va, features, target)
        except Exception as exc:
            log(f"    skipped {candidate.name}/{candidate.params} fold {f}: {exc}")
            continue
        o = va[["Company_Ticker", "Company_Name", "t_idx", "target_idx", "target_label"]].copy()
        o["actual"] = va[f"_future_{target}"].to_numpy(float)
        o["predicted"] = pred
        o["previous"] = va[TARGETS[target]["raw"]].to_numpy(float)
        o["origin_turnover"] = va["Turnover"].to_numpy(float)
        o["fold"] = f
        rows.append(o)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def baseline_oof(dev: pd.DataFrame, folds, target: str) -> Dict[str, pd.DataFrame]:
    full = baseline_predictions(dev, dev, target)
    out: Dict[str, List[pd.DataFrame]] = {k: [] for k in full}
    for f, (_, va_idx) in enumerate(folds):
        va = dev.iloc[va_idx]
        for name, pred in full.items():
            o = va[["Company_Ticker", "Company_Name", "t_idx", "target_idx", "target_label"]].copy()
            o["actual"] = va[f"_future_{target}"].to_numpy(float)
            o["predicted"] = pred[va_idx]
            o["previous"] = va[TARGETS[target]["raw"]].to_numpy(float)
            o["origin_turnover"] = va["Turnover"].to_numpy(float)
            o["fold"] = f
            out[name].append(o)
    return {k: pd.concat(v, ignore_index=True).dropna(subset=["actual", "predicted"]) for k, v in out.items()}


def select_model(target: str, dev: pd.DataFrame, features: List[str]) -> Tuple[SelectedModel, pd.DataFrame, pd.DataFrame]:
    section(f"STEP 4 — WALK-FORWARD MODEL SELECTION: {target}")
    folds = make_walk_forward_folds(dev)
    if not folds:
        raise RuntimeError("No walk-forward folds available.")
    rows = []
    oof_store: Dict[str, pd.DataFrame] = {}
    baselines = baseline_oof(dev, folds, target)
    for name, oof in baselines.items():
        m = metrics(oof)
        rows.append({"Target": target, "Model": f"Baseline: {name}", "Kind": "baseline", "Params": "", **m, "CV_Folds": oof.fold.nunique()})
        oof_store[f"Baseline: {name}"] = oof
    best_baseline_row = min([r for r in rows if r["Kind"] == "baseline"], key=lambda x: x["WAPE"])
    best_baseline = best_baseline_row["Model"].replace("Baseline: ", "")
    best_baseline_wape = best_baseline_row["WAPE"]
    log(f"Strongest baseline by CV WAPE: {best_baseline} ({best_baseline_wape:.3f}%)")

    candidates = candidate_grid()
    for i, cand in enumerate(candidates, 1):
        log(f"  Candidate {i}/{len(candidates)}: {cand.name} {cand.params}")
        oof = oof_for_candidate(cand, dev, folds, features, target)
        if oof.empty:
            continue
        m = metrics(oof)
        rows.append({"Target": target, "Model": cand.name, "Kind": cand.kind,
                     "Params": json.dumps(cand.params, sort_keys=True), **m, "CV_Folds": oof.fold.nunique()})
        key = f"{cand.name}|{json.dumps(cand.params, sort_keys=True)}"
        oof_store[key] = oof

    result = pd.DataFrame(rows)
    eligible = result[(result.Kind != "baseline") & (result.WAPE <= best_baseline_wape + 1e-9)].copy()
    if eligible.empty:
        selected_row = result[result.Model == f"Baseline: {best_baseline}"].iloc[0]
        selected = SelectedModel(
            target=target, name=best_baseline, kind="baseline", params={},
            primary_metric="WAPE", baseline_reference=best_baseline,
            baseline_primary=float(best_baseline_wape),
            cv_metrics={k: float(selected_row[k]) for k in ["MAE", "RMSE", "WAPE", "sMAPE", "MAPE", "R2", "Directional_Accuracy"]},
            selection_score=0.0,
            reason="No tested candidate configuration improved on the strongest seasonal baseline under walk-forward WAPE. The baseline is retained rather than adding complexity without demonstrated CV benefit.",
        )
        result["Selected"] = result["Model"] == f"Baseline: {best_baseline}"
        result["SelectionScore"] = np.nan
        return selected, result, oof_store[f"Baseline: {best_baseline}"]

    # Rank only among eligible candidate models. Lower is better. WAPE gets the largest weight.
    for col, asc in [("WAPE", True), ("RMSE", True), ("sMAPE", True), ("Directional_Accuracy", False)]:
        eligible[f"rank_{col}"] = eligible[col].rank(ascending=asc, method="average") / len(eligible)
    eligible["SelectionScore"] = (
        0.50 * eligible["rank_WAPE"] +
        0.25 * eligible["rank_RMSE"] +
        0.15 * eligible["rank_sMAPE"] +
        0.10 * eligible["rank_Directional_Accuracy"]
    )
    eligible = eligible.sort_values(["SelectionScore", "WAPE", "RMSE"]).reset_index(drop=True)
    selected_row = eligible.iloc[0]
    params = json.loads(selected_row["Params"])
    selected_key = f"{selected_row['Model']}|{json.dumps(params, sort_keys=True)}"
    selected = SelectedModel(
        target=target, name=str(selected_row["Model"]), kind=str(selected_row["Kind"]), params=params,
        primary_metric="WAPE", baseline_reference=best_baseline, baseline_primary=float(best_baseline_wape),
        cv_metrics={k: float(selected_row[k]) for k in ["MAE", "RMSE", "WAPE", "sMAPE", "MAPE", "R2", "Directional_Accuracy"]},
        selection_score=float(selected_row["SelectionScore"]),
        reason=(f"{selected_row['Model']} beat the strongest seasonal baseline on CV WAPE and was selected among eligible models using a transparent multi-metric rank: 50% WAPE, 25% RMSE, 15% sMAPE and 10% directional accuracy."),
    )
    result["Selected"] = False
    result["SelectionScore"] = np.nan
    mask = result["Model"].eq(selected.name) & result["Params"].eq(json.dumps(params, sort_keys=True))
    result.loc[mask, "Selected"] = True
    result.loc[mask, "SelectionScore"] = selected.selection_score
    return selected, result, oof_store[selected_key]


def target_space_residuals(oof: pd.DataFrame, target: str) -> np.ndarray:
    if oof.empty:
        return np.array([])
    base = oof["previous"].to_numpy(float)
    if TARGETS[target]["mode"] == "log_growth":
        a = safe_log_ratio(oof["actual"], base)
        p = safe_log_ratio(oof["predicted"], base)
    else:
        turn = np.maximum(np.abs(oof["origin_turnover"].to_numpy(float)), 1e-9)
        a = (oof["actual"].to_numpy(float) - base) / turn
        p = (oof["predicted"].to_numpy(float) - base) / turn
    return pd.Series(a - p).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)


def interval_bounds(center: np.ndarray, launch: pd.DataFrame, target: str, residuals: np.ndarray, level: float):
    alpha = 1.0 - level
    ql, qh = np.quantile(residuals, [alpha / 2, 1 - alpha / 2]) if residuals.size else (0.0, 0.0)
    raw = TARGETS[target]["raw"]
    base = launch[raw].to_numpy(float)
    if TARGETS[target]["mode"] == "log_growth":
        z = safe_log_ratio(center, base)
        return base * np.exp(z + ql), base * np.exp(z + qh)
    turn = launch["Turnover"].to_numpy(float)
    return center + ql * turn, center + qh * turn


def fit_full_predict(selected: SelectedModel, train: pd.DataFrame, pred_frame: pd.DataFrame, features: List[str], target: str, baseline_history: pd.DataFrame | None = None):
    if selected.kind == "baseline":
        history = baseline_history if baseline_history is not None else train
        pred = baseline_predictions(history, pred_frame, target)[selected.name]
        return pred, None
    if selected.kind in TS_KINDS:
        return ts_predict(selected.kind, selected.params, train, pred_frame, target), None
    pipe = build_pipeline(selected.kind, selected.params)
    pipe.fit(train[features], train[f"z_{target}"])
    zhat = pipe.predict(pred_frame[features])
    base = pred_frame[TARGETS[target]["raw"]].to_numpy(float)
    if TARGETS[target]["mode"] == "log_growth":
        pred = base * np.exp(np.clip(zhat, -3, 3))
    else:
        pred = base + zhat * pred_frame["Turnover"].to_numpy(float)
    return pred, pipe


def detect_sector_shocks(d: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic only: identify quarters with unusually synchronized sector turnover movement."""
    sec = d.groupby("t_idx")["Turnover"].sum().sort_index()
    growth = pd.Series(safe_log_ratio(sec, sec.shift(1)), index=sec.index)
    seasonal_med = growth.groupby(growth.index % 4).transform("median")
    dev = growth - seasonal_med
    shock = pd.DataFrame({"t_idx": sec.index, "sector_log_growth": growth.values, "seasonal_norm": seasonal_med.values, "shock_deviation": dev.values})
    # A conservative absolute-deviation threshold; this is a diagnostic, not a tuning rule.
    shock["is_shock"] = shock["shock_deviation"].abs() >= 0.35
    shock["quarter"] = shock["t_idx"].map(qlabel)
    return shock


def permutation_importance_table(selected: SelectedModel, train: pd.DataFrame, final_features: List[str], target: str) -> pd.DataFrame:
    if selected.kind == "baseline" or selected.kind in TS_KINDS:
        return pd.DataFrame(columns=["Target", "Feature", "Importance", "Importance_STD"])
    folds = make_walk_forward_folds(train)
    if not folds:
        return pd.DataFrame(columns=["Target", "Feature", "Importance", "Importance_STD"])
    tr_idx, va_idx = folds[-1]
    pipe = build_pipeline(selected.kind, selected.params)
    pipe.fit(train.iloc[tr_idx][final_features], train.iloc[tr_idx][f"z_{target}"])
    try:
        r = permutation_importance(pipe, train.iloc[va_idx][final_features], train.iloc[va_idx][f"z_{target}"],
                                   scoring="neg_mean_absolute_error", n_repeats=8 if not FAST_MODE else 3,
                                   random_state=SEED, n_jobs=-1)
    except Exception as exc:
        log(f"Permutation importance skipped for {target}: {exc}")
        return pd.DataFrame(columns=["Target", "Feature", "Importance", "Importance_STD"])
    return pd.DataFrame({"Target": target, "Feature": final_features, "Importance": r.importances_mean, "Importance_STD": r.importances_std}).sort_values("Importance", ascending=False).reset_index(drop=True)


def shap_table(selected: SelectedModel, train: pd.DataFrame, features: List[str], target: str) -> pd.DataFrame:
    if not (USE_SHAP and HAS_SHAP and selected.kind in {"rf", "extra_trees", "xgboost", "lightgbm"}):
        return pd.DataFrame(columns=["Target", "Feature", "MeanAbsSHAP"])
    try:
        pipe = build_pipeline(selected.kind, selected.params)
        pipe.fit(train[features], train[f"z_{target}"])
        x = train[features].copy()
        if len(x) > 150:
            x = x.sample(150, random_state=SEED)
        ximp = pipe.named_steps["imputer"].transform(x)
        est = pipe.named_steps["model"]
        vals = shap.TreeExplainer(est).shap_values(ximp)
        if isinstance(vals, list):
            vals = vals[0]
        vals = np.asarray(vals)
        imp = np.abs(vals).mean(axis=0)
        return pd.DataFrame({"Target": target, "Feature": features, "MeanAbsSHAP": imp}).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
    except Exception as exc:
        log(f"SHAP skipped for {target}: {exc}")
        return pd.DataFrame(columns=["Target", "Feature", "MeanAbsSHAP"])


def save_plots(cv_df: pd.DataFrame, test_df: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    # Model comparison: CV WAPE by target.
    for target in TARGETS:
        sub = cv_df[cv_df["Target"] == target].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("WAPE").head(10)
        plt.figure(figsize=(10, 5))
        labels = sub["Model"].astype(str).tolist()
        plt.barh(range(len(sub)), sub["WAPE"])
        plt.yticks(range(len(sub)), labels)
        plt.gca().invert_yaxis()
        plt.xlabel("Walk-forward CV WAPE (%)")
        plt.title(f"{target}: model comparison")
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"01_{target.lower()}_model_comparison.png", dpi=160)
        plt.close()

    # Actual vs predicted on the final test.
    for target in TARGETS:
        sub = test_df[test_df["Target"] == target].sort_values("target_idx")
        if sub.empty:
            continue
        grp = sub.groupby("target_idx").agg(actual=("actual", "sum"), predicted=("predicted", "sum"))
        plt.figure(figsize=(10, 5))
        plt.plot(grp.index, grp["actual"], label="Actual")
        plt.plot(grp.index, grp["predicted"], label="Predicted")
        plt.xlabel("Target quarter index")
        plt.ylabel(target)
        plt.title(f"{target}: aggregated test actual vs predicted")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"02_{target.lower()}_actual_vs_predicted.png", dpi=160)
        plt.close()

    # Next-quarter forecasts with 80% interval.
    for target in TARGETS:
        sub = forecast_df[forecast_df["Target"] == target].sort_values("Forecast")
        if sub.empty:
            continue
        x = np.arange(len(sub))
        plt.figure(figsize=(10, 5))
        plt.errorbar(x, sub["Forecast"], yerr=[sub["Forecast"] - sub["lo80"], sub["hi80"] - sub["Forecast"]], fmt="o")
        plt.xticks(x, sub["Company_Ticker"], rotation=45, ha="right")
        plt.ylabel(target)
        plt.title(f"{target}: next-quarter forecast with 80% interval")
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"03_{target.lower()}_next_quarter_forecast.png", dpi=160)
        plt.close()


def run_pipeline() -> Dict[str, Any]:
    start = time.time()
    np.random.seed(SEED)
    for p in [OUTPUT_DIR, TABLE_DIR, PLOT_DIR, MODEL_DIR]:
        p.mkdir(parents=True, exist_ok=True)

    d = load_data(DATA_PATH)
    d = create_targets(d)
    d, features = build_features(d)

    section("STEP 3A — GLOBAL FEATURE/TARGET AUDIT")
    log(f"Feature count: {len(features)}")
    log(f"Future target columns excluded: {not any(c.startswith('z_') or c.startswith('_future_') for c in features)}")
    log(f"Features >50% missing: {(d[features].isna().mean() > 0.5).sum()}")

    test_start = qindex(TEST_TARGET_START)
    dev_end = qindex(DEV_TARGET_END)
    selected_models: Dict[str, SelectedModel] = {}
    selected_oof_cache: Dict[str, pd.DataFrame] = {}
    cv_tables = []
    test_tables = []
    importance_tables = []
    shap_tables = []
    interval_tables = []
    selection_rows = []

    for target in TARGETS:
        all_u = usable(d, features, target, require_target=True)
        dev = all_u[all_u["target_idx"] <= dev_end].copy()
        test = all_u[all_u["target_idx"] >= test_start].copy()
        if dev.empty or test.empty:
            raise RuntimeError(f"Bad split for {target}: dev={len(dev)}, test={len(test)}")
        log(f"{target}: development {len(dev)} rows, test {len(test)} rows")
        selected, cv_df, selected_oof = select_model(target, dev, features)
        selected_models[target] = selected
        selected_oof_cache[target] = selected_oof
        cv_df["Primary_Metric"] = "WAPE"
        cv_tables.append(cv_df)

        # One final evaluation on the untouched test period.
        test_pred, test_pipe = fit_full_predict(selected, dev, test, features, target, baseline_history=d)
        test_out = test[["Company_Ticker", "Company_Name", "t_idx", "target_idx", "target_label"]].copy()
        test_out["Target"] = target
        test_out["actual"] = test[f"_future_{target}"].to_numpy(float)
        test_out["predicted"] = test_pred
        test_out["previous"] = test[TARGETS[target]["raw"]].to_numpy(float)
        test_out["error"] = test_out["actual"] - test_out["predicted"]
        test_out["Model"] = selected.name
        for level in PRED_INTERVAL_LEVELS:
            lo, hi = interval_bounds(test_pred, test, target, target_space_residuals(selected_oof, target), level)
            test_out[f"lo_{int(level*100)}"] = lo
            test_out[f"hi_{int(level*100)}"] = hi
        test_tables.append(test_out)

        tm = metrics(test_out)
        base_test = baseline_predictions(d, test, target)[selected.baseline_reference]
        base_frame = test_out.copy()
        base_frame["predicted"] = base_test
        bm = metrics(base_frame)
        for split_name, mask in [("TEST", np.ones(len(test_out), dtype=bool))]:
            row = {"Target": target, "Split": split_name, "Model": selected.name, **tm}
            test_tables[-1]["TEST_WAPE"] = tm["WAPE"]
            log(f"TEST {target}: WAPE={tm['WAPE']:.3f}% | RMSE={tm['RMSE']:.3f} | R2={tm['R2']:.3f} | Direction={tm['Directional_Accuracy']:.1f}%")
            log(f"      benchmark {selected.baseline_reference}: WAPE={bm['WAPE']:.3f}%")
            pd.DataFrame([row]).to_csv(TABLE_DIR / f"{target}_test_summary.csv", index=False)

        # Interval diagnostic on untouched test; never used for model choice.
        for level in PRED_INTERVAL_LEVELS:
            lo = test_out[f"lo_{int(level*100)}"]
            hi = test_out[f"hi_{int(level*100)}"]
            covered = ((test_out["actual"] >= lo) & (test_out["actual"] <= hi)).mean() * 100
            interval_tables.append({"Target": target, "Nominal_%": int(level*100), "Coverage_%": float(covered), "n": len(test_out)})

        # Per-company test diagnostics.
        pc = []
        for co, g in test_out.groupby("Company_Ticker"):
            pc.append({"Target": target, "Company_Ticker": co, **metrics(g)})
        pd.DataFrame(pc).to_csv(TABLE_DIR / f"{target}_per_company_test.csv", index=False)

        imp = permutation_importance_table(selected, dev, features, target)
        if not imp.empty:
            importance_tables.append(imp)
        shp = shap_table(selected, dev, features, target)
        if not shp.empty:
            shap_tables.append(shp)

        selection_rows.append({
            "Target": target, "Selected_Model": selected.name, "Kind": selected.kind,
            "Params": json.dumps(selected.params, sort_keys=True), "CV_WAPE": selected.cv_metrics["WAPE"],
            "Baseline_Reference": selected.baseline_reference, "Baseline_CV_WAPE": selected.baseline_primary,
            "Selection_Score": selected.selection_score, "Reason": selected.reason,
        })


    test_df = pd.concat(test_tables, ignore_index=True)
    cv_all = pd.concat(cv_tables, ignore_index=True)
    selection_df = pd.DataFrame(selection_rows)
    intervals_df = pd.DataFrame(interval_tables)
    importance_df = pd.concat(importance_tables, ignore_index=True) if importance_tables else pd.DataFrame()
    shap_df = pd.concat(shap_tables, ignore_index=True) if shap_tables else pd.DataFrame()

    # Final next-quarter forecast. Training uses all target-known observations through the latest origin.
    section("STEP 6 — FINAL REFIT AND NEXT-QUARTER FORECAST")
    latest_t = int(d["t_idx"].max())
    shock_df = detect_sector_shocks(d)
    shock_df.to_csv(TABLE_DIR / "sector_shocks.csv", index=False)
    latest = d[d["t_idx"] == latest_t].copy()
    forecast_rows = []
    for target, selected in selected_models.items():
        train_all = usable(d, features, target, require_target=True)
        train_all = train_all[train_all["target_idx"] <= latest_t].copy()
        launch = usable(d, features, target, require_target=False)
        launch = launch[launch["t_idx"] == latest_t].copy()
        pred, final_pipe = fit_full_predict(selected, train_all, launch, features, target, baseline_history=d)
        if final_pipe is not None:
            import joblib
            model_path = MODEL_DIR / f"{target}_{selected.name.replace(' ', '_')}_final.joblib"
            joblib.dump({
                "pipeline": final_pipe, "target": target, "features": features,
                "params": selected.params, "trained_through_origin": qlabel(latest_t)
            }, model_path)
        # Calibrate intervals only from development OOF predictions, not from the test outcome.
        selected_oof = selected_oof_cache[target]
        residuals = target_space_residuals(selected_oof, target)
        lo80, hi80 = interval_bounds(pred, launch, target, residuals, 0.80)
        lo95, hi95 = interval_bounds(pred, launch, target, residuals, 0.95)
        for i, row in launch.reset_index(drop=True).iterrows():
            latest_val = float(row[TARGETS[target]["raw"]])
            forecast_val = float(pred[i])
            forecast_rows.append({
                "Target": target, "Company_Ticker": row["Company_Ticker"], "Company_Name": row["Company_Name"],
                "From_Quarter": qlabel(latest_t), "Forecast_Quarter": qlabel(latest_t + 1),
                "Latest": latest_val, "Forecast": forecast_val,
                "Change_%": (forecast_val / latest_val - 1) * 100 if abs(latest_val) > 1e-12 else np.nan,
                "lo80": float(lo80[i]), "hi80": float(hi80[i]),
                "lo95": float(lo95[i]), "hi95": float(hi95[i]),
                "Model": selected.name,
                "Current_Altman_Z": float(row["Altman_Z_Score"]) if "Altman_Z_Score" in row else np.nan,
            })
    forecast_df = pd.DataFrame(forecast_rows)

    cv_all.to_csv(TABLE_DIR / "model_comparison_cv.csv", index=False)
    test_df.to_csv(TABLE_DIR / "test_predictions.csv", index=False)
    selection_df.to_csv(TABLE_DIR / "selected_models.csv", index=False)
    intervals_df.to_csv(TABLE_DIR / "interval_coverage_test.csv", index=False)
    forecast_df.to_csv(TABLE_DIR / "next_quarter_forecasts.csv", index=False)
    if not importance_df.empty:
        importance_df.to_csv(TABLE_DIR / "feature_importance.csv", index=False)
    if not shap_df.empty:
        shap_df.to_csv(TABLE_DIR / "shap_importance.csv", index=False)
    save_plots(cv_all, test_df, forecast_df)

    # Dashboard-ready compact JSON.
    dashboard = {
        "meta": {"latest_origin": qlabel(latest_t), "forecast_quarter": qlabel(latest_t + 1),
                 "dev_end": DEV_TARGET_END, "test_start": TEST_TARGET_START, "feature_count": len(features)},
        "selected_models": selection_rows,
        "forecasts": forecast_df.to_dict(orient="records"),
        "test_metrics": [],
        "interval_coverage": intervals_df.to_dict(orient="records"),
    }
    for target in TARGETS:
        g = test_df[test_df["Target"] == target]
        if not g.empty:
            dashboard["test_metrics"].append({"Target": target, **metrics(g), "Model": selected_models[target].name})
    with open(OUTPUT_DIR / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard, f, indent=2, default=str)

    # Technical audit / metadata.
    metadata = {
        "dataset": DATA_PATH, "rows": len(d), "companies": int(d.Company_Ticker.nunique()),
        "features": features, "test_target_start": TEST_TARGET_START, "dev_target_end": DEV_TARGET_END,
        "walk_forward_folds": N_WALK_FOLDS, "validation_window_quarters": VAL_WINDOW,
        "models": {"xgboost": HAS_XGB and USE_XGBOOST, "lightgbm": HAS_LGBM and USE_LIGHTGBM, "shap": HAS_SHAP and USE_SHAP,
                   "time_series_candidates": HAS_STATSMODELS},
        "candidates": [{"name": c.name, "kind": c.kind, "params": c.params} for c in candidate_grid()],
        "information_policy": "Current company fundamentals at t are assumed available; macro variables are lagged to t-1/t-4; no future target values in features.",
        "primary_metric": "WAPE",
        "selection_weights": {"WAPE": 0.50, "RMSE": 0.25, "sMAPE": 0.15, "Directional_Accuracy": 0.10},
        "seed": SEED,
    }
    with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    # Compact report.
    report = []
    report += [
        "ULTIMATE FINANCIAL FORECASTING — EXECUTION SUMMARY",
        "=" * 72,
        f"Dataset: {DATA_PATH}", f"Forecast origin: {qlabel(latest_t)}", f"Forecast quarter: {qlabel(latest_t + 1)}",
        f"Development target end: {DEV_TARGET_END}", f"Final test target start: {TEST_TARGET_START}", "",
        "INFORMATION CUTOFF",
        "Current company fundamentals at quarter t are assumed available for forecasting t+1.",
        "Macro variables are lagged because publication/revision dates are not present in the dataset.",
        "All lags/rolling features are computed within company and use only t or earlier values.", "",
        "MODEL SELECTION",
        "Walk-forward CV is performed only inside the development period.",
        "The strongest seasonal baseline is a guardrail: a candidate model must improve CV WAPE before being accepted.",
        "Candidates are 9 ML configurations and 3 per-company time-series models (SARIMA, ETS, BSM).",
        "Eligible candidates are ranked by 50% WAPE, 25% RMSE, 15% sMAPE and 10% direction accuracy.",
        "The final test window is evaluated once after selection.", "",
    ]
    for row in selection_rows:
        report += [
            f"[{row['Target']}] selected={row['Selected_Model']}",
            f"  CV WAPE={row['CV_WAPE']:.4f}% | baseline={row['Baseline_Reference']} ({row['Baseline_CV_WAPE']:.4f}%)",
            f"  Reason: {row['Reason']}",
        ]
        tm = dashboard["test_metrics"]
        trow = next((x for x in tm if x["Target"] == row["Target"]), None)
        if trow:
            report.append(f"  TEST WAPE={trow['WAPE']:.4f}% | RMSE={trow['RMSE']:.4f} | R2={trow['R2']:.4f} | Direction={trow['Directional_Accuracy']:.1f}%")
        report.append("")
    report += [
        "INTERVALS", "80% and 95% empirical intervals are calibrated from walk-forward OOF residuals only; test residuals are not used for calibration.",
        "ROBUSTNESS", "Sector-shock detection is diagnostic; final refit keeps shocks rather than deleting real economic events by default.",
        "LIMITATION", "If exact financial-statement publication dates are obtained, rerun a stricter lagged-financial sensitivity to verify the information cutoff.",
    ]
    (OUTPUT_DIR / "model_development_summary.txt").write_text("\n".join(report), encoding="utf-8")
    log(f"\nPipeline finished in {time.time()-start:.1f}s. Outputs: {OUTPUT_DIR.resolve()}")
    return {"selected_models": selected_models, "cv": cv_all, "test": test_df, "forecasts": forecast_df}


def main():
    run_pipeline()


if __name__ == "__main__":
    main()
