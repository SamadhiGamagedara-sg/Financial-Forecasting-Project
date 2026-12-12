"""Access to the research pipeline: its output files, its own functions (imported, never re-implemented),
listed-company statements, and statistical helpers used on the model-evidence pages."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats

APP_DIR = Path(__file__).resolve().parent.parent
ROOT = APP_DIR.parent
DATA = APP_DIR / "data"
PIPELINE_FILE = "ultimate_financial_forecasting_pipeline.py"
DATASET_FILE = "FINAL_MODEL_READY_CLEANED_DATASET.csv"
TARGETS = ["Turnover", "EBIT", "PAT"]
TARGET_RAW = {"Turnover": "revenue", "EBIT": "ebit", "PAT": "net_profit"}
TARGET_LONG = {"Turnover": "Turnover", "EBIT": "EBIT", "PAT": "Profit after tax"}


def _first(paths):
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


def output_dir() -> Optional[Path]:
    return _first([os.environ.get("OUTPUT_DIR"), ROOT / "ultimate_model_output", Path.cwd() / "ultimate_model_output"])


def dataset_path() -> Optional[Path]:
    return _first([os.environ.get("DATA_PATH"), ROOT / DATASET_FILE, Path.cwd() / DATASET_FILE, ROOT / "data" / DATASET_FILE])


def pipeline_path() -> Optional[Path]:
    return _first([ROOT / PIPELINE_FILE, Path.cwd() / PIPELINE_FILE])


def signature(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return "missing"
    if path.is_file():
        s = path.stat(); return f"{s.st_mtime_ns}:{s.st_size}"
    return "|".join(f"{p.name}:{p.stat().st_mtime_ns}" for p in sorted(path.rglob("*.csv")))


def _csv(p: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


def load_outputs(out: Path) -> Dict:
    t = out / "tables"; c = out / "notebook_cache"
    b = {k: _csv(t / f) for k, f in [("cv", "model_comparison_cv.csv"), ("selected", "selected_models.csv"), ("test", "test_predictions.csv"),
                                       ("coverage", "interval_coverage_test.csv"), ("forecasts", "next_quarter_forecasts.csv"),
                                       ("importance", "feature_importance.csv"), ("shap", "shap_importance.csv"), ("shocks", "sector_shocks.csv")]}
    pc = [x for x in (_csv(t / f"{tg}_per_company_test.csv") for tg in TARGETS) if x is not None]
    b["per_company"] = pd.concat(pc, ignore_index=True) if pc else None
    for k, f in [("dash", "dashboard_data.json"), ("meta", "metadata.json")]:
        try:
            b[k] = json.loads((out / f).read_text(encoding="utf-8"))
        except Exception:
            b[k] = None
    try:
        b["summary_txt"] = (out / "model_development_summary.txt").read_text(encoding="utf-8")
    except Exception:
        b["summary_txt"] = None
    b["models"] = sorted(str(p) for p in (out / "models").glob("*.joblib")) if (out / "models").exists() else []
    b["plots"] = sorted(str(p) for p in (out / "plots").glob("*.png")) if (out / "plots").exists() else []
    for k in ("classical", "tuning_search", "rolling", "rolling_picks"):
        b[k] = _csv(c / f"{k}.csv")
    b["root"] = str(out)
    return b


def load_pipeline(path: Path):
    spec = importlib.util.spec_from_file_location("forecast_pipeline_for_dashboard", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                     # dataclasses resolve their module through sys.modules
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def prepare_panel(mod, data_path: Path):
    """Rebuild the exact modelling panel with the pipeline's own functions."""
    with contextlib.redirect_stdout(io.StringIO()):
        d = mod.load_data(str(data_path)); d = mod.create_targets(d); d, feats = mod.build_features(d)
    return d, feats


def baseline_on_test(mod, d, feats, selected: pd.DataFrame, test_start: str) -> pd.DataFrame:
    out = []
    for _, r in selected.iterrows():
        tg = r.Target
        u = mod.usable(d, feats, tg, require_target=True)
        te = u[u.target_idx >= mod.qindex(test_start)].copy()
        preds = mod.baseline_predictions(d, te, tg)
        o = te[["Company_Ticker", "t_idx", "target_idx"]].copy()
        o["Target"] = tg; o["Baseline"] = r.Baseline_Reference
        o["baseline_pred"] = preds.get(r.Baseline_Reference, np.full(len(te), np.nan))
        out.append(o)
    return pd.concat(out, ignore_index=True)


def wape(a, p) -> float:
    a = np.asarray(a, float); p = np.asarray(p, float); ok = np.isfinite(a) & np.isfinite(p)
    return float(np.abs(a[ok] - p[ok]).sum() / max(np.abs(a[ok]).sum(), 1e-12) * 100) if ok.any() else np.nan


def dm_hln(e_model, e_base, h: int = 1):
    """Diebold–Mariano test with the Harvey–Leybourne–Newbold small-sample correction (absolute loss)."""
    d_ = np.asarray(e_model, float) - np.asarray(e_base, float); T = len(d_)
    if T < 4 or np.allclose(d_.std(), 0):
        return np.nan, np.nan, T
    var = np.mean((d_ - d_.mean()) ** 2) / T
    dm = d_.mean() / np.sqrt(var)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(hln), float(2 * stats.t.sf(abs(hln), df=T - 1)), T


def load_listed() -> pd.DataFrame:
    return pd.read_csv(DATA / "listed_quarterly.csv")


def listed_statements(ticker: str, freq: str) -> pd.DataFrame:
    """Canonical statements for one listed company, quarterly or aggregated to annual."""
    from .schema import FLOW
    q = load_listed(); q = q[q.Company_Ticker == ticker].sort_values(["Year", "Quarter"])
    cols = [c for c in q.columns if c not in ("Company_Ticker", "Company_Name", "Year", "Quarter")]
    if freq == "Annual":
        agg = {c: ("sum" if c in FLOW else "last") for c in cols}
        a = q.groupby("Year").agg(agg)
        a.index = pd.PeriodIndex([pd.Period(year=int(y), freq="Y") for y in a.index])
        return a.astype(float)
    q.index = pd.PeriodIndex([pd.Period(f"{int(y)}Q{int(k)}", "Q") for y, k in zip(q.Year, q.Quarter)])
    return q[cols].astype(float)


def listed_companies() -> pd.DataFrame:
    return load_listed()[["Company_Ticker", "Company_Name"]].drop_duplicates().sort_values("Company_Ticker").reset_index(drop=True)
