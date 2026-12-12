"""Automatic forecasting with rolling-origin backtesting.

Method (same philosophy as the research pipeline: benchmarks first, out-of-sample evidence decides):
1. Candidate models: naive (random walk), seasonal naive, drift, seasonal-growth median, ETS (damped Holt-Winters),
   ARIMA / SARIMA (order by AIC), Theta, and an equal-weight combination of ETS + ARIMA + Theta.
2. Rolling-origin backtest: each model is re-fitted at several past origins and forecasts 1…H steps ahead,
   using only data available at that origin.
3. The model with the lowest backtest WAPE is selected; ties within 2 % favour the simpler model.
4. Prediction intervals: empirical quantiles of backtest errors (log-ratio errors for positive series),
   per horizon, pooled with √h scaling when too few errors exist at a horizon.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SIMPLICITY = {"Naive": 0, "Seasonal naive": 0, "Drift": 1, "Seasonal growth": 1, "Theta": 2, "ETS": 3, "ARIMA": 3, "Combination": 4}
DESCRIPTION = {
    "Naive": "Next value = last value (random walk). The minimum benchmark.",
    "Seasonal naive": "Next value = same period last year.",
    "Drift": "Random walk with the historical average growth rate.",
    "Seasonal growth": "Last value × median same-season growth of recent years.",
    "ETS": "Exponential smoothing with damped trend (and seasonality when present).",
    "ARIMA": "ARIMA / seasonal ARIMA, order chosen by AIC.",
    "Theta": "Theta method — a strong, robust benchmark from the M3 forecasting competition.",
    "Combination": "Equal-weight average of ETS, ARIMA and Theta (forecast combination).",
}


def _positive(y: np.ndarray) -> bool:
    return bool(np.all(y > 0))


def f_naive(y, m, H):
    return np.repeat(y[-1], H)


def f_snaive(y, m, H):
    return np.array([y[-m + (h % m)] if len(y) >= m else y[-1] for h in range(H)])


def f_drift(y, m, H):
    if _positive(y):
        g = np.mean(np.diff(np.log(y)))
        return y[-1] * np.exp(g * np.arange(1, H + 1))
    slope = (y[-1] - y[0]) / max(len(y) - 1, 1)
    return y[-1] + slope * np.arange(1, H + 1)


def f_sgrowth(y, m, H, years=5):
    """Seasonal-growth median: for each step, median of the growth between the same pair of seasons in past years."""
    out, hist = [], list(y)
    for h in range(H):
        arr = np.asarray(hist); n = len(arr)
        gs = []
        for k in range(1, years + 1):
            i_next, i_prev = n - k * m, n - k * m - 1
            if i_prev >= 0 and i_next < n:
                a, b = arr[i_next], arr[i_prev]
                if a > 0 and b > 0:
                    gs.append(np.log(a / b))
        val = arr[-1] * np.exp(np.median(gs)) if gs and arr[-1] > 0 else arr[-1]
        out.append(val); hist.append(val)
    return np.asarray(out)


def _tx(y):
    if _positive(y):
        return np.log(y), np.exp
    s = max(np.mean(np.abs(y)), 1e-9)
    return y / s, (lambda z, s=s: z * s)


def f_ets(y, m, H):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    z, inv = _tx(y)
    seasonal = "add" if (m > 1 and len(y) >= 2 * m + 2) else None
    init = "heuristic" if (seasonal and len(y) >= max(10, 2 * m + 2)) or (not seasonal and len(y) >= 10) else "estimated"
    mod = ExponentialSmoothing(z, trend="add", damped_trend=True, seasonal=seasonal, seasonal_periods=m if seasonal else None,
                               initialization_method=init)
    fit = mod.fit(optimized=True, use_brute=False)
    return inv(fit.forecast(H))


ARIMA_CANDIDATES = {
    False: [((0, 1, 1), (0, 0, 0, 0)), ((1, 1, 0), (0, 0, 0, 0)), ((1, 1, 1), (0, 0, 0, 0)), ((0, 1, 0), (0, 0, 0, 0))],
    True: [((0, 1, 1), (0, 1, 1)), ((1, 1, 0), (0, 1, 1))],
}


def _sarimax(z, o, so, m):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    seas = so[3] if len(so) == 4 else (so + (m,))[3]
    so4 = so if len(so) == 4 else so + (m,)
    nonseasonal = so4[:3] == (0, 0, 0)
    return SARIMAX(z, order=o, seasonal_order=(0, 0, 0, 0) if nonseasonal else so4,
                   trend="c" if (nonseasonal or so4[1] == 0) else "n", concentrate_scale=True).fit(disp=False, maxiter=80)


def _arima_order(z, m):
    """Small, standard candidate set (incl. the 'airline' model) compared by AIC — fast and robust on short series."""
    seasonal = m > 1 and len(z) >= 3 * m
    best, best_aic = ARIMA_CANDIDATES[False][0], np.inf
    for o, so in ARIMA_CANDIDATES[False] + (ARIMA_CANDIDATES[True] if seasonal else []):
        try:
            r = _sarimax(z, o, so, m)
            if np.isfinite(r.aic) and r.aic < best_aic:
                best, best_aic = (o, so), r.aic
        except Exception:
            continue
    return best


def f_arima(y, m, H, order=None):
    z, inv = _tx(y)
    o, so = order or _arima_order(z, m)
    r = _sarimax(z, o, so, m)
    return inv(np.asarray(r.forecast(H)))


def f_theta(y, m, H):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    z, inv = _tx(y)
    deseas = bool(m > 1 and len(y) >= 2 * m and _positive(y))
    res = ThetaModel(z, period=m if m > 1 else None, deseasonalize=deseas, method="additive").fit()
    return inv(np.asarray(res.forecast(H)))


@dataclass
class ForecastResult:
    selected: str
    point: np.ndarray
    lo80: np.ndarray
    hi80: np.ndarray
    lo95: np.ndarray
    hi95: np.ndarray
    leaderboard: pd.DataFrame
    backtest: pd.DataFrame
    horizon_error: pd.DataFrame
    all_forecasts: Dict[str, np.ndarray] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    n_obs: int = 0


def candidates(n: int, m: int) -> Dict[str, Callable]:
    c = {"Naive": f_naive, "Drift": f_drift}
    if m > 1 and n >= m + 1:
        c["Seasonal naive"] = f_snaive
    if m > 1 and n >= 2 * m + 1:
        c["Seasonal growth"] = f_sgrowth
    if n >= max(6, 2 * m + 2):
        c["ETS"] = f_ets
        c["Theta"] = f_theta
        c["ARIMA"] = f_arima
        c["Combination"] = None   # built from ETS, ARIMA, Theta
    return c


def _run(name, fn, y, m, H, cache):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _run_inner(name, fn, y, m, H, cache)


def _run_inner(name, fn, y, m, H, cache):
    try:
        if name == "Combination":
            parts = [cache.get(k) for k in ("ETS", "ARIMA", "Theta")]
            parts = [p for p in parts if p is not None]
            return np.mean(parts, axis=0) if parts else None
        f = fn(y, m, H)
        f = np.asarray(f, float)
        return f if np.all(np.isfinite(f)) else None
    except Exception:
        return None


@dataclass
class BacktestCore:
    y: np.ndarray
    m: int
    Hmax: int
    bt: pd.DataFrame
    allf: Dict[str, np.ndarray]
    mase_scale: float
    names: List[str]
    notes: List[str]


def run_backtest(series: pd.Series, m: int, Hmax: int, n_origins: Optional[int] = None) -> BacktestCore:
    """Fit every candidate at several past origins (rolling origin, expanding window) and once on all data."""
    s_ = series.dropna().astype(float); y = s_.to_numpy(); idx = list(s_.index)
    n = len(y)
    if n < 3:
        raise ValueError("At least 3 observations are needed to forecast.")
    cands = candidates(n, m)
    heavy_min = max(6, 2 * m + 2)
    min_train = heavy_min if "ETS" in cands else max(2, m + 1)
    if n_origins is None:   # more origins on long histories -> steadier error quantiles
        n_origins = {1: 10 if n >= 20 else 6, 4: 20 if n >= 40 else 8, 12: 24 if n >= 72 else 8}.get(m, 8)
    origins = list(range(max(min_train, n - n_origins), n))
    lag = m if (m > 1 and n > m) else 1
    mase_scale = float(np.mean(np.abs(y[lag:] - y[:-lag]))) if n > lag else 0.0
    bt_cands = dict(cands)
    if "ARIMA" in cands and origins:
        z0, _ = _tx(y[:origins[0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bt_order = _arima_order(z0, m)          # order chosen on data before the first backtest origin only
        bt_cands["ARIMA"] = (lambda yy, mm, HH, o=bt_order: f_arima(yy, mm, HH, order=o))
    rows = []
    for o in origins:
        tr = y[:o]; avail = min(Hmax, n - o); cache = {}
        for name, fn in bt_cands.items():
            if name in ("ETS", "ARIMA", "Theta", "Combination") and o < heavy_min:
                continue
            f = _run(name, fn, tr, m, Hmax, cache)
            if f is None:
                continue
            cache[name] = f
            for h in range(avail):
                rows.append({"origin": o, "h": h + 1, "model": name, "actual": y[o + h], "pred": f[h]})
    cache, allf = {}, {}
    for name, fn in cands.items():
        f = _run(name, fn, y, m, Hmax, cache)
        if f is not None:
            cache[name] = f; allf[name] = f
    notes = []
    if origins and _positive(y):
        lag_ = m if n > m else 1
        jumps = np.abs(np.log(y[lag_:] / y[:-lag_]))
        lo_i = max(origins[0] - lag_, 0)
        if lo_i < len(jumps) and jumps[lo_i:].max() > np.log(2.5):
            k = int(np.argmax(jumps[lo_i:] > np.log(2.5))) + lo_i + lag_   # first period of the shift
            ratio = y[k] / y[k - lag_]
            notes.append(f"The backtest window contains an abrupt level shift starting [[{k}]] ({ratio:.1f}× the same period a year earlier). "
                         "Forecast ranges are built from those backtest errors, so they are deliberately wide, especially on the upside.")
    if n < {1: 8, 4: 16, 12: 36}.get(m, 8):
        notes.append(f"Only {n} observations: backtest evidence is thin and intervals are approximate.")
    return BacktestCore(y, m, Hmax, pd.DataFrame(rows), allf, mase_scale, list(cands), notes)


def select(core: BacktestCore, H: int) -> ForecastResult:
    """Choose the model for horizon H from the backtest (scores over steps 1…H) and build intervals."""
    y, m = core.y, core.m
    H = min(H, core.Hmax)
    bt = core.bt[core.bt.h <= H] if not core.bt.empty else core.bt
    notes = list(core.notes)
    lb_rows = []
    for name in core.names:
        g = bt[bt.model == name] if not bt.empty else pd.DataFrame()
        if g.empty or name not in core.allf:
            continue
        w = np.abs(g.actual - g.pred).sum() / max(np.abs(g.actual).sum(), 1e-12) * 100
        mase = np.mean(np.abs(g.actual - g.pred)) / core.mase_scale if core.mase_scale > 0 else np.nan
        lb_rows.append({"Model": name, "Backtest WAPE %": w, "MASE": mase, "Forecasts scored": len(g),
                        "Origins": g.origin.nunique(), "Description": DESCRIPTION[name]})
    lb = pd.DataFrame(lb_rows)
    if lb.empty:
        selected = "Naive"
        notes.append("Too little history for a backtest — the naive forecast is shown with indicative intervals.")
    else:
        full = lb[lb.Origins >= max(1, lb.Origins.max() // 2)]
        best = full["Backtest WAPE %"].min()
        near = full[full["Backtest WAPE %"] <= best * 1.02 + 1e-9].copy()
        near["simp"] = near.Model.map(SIMPLICITY)
        selected = near.sort_values(["simp", "Backtest WAPE %"]).Model.iloc[0]
        lb["Selected"] = lb.Model == selected
        lb = lb.sort_values("Backtest WAPE %").reset_index(drop=True)
    point = core.allf.get(selected, f_naive(y, m, core.Hmax))[:H]
    pos = _positive(y) and np.all(point > 0)
    g = bt[bt.model == selected] if not bt.empty else pd.DataFrame()
    scale = max(np.mean(np.abs(y)), 1e-9)
    if len(g):
        use_log = pos and (g.actual > 0).all() and (g.pred > 0).all()
        g = g.assign(e=np.log(g.actual / g.pred) if use_log else (g.actual - g.pred) / scale)
    else:
        use_log = pos
    lo80, hi80, lo95, hi95 = [np.empty(H) for _ in range(4)]
    herr = []
    for h in range(1, H + 1):
        eh = g[g.h == h].e.to_numpy() if len(g) else np.array([])
        if len(eh) >= 6:
            q = np.quantile(eh, [0.10, 0.90, 0.025, 0.975]); src = "horizon-specific backtest errors"
        elif len(g) >= 4:
            pooled = (g.e / np.sqrt(g.h)).to_numpy() * np.sqrt(h)
            q = np.quantile(pooled, [0.10, 0.90, 0.025, 0.975]); src = "pooled backtest errors, √h-scaled"
        else:
            sd = (np.std(np.diff(np.log(y))) if pos else np.std(np.diff(y)) / scale) * np.sqrt(h)
            q = np.array([-1.2816, 1.2816, -1.96, 1.96]) * (sd if np.isfinite(sd) and sd > 0 else 0.1); src = "random-walk approximation"
        q = list(q); q[2] = min(q[2], q[0]); q[3] = max(q[3], q[1])
        p = point[h - 1]
        if use_log:
            lo80[h-1], hi80[h-1], lo95[h-1], hi95[h-1] = (p * np.exp(x) for x in q)
        else:
            lo80[h-1], hi80[h-1], lo95[h-1], hi95[h-1] = (p + x * scale for x in q)
        gh = g[g.h == h] if len(g) else pd.DataFrame()
        herr.append({"Step ahead": h, "Backtest WAPE %": (np.abs(gh.actual - gh.pred).sum() / max(np.abs(gh.actual).sum(), 1e-12) * 100) if len(gh) else np.nan,
                     "Errors available": len(gh), "Interval basis": src})
    return ForecastResult(selected, point, lo80, hi80, lo95, hi95, lb, bt, pd.DataFrame(herr),
                          {k: v[:H] for k, v in core.allf.items()}, notes, len(y))


def backtest_forecast(series: pd.Series, m: int, H: int, n_origins: Optional[int] = None) -> ForecastResult:
    return select(run_backtest(series, m, H, n_origins), H)


def future_index(last: pd.Period, H: int) -> List[pd.Period]:
    return [last + i for i in range(1, H + 1)]
