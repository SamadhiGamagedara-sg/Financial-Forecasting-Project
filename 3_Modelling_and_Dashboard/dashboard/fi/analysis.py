"""Ratio analysis, financial-health scoring, DuPont, Altman Z'' and operating-leverage (break-even) analysis.

Conventions
-----------
* Flow items (income statement, cash flow) are converted to trailing-twelve-month (TTM) totals when the data is
  quarterly or monthly, so that every ratio is on an annual basis and comparable with annual benchmarks.
* Stock items (balance sheet) are taken at period end.
* Growth is year-on-year (same period last year) to avoid seasonal distortion.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .schema import FIELDS, FLOW, STOCK


def ttm(d: pd.DataFrame, m: int) -> pd.DataFrame:
    """Annualise flows: trailing sum over m periods (requires a complete window)."""
    out = d.copy()
    if m > 1:
        for k in FLOW:
            if k in out:
                out[k] = d[k].rolling(m, min_periods=m).sum()
    return out


def _div(a, b):
    a = pd.to_numeric(a, errors="coerce"); b = pd.to_numeric(b, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return r.where(b.abs() > 1e-12)


def ratios(d: pd.DataFrame, m: int) -> pd.DataFrame:
    a = ttm(d, m)
    g = lambda k: a[k] if k in a else pd.Series(np.nan, index=a.index)
    r = pd.DataFrame(index=d.index)
    r["Revenue (annualised)"] = g("revenue")
    r["Revenue growth YoY"] = _div(g("revenue"), g("revenue").shift(m)) - 1
    r["Gross margin"] = _div(g("gross_profit"), g("revenue"))
    r["EBIT margin"] = _div(g("ebit"), g("revenue"))
    r["Net margin"] = _div(g("net_profit"), g("revenue"))
    r["ROA"] = _div(g("net_profit"), g("total_assets"))
    r["ROE"] = _div(g("net_profit"), g("total_equity"))
    r["Asset turnover"] = _div(g("revenue"), g("total_assets"))
    r["Equity multiplier"] = _div(g("total_assets"), g("total_equity"))
    r["Current ratio"] = _div(g("current_assets"), g("current_liabilities"))
    r["Quick ratio"] = _div(g("current_assets") - g("inventories").fillna(0), g("current_liabilities"))
    r["Cash ratio"] = _div(g("cash"), g("current_liabilities"))
    r["Debt to equity"] = _div(g("total_debt") if g("total_debt").notna().any() else g("total_liabilities"), g("total_equity"))
    r["Liabilities to assets"] = _div(g("total_liabilities"), g("total_assets"))
    r["Interest coverage"] = _div(g("ebit"), g("finance_cost").abs())
    r["Receivable days"] = _div(g("receivables"), g("revenue")) * 365
    r["Inventory days"] = _div(g("inventories"), g("cost_of_sales").abs()) * 365
    r["Payable days"] = _div(g("payables"), g("cost_of_sales").abs()) * 365
    r["Cash conversion (OCF / profit)"] = _div(g("operating_cash_flow"), g("net_profit"))
    r["Free cash flow"] = g("operating_cash_flow") - g("capex").abs()
    r["Effective tax rate"] = _div(g("tax"), g("pbt"))
    # Altman Z'' (non-manufacturing / emerging-market version, book values; Altman 2005)
    wc = g("current_assets") - g("current_liabilities")
    X1 = _div(wc, g("total_assets")); X2 = _div(g("retained_earnings"), g("total_assets"))
    X3 = _div(g("ebit"), g("total_assets")); X4 = _div(g("total_equity"), g("total_liabilities"))
    r["Altman Z''"] = 6.56 * X1 + 3.26 * X2 + 6.72 * X3 + 1.05 * X4
    return r.replace([np.inf, -np.inf], np.nan)


PCT = {"Revenue growth YoY", "Gross margin", "EBIT margin", "Net margin", "ROA", "ROE", "Liabilities to assets", "Effective tax rate"}
DAYS = {"Receivable days", "Inventory days", "Payable days"}
TIMES = {"Current ratio", "Quick ratio", "Cash ratio", "Debt to equity", "Interest coverage", "Asset turnover",
         "Equity multiplier", "Cash conversion (OCF / profit)", "Altman Z''"}


def fmt_ratio(name: str, v) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    if name in PCT:
        return f"{v*100:.1f}%"
    if name in DAYS:
        return f"{v:.0f} days"
    if name in TIMES:
        return f"{v:.2f}×" if name != "Altman Z''" else f"{v:.2f}"
    return f"{v:,.0f}"


# ----------------------------------------------------------------------------------------- health score
# (ratio, direction, bad, good, weight, pillar).  Score is linear between 'bad' (0) and 'good' (100).
SCORE_RULES = [
    ("Net margin", +1, 0.00, 0.08, 1.0, "Profitability"),
    ("ROE", +1, 0.00, 0.15, 1.0, "Profitability"),
    ("EBIT margin", +1, 0.00, 0.10, 1.0, "Profitability"),
    ("Current ratio", +1, 0.8, 1.8, 1.0, "Liquidity"),
    ("Quick ratio", +1, 0.4, 1.0, 1.0, "Liquidity"),
    ("Debt to equity", -1, 3.0, 0.8, 1.0, "Solvency"),
    ("Interest coverage", +1, 1.0, 5.0, 1.2, "Solvency"),
    ("Altman Z''", +1, 1.1, 2.6, 1.2, "Solvency"),
    ("Asset turnover", +1, 0.4, 1.5, 0.8, "Efficiency"),
    ("Inventory days", -1, 180, 60, 0.8, "Efficiency"),
    ("Receivable days", -1, 120, 30, 0.8, "Efficiency"),
    ("Revenue growth YoY", +1, -0.10, 0.10, 1.0, "Growth"),
]
PILLARS = ["Profitability", "Liquidity", "Solvency", "Efficiency", "Growth"]


def _lin(v, d, bad, good):
    if v is None or not np.isfinite(v):
        return np.nan
    x = (v - bad) / (good - bad)
    return float(np.clip(x, 0, 1) * 100)


def health_score(r_last: pd.Series) -> Tuple[float, pd.DataFrame]:
    rows = []
    for name, d, bad, good, w, pillar in SCORE_RULES:
        v = r_last.get(name, np.nan)
        rows.append({"Pillar": pillar, "Ratio": name, "Value": v, "Display": fmt_ratio(name, v),
                     "Score": _lin(v, d, bad, good), "Weight": w,
                     "Benchmark": f"0 at {fmt_ratio(name, bad)} → 100 at {fmt_ratio(name, good)}"})
    t = pd.DataFrame(rows)
    ok = t.Score.notna()
    total = float(np.average(t.Score[ok], weights=t.Weight[ok])) if ok.any() else np.nan
    return total, t


def pillar_scores(t: pd.DataFrame) -> pd.Series:
    out = {}
    for p in PILLARS:
        g = t[(t.Pillar == p) & t.Score.notna()]
        out[p] = float(np.average(g.Score, weights=g.Weight)) if len(g) else np.nan
    return pd.Series(out)


def grade(score: float) -> Tuple[str, str]:
    if not np.isfinite(score):
        return "Insufficient data", "neutral"
    if score >= 70:
        return "Strong", "good"
    if score >= 50:
        return "Stable", "ok"
    if score >= 35:
        return "Watch", "warn"
    return "Weak", "bad"


def altman_zone(z: float) -> Tuple[str, str]:
    if not np.isfinite(z):
        return "n/a", "neutral"
    if z > 2.6:
        return "Safe zone", "good"
    if z >= 1.1:
        return "Grey zone", "warn"
    return "Distress zone", "bad"


# ----------------------------------------------------------------------------------------- operating leverage
def cost_structure(d: pd.DataFrame, m: int) -> Optional[dict]:
    """Estimate fixed vs variable operating costs: OpCost_t = F + v·Revenue_t (annual or TTM points).

    Returns break-even revenue F/(1−v) and the degree of operating leverage at the latest revenue.
    Only reported when the fit is economically sensible (F > 0, 0 < v < 1) and uses ≥ 5 points.
    """
    a = ttm(d, m)
    if "ebit" not in a or "revenue" not in a:
        return None
    pts = pd.DataFrame({"rev": a.revenue, "cost": a.revenue - a.ebit}).dropna()
    if m > 1 and len(pts) >= 5 * m:
        pts = pts.iloc[::-1].iloc[::m].iloc[::-1]   # non-overlapping 12-month windows ending at the latest period
    if len(pts) < 5:
        return None
    X = np.column_stack([np.ones(len(pts)), pts.rev.values])
    beta, *_ = np.linalg.lstsq(X, pts.cost.values, rcond=None)
    F, v = float(beta[0]), float(beta[1])
    resid = pts.cost.values - X @ beta
    r2 = 1 - (resid ** 2).sum() / ((pts.cost - pts.cost.mean()) ** 2).sum()
    fixed_share = F / max(pts.cost.mean(), 1e-9)
    if not (F > 0 and 0 < v < 1):
        return {"valid": False, "F": F, "v": v, "r2": r2, "n": len(pts),
                "reason": "the fitted cost line does not have positive fixed costs with a variable-cost ratio between 0 and 1"}
    if fixed_share < 0.03:
        return {"valid": False, "F": F, "v": v, "r2": r2, "n": len(pts),
                "reason": f"operating costs move almost one-for-one with revenue (estimated fixed share {fixed_share*100:.1f}% of costs), so a break-even level is not meaningful"}
    rev = float(a.revenue.dropna().iloc[-1]); ebit = rev - (F + v * rev)
    be = F / (1 - v)
    return {"valid": True, "F": F, "v": v, "r2": r2, "n": len(pts), "breakeven": be, "rev": rev,
            "margin_of_safety": (rev - be) / rev, "DOL": (rev * (1 - v)) / ebit if ebit > 0 else np.nan}


def dupont(r: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Net margin": r["Net margin"], "Asset turnover": r["Asset turnover"],
                         "Equity multiplier": r["Equity multiplier"], "ROE": r["ROE"]}).dropna(how="all")
