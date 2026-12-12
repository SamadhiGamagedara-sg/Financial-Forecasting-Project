"""Peer benchmarking against the five listed Sri Lankan motor-sector companies (annual, project dataset)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import ratios

DATA = Path(__file__).resolve().parent.parent / "data"
BENCH = ["Revenue growth YoY", "Gross margin", "EBIT margin", "Net margin", "ROE", "ROA", "Current ratio",
         "Debt to equity", "Interest coverage", "Inventory days", "Receivable days", "Asset turnover"]
HIGHER_IS_BETTER = {"Revenue growth YoY": True, "Gross margin": True, "EBIT margin": True, "Net margin": True, "ROE": True,
                    "ROA": True, "Current ratio": True, "Debt to equity": False, "Interest coverage": True,
                    "Inventory days": False, "Receivable days": False, "Asset turnover": True}


def load_peers() -> pd.DataFrame:
    p = pd.read_csv(DATA / "peers_motor_sector_annual.csv")
    p["retained_earnings"] = p.total_equity - p.share_capital
    return p


def peer_ratios() -> pd.DataFrame:
    p = load_peers(); out = []
    for (t, n), g in p.groupby(["Company_Ticker", "Company_Name"]):
        g = g.set_index(pd.PeriodIndex([pd.Period(year=y, freq="Y") for y in g.Year]))
        r = ratios(g.drop(columns=["Company_Ticker", "Company_Name", "Year"]), 1)
        r["Company"] = n; r["Ticker"] = t; r["Year"] = r.index.year
        out.append(r.reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


def benchmark(company_last: pd.Series, year: int, pr: pd.DataFrame, exclude: str | None = None) -> pd.DataFrame:
    """Compare a company's latest ratios with the peer group (optionally excluding the company itself)."""
    if exclude:
        pr = pr[pr.Ticker != exclude]
    yr = year if year in set(pr.Year) else int(pr.Year.max())
    cur = pr[pr.Year == yr]
    hist = pr[pr.Year.between(yr - 4, yr)]
    rows = []
    for k in BENCH:
        v = company_last.get(k, np.nan)
        vals = cur[k].dropna()
        if not len(vals):
            continue
        pct = (vals < v).mean() * 100 if np.isfinite(v) else np.nan
        better = pct if HIGHER_IS_BETTER[k] else (100 - pct if np.isfinite(pct) else np.nan)
        rows.append({"Ratio": k, "Company": v, f"Peer median {yr}": vals.median(), "Peer min": vals.min(), "Peer max": vals.max(),
                     "Peer 5-yr median": hist[k].median(), "Better than % of peers": better})
    return pd.DataFrame(rows), yr
