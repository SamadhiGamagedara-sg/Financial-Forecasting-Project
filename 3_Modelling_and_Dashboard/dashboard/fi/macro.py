"""Integrated Sri Lanka macro data, alignment to company periods, and the macro-sensitivity (scenario) model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
MACRO_COLS = {"Inflation_Rate": "Inflation (%)", "GDP_Growth": "Real GDP growth (%)",
              "Lending_Rate": "Lending rate (%)", "Exchange_Rate": "LKR per USD"}


def load_macro(override: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    m = pd.read_csv(DATA / "macro_sri_lanka_annual.csv").set_index("Year")
    if override is not None and not override.empty:
        o = override.copy()
        o.columns = [str(c).strip() for c in o.columns]
        if "Year" in o:
            o = o.set_index("Year")
        o.index = o.index.astype(int)
        for c in MACRO_COLS:
            if c in o:
                m.loc[o.index, c] = pd.to_numeric(o[c], errors="coerce")
        m.loc[o.index.intersection(m.index), "Quality_note"] = "user-supplied"
        m = m.sort_index()
    m["Quality_note"] = m["Quality_note"].fillna("")
    return m


def macro_year(p: pd.Period, fye_month: int) -> int:
    """Calendar year that contains most of the months of a period.

    For annual data labelled by fiscal-year end: a year ending in March 2024 covers Apr 2023–Mar 2024 → 2023.
    """
    if p.freqstr.startswith("Y") or p.freqstr.startswith("A"):
        return p.year - 1 if fye_month <= 6 else p.year
    return p.year


def align(index: pd.Index, fye_month: int, macro: pd.DataFrame) -> pd.DataFrame:
    yrs = [macro_year(p, fye_month) for p in index]
    out = macro.reindex(yrs)[list(MACRO_COLS)]
    out.index = index
    return out


# ----------------------------------------------------------------------------------------- sensitivity model
@dataclass
class Sensitivity:
    coef: Dict[str, float]
    se: Dict[str, float]
    r2: float
    n: int
    source: str


def sector_sensitivity(macro: pd.DataFrame) -> Sensitivity:
    """Pooled panel regression of annual revenue log-growth on macro conditions for the five listed motor-sector firms.

    g_it = a + b1·GDP_t + b2·ΔLendingRate_t + b3·ΔlogFX_t + e_it   (standard errors clustered by year)
    """
    import statsmodels.api as sm
    p = pd.read_csv(DATA / "peers_motor_sector_annual.csv")
    p = p.merge(macro[list(MACRO_COLS)], left_on="Year", right_index=True, how="left").sort_values(["Company_Ticker", "Year"])
    p["g"] = p.groupby("Company_Ticker").revenue.transform(lambda s: np.log(s).diff())
    p["dL"] = p.groupby("Company_Ticker").Lending_Rate.diff()
    p["dFX"] = p.groupby("Company_Ticker").Exchange_Rate.transform(lambda s: np.log(s).diff())
    z = p.dropna(subset=["g", "GDP_Growth", "dL", "dFX"])
    X = sm.add_constant(z[["GDP_Growth", "dL", "dFX"]])
    r = sm.OLS(z.g, X).fit(cov_type="cluster", cov_kwds={"groups": z.Year})
    return Sensitivity({"GDP_Growth": r.params["GDP_Growth"], "dL": r.params["dL"], "dFX": r.params["dFX"]},
                       {"GDP_Growth": r.bse["GDP_Growth"], "dL": r.bse["dL"], "dFX": r.bse["dFX"]},
                       float(r.rsquared), int(len(z)), "Five listed Sri Lankan motor-sector companies, annual 2002–2025 (pooled OLS, year-clustered s.e.)")


def company_sensitivity(rev_annual: pd.Series, macro: pd.DataFrame, fye_month: int) -> Optional[Sensitivity]:
    import statsmodels.api as sm
    if len(rev_annual.dropna()) < 12 or (rev_annual <= 0).any():
        return None
    mm = align(rev_annual.index, fye_month, macro)
    df = pd.DataFrame({"g": np.log(rev_annual).diff(), "GDP_Growth": mm.GDP_Growth, "dL": mm.Lending_Rate.diff(),
                       "dFX": np.log(mm.Exchange_Rate).diff()}).dropna()
    if len(df) < 10:
        return None
    r = sm.OLS(df.g, sm.add_constant(df[["GDP_Growth", "dL", "dFX"]])).fit(cov_type="HC1")
    return Sensitivity({k: r.params[k] for k in ["GDP_Growth", "dL", "dFX"]}, {k: r.bse[k] for k in ["GDP_Growth", "dL", "dFX"]},
                       float(r.rsquared), int(len(df)), "This company's own annual history (OLS, robust s.e.)")


SCENARIOS = {
    "Baseline": dict(gdp=0.0, rate=0.0, fx=0.0, text="Macro conditions stay at their latest observed levels."),
    "Upside": dict(gdp=2.0, rate=-2.0, fx=5.0, text="GDP growth +2 pp, lending rate −2 pp, rupee 5 % stronger."),
    "Downside": dict(gdp=-3.0, rate=4.0, fx=-15.0, text="GDP growth −3 pp, lending rate +4 pp, rupee 15 % weaker."),
    "Severe stress (2022-type)": dict(gdp=-8.0, rate=10.0, fx=-40.0, text="A repeat of 2022: GDP −8 pp, lending rate +10 pp, rupee 40 % weaker."),
}


def growth_shock(sens: Sensitivity, gdp_pp: float, rate_pp: float, fx_pct: float) -> float:
    """Change in annual revenue log-growth implied by macro deviations from baseline.

    fx_pct > 0 means the rupee strengthens, i.e. Δlog(LKR/USD) = log(1 / (1 + fx_pct/100)).
    """
    dfx = np.log(1 / (1 + fx_pct / 100)) if fx_pct > -100 else 0.0
    return sens.coef["GDP_Growth"] * gdp_pp + sens.coef["dL"] * rate_pp + sens.coef["dFX"] * dfx
