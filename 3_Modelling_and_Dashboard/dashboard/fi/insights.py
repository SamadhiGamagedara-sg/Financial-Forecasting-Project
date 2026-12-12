"""Rule-based, evidence-linked insights and recommendations.

Every statement is generated from a computed number shown alongside it, so the narrative can be audited.
Recommendations are management considerations, not investment advice.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .analysis import altman_zone, fmt_ratio


def _f(x, pct=False, d=1):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x*100:.{d}f}%" if pct else f"{x:,.{d}f}"


def _pp(x):
    return f"{x*100:+.1f} pp" if np.isfinite(x) else "—"


def build(r: pd.DataFrame, m: int, unit: str, period_name: str, fc: Optional[dict], macro: pd.DataFrame,
          bench: Optional[pd.DataFrame], cs: Optional[dict], macro_year_last: Optional[int]) -> Dict[str, List[dict]]:
    """Return {'findings': [...], 'risks': [...], 'recs': [...]} — each item has title, detail, tone, area."""
    F, R, REC = [], [], []
    rr = r.dropna(subset=["Revenue (annualised)"])
    if rr.empty:
        return {"findings": F, "risks": R, "recs": REC}
    last = rr.iloc[-1]; lp = rr.index[-1]
    prev = rr.iloc[-1 - m] if len(rr) > m else None
    g = last.get("Revenue growth YoY", np.nan)

    # ---------------- performance
    if np.isfinite(g):
        hist_g = rr["Revenue growth YoY"].dropna()
        worst = hist_g.idxmin() if len(hist_g) > 3 else None
        tone = "good" if g > 0.05 else ("bad" if g < -0.05 else "neutral")
        extra = ""
        if len(hist_g) > 3 and g == hist_g.min():
            extra = " This is the weakest growth on record in the data."
        elif len(hist_g) > 3 and g == hist_g.max():
            extra = " This is the strongest growth on record in the data."
        F.append(dict(area="Performance", tone=tone, title=f"Revenue {'grew' if g >= 0 else 'fell'} {abs(g)*100:.1f}% year on year",
                      detail=f"Annualised revenue for {period_name} is {_f(last['Revenue (annualised)'], d=0)}{unit}.{extra}"))
    if len(rr) >= 3 * m + 1:
        base = rr["Revenue (annualised)"].iloc[-1 - 3 * m]
        if base > 0 and last["Revenue (annualised)"] > 0:
            cagr = (last["Revenue (annualised)"] / base) ** (1 / 3) - 1
            F.append(dict(area="Performance", tone="neutral", title=f"Three-year revenue CAGR: {cagr*100:.1f}%",
                          detail="Compound annual growth over the last three years smooths out single-year swings."))
    gm = last.get("Gross margin", np.nan)
    if prev is not None and np.isfinite(gm) and np.isfinite(prev.get("Gross margin", np.nan)):
        d = gm - prev["Gross margin"]
        avg5 = rr["Gross margin"].iloc[-5 * m:].mean()
        tone = "good" if d > 0.005 else ("bad" if d < -0.005 else "neutral")
        F.append(dict(area="Profitability", tone=tone, title=f"Gross margin {gm*100:.1f}% ({_pp(d)} vs a year earlier)",
                      detail=f"Five-year average: {avg5*100:.1f}%. Gross margin reflects pricing power and the cost of goods, including import costs."))
        if d < -0.02:
            REC.append(dict(priority="High", area="Profitability", title="Protect gross margin",
                            detail=f"Gross margin fell {abs(d)*100:.1f} pp in a year. Review price pass-through, product mix and supplier or FX hedging terms.",
                            kpi="Gross margin back to its five-year average of " + f"{avg5*100:.1f}%"))
    nm = last.get("Net margin", np.nan)
    if np.isfinite(nm):
        if nm < 0:
            R.append(dict(area="Profitability", tone="bad", title=f"Loss-making: net margin {nm*100:.1f}%",
                          detail="The business lost money over the latest twelve months."))
        else:
            F.append(dict(area="Profitability", tone="good" if nm > 0.05 else "neutral", title=f"Net margin {nm*100:.1f}%",
                          detail=f"ROE {fmt_ratio('ROE', last.get('ROE'))}; ROA {fmt_ratio('ROA', last.get('ROA'))} (annualised)."))

    # ---------------- financial health
    cr = last.get("Current ratio", np.nan)
    if np.isfinite(cr):
        if cr < 1.0:
            R.append(dict(area="Liquidity", tone="bad", title=f"Current ratio {cr:.2f}×: short-term obligations exceed current assets",
                          detail="The company relies on rolling over short-term funding or on operating cash inflows to meet obligations."))
            REC.append(dict(priority="High", area="Liquidity", title="Strengthen short-term liquidity",
                            detail="Secure committed credit lines, lengthen supplier terms and convert slow inventory to cash.", kpi="Current ratio ≥ 1.2×"))
        elif cr < 1.2:
            R.append(dict(area="Liquidity", tone="warn", title=f"Thin liquidity buffer: current ratio {cr:.2f}×",
                          detail="There is little headroom if receivables are collected late or inventory moves slowly."))
        else:
            F.append(dict(area="Liquidity", tone="good", title=f"Liquidity adequate: current ratio {cr:.2f}×",
                          detail=f"Quick ratio {fmt_ratio('Quick ratio', last.get('Quick ratio'))}."))
    ic = last.get("Interest coverage", np.nan)
    if np.isfinite(ic):
        if ic < 1.5:
            R.append(dict(area="Solvency", tone="bad", title=f"Interest coverage only {ic:.1f}×",
                          detail="Operating profit barely covers finance costs, so a further rise in rates or a fall in profit would leave interest uncovered."))
        elif ic < 3:
            R.append(dict(area="Solvency", tone="warn", title=f"Interest coverage {ic:.1f}×: moderate", detail="Below the 3× level lenders usually look for."))
        else:
            F.append(dict(area="Solvency", tone="good", title=f"Comfortable interest coverage: {ic:.1f}×", detail="Operating profit covers finance costs several times."))
    de = last.get("Debt to equity", np.nan)
    if np.isfinite(de) and de > 2:
        R.append(dict(area="Solvency", tone="bad" if de > 3 else "warn", title=f"High leverage: debt-to-equity {de:.2f}×",
                      detail="High leverage magnifies the impact of a downturn on equity holders."))
    z = last.get("Altman Z''", np.nan)
    if np.isfinite(z):
        zone, tone = altman_zone(z)
        (R if tone in ("bad", "warn") else F).append(dict(area="Solvency", tone=tone, title=f"Altman Z'' = {z:.2f} ({zone})",
                     detail="Altman's emerging-market / non-manufacturing model on book values: above 2.6 is the safe zone; below 1.1 is distress. Retained earnings are proxied by equity minus stated capital when they are not supplied."))
    if prev is not None:
        for k, lim in [("Inventory days", 15), ("Receivable days", 10)]:
            a, b = last.get(k, np.nan), prev.get(k, np.nan)
            if np.isfinite(a) and np.isfinite(b) and a - b > lim:
                R.append(dict(area="Efficiency", tone="warn", title=f"{k} up {a-b:.0f} days to {a:.0f}",
                              detail="More cash is tied up in working capital than a year ago."))
                REC.append(dict(priority="Medium", area="Efficiency", title=f"Release cash from {'inventory' if 'Inventory' in k else 'receivables'}",
                                detail=f"{k} increased from {b:.0f} to {a:.0f}. Returning to last year's level would free about "
                                       f"{_f((a-b)/365*(last['Revenue (annualised)']), d=0)}{unit} of cash (rough estimate on the revenue base).",
                                kpi=f"{k} ≤ {b:.0f}"))

    # ---------------- operating leverage
    if cs and cs.get("valid"):
        mos = cs["margin_of_safety"]; dol = cs["DOL"]
        tone = "bad" if mos < 0.1 else ("warn" if mos < 0.25 else "good")
        (R if tone != "good" else F).append(dict(area="Risk", tone=tone, title=f"Break-even revenue ≈ {_f(cs['breakeven'], d=0)}{unit} a year (margin of safety {mos*100:.0f}%)",
                     detail=f"Estimated fixed operating costs ≈ {_f(cs['F'], d=0)}{unit} and variable costs ≈ {cs['v']*100:.0f}% of revenue (fit R² = {cs['r2']:.2f}, n = {cs['n']}). "
                            + (f"Degree of operating leverage ≈ {dol:.1f}: a 1% change in revenue moves operating profit by about {dol:.1f}%." if np.isfinite(dol) else "")))
        if np.isfinite(dol) and dol > 3:
            REC.append(dict(priority="Medium", area="Risk", title="Plan for revenue volatility",
                            detail=f"With operating leverage of about {dol:.1f}×, profit swings are amplified. Use the Scenarios page to size the downside and convert fixed costs to variable where possible.",
                            kpi="Margin of safety above 25%"))

    # ---------------- forecast
    if fc:
        if np.isfinite(fc.get("lo", np.nan)):
            rng_txt = f"80% range {_f(fc['lo'], d=0)}–{_f(fc['hi'], d=0)}{unit}. "
        elif fc.get("first") is not None:
            f0 = fc["first"]; rng_txt = f"Next period alone: {_f(f0['Forecast'], d=0)}{unit} (80% range {_f(f0['Low 80%'], d=0)}–{_f(f0['High 80%'], d=0)}). "
        else:
            rng_txt = ""
        cmp_txt = "vs the last 12 months" if fc["unit"] == "12 months" else "vs the latest comparable period"
        F.append(dict(area="Outlook", tone="good" if fc["chg"] > 0.02 else ("bad" if fc["chg"] < -0.02 else "neutral"),
                      title=f"Next {fc['unit']}: revenue forecast {_f(fc['point'], d=0)}{unit} ({fc['chg']*100:+.1f}% {cmp_txt})",
                      detail=rng_txt + f"The {fc['model']} model was selected by backtest (WAPE {fc['wape']:.1f}%)."))
        if fc["chg"] < -0.05:
            REC.append(dict(priority="High", area="Outlook", title="Prepare a contingency plan for lower revenue",
                            detail="The best-backtested model expects revenue to fall. Review cost flexibility, inventory orders and funding needs against the lower end of the range.",
                            kpi="Monthly revenue against the forecast range"))
        lo_, hi_ = (fc["lo"], fc["hi"]) if np.isfinite(fc.get("lo", np.nan)) else ((fc["first"]["Low 80%"], fc["first"]["High 80%"]) if fc.get("first") is not None else (np.nan, np.nan))
        if np.isfinite(lo_) and lo_ > 0 and hi_ / lo_ > 1.6:
            R.append(dict(area="Outlook", tone="warn", title="Forecast uncertainty is high",
                          detail="The 80% range is wide because past forecast errors were large, which is typical after structural breaks. Treat point forecasts as indicative."))

    # ---------------- macro
    if macro is not None and len(macro) >= 4 and macro_year_last is not None and macro_year_last in macro.index:
        ml = macro.loc[macro_year_last]
        prev5 = macro.loc[macro_year_last - 5: macro_year_last - 1] if macro_year_last - 1 in macro.index else None
        if prev5 is not None and len(prev5):
            lr, lr_peak = ml.Lending_Rate, macro.loc[macro_year_last - 5: macro_year_last].Lending_Rate.max()
            if lr < lr_peak - 3:
                F.append(dict(area="Macro", tone="good", title=f"Interest rates have eased: lending rate {lr:.1f}% vs a recent peak of {lr_peak:.1f}%",
                              detail="Lower rates reduce finance costs on floating-rate debt and support vehicle-finance demand."))
                if np.isfinite(ic) and ic < 3:
                    REC.append(dict(priority="High", area="Funding", title="Reprice or refinance borrowings",
                                    detail=f"Interest coverage is {ic:.1f}× while the lending rate has fallen from {lr_peak:.1f}% to {lr:.1f}%. Refinancing high-cost debt raises coverage directly.",
                                    kpi="Interest coverage ≥ 3×"))
            fx3 = macro.Exchange_Rate.get(macro_year_last - 3, np.nan)
            if np.isfinite(fx3):
                dep = ml.Exchange_Rate / fx3 - 1
                if dep > 0.15:
                    R.append(dict(area="Macro", tone="warn", title=f"The rupee has depreciated {dep*100:.0f}% against the USD over three years",
                                  detail="Import-dependent businesses face higher landed costs. Check how much of that has been passed through to prices."))
        if ml.get("Quality_note", ""):
            R.append(dict(area="Data", tone="neutral", title=f"Macro data note for {macro_year_last}", detail=f"Integrated macro series: {ml.Quality_note}. Update it on the Market & peers page."))

    # ---------------- peers
    if bench is not None and len(bench):
        b = bench.set_index("Ratio")
        med = [c for c in bench.columns if c.startswith("Peer median")][0]
        for k in ["Net margin", "EBIT margin", "Debt to equity"]:
            if k in b.index and np.isfinite(b.loc[k, "Company"]) and np.isfinite(b.loc[k, med]):
                v, pm = b.loc[k, "Company"], b.loc[k, med]
                better = (v > pm) if k != "Debt to equity" else (v < pm)
                F.append(dict(area="Peers", tone="good" if better else "warn",
                              title=f"{k}: {fmt_ratio(k, v)} vs peer median {fmt_ratio(k, pm)}",
                              detail=f"Better than {b.loc[k, 'Better than % of peers']:.0f}% of the listed motor-sector peers."))

    if not REC:
        REC.append(dict(priority="Low", area="Strategy", title="Maintain discipline and monitor the leading indicators",
                        detail="No ratio breaches a warning threshold. Keep monitoring margins, working-capital days and the macro environment against the forecast range.",
                        kpi="Quarterly review of the health score"))
    order = {"High": 0, "Medium": 1, "Low": 2}
    REC.sort(key=lambda x: order[x["priority"]])
    return {"findings": F, "risks": R, "recs": REC}
