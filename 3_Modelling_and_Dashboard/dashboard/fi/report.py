"""Exports: Excel workbook with every table, and a printable board report (PDF, HTML fallback)."""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .analysis import fmt_ratio
from .schema import label


def excel(bundle: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Item": ["Company", "Frequency", "Unit", "Periods", "Generated"],
                      "Value": [bundle["company"], bundle["freq"], bundle["unit"] or "as uploaded",
                                f"{bundle['data'].index[0]} – {bundle['data'].index[-1]}", dt.datetime.now().strftime("%Y-%m-%d %H:%M")]}
                     ).to_excel(xw, sheet_name="Summary", index=False)
        st_ = bundle["data"].copy(); st_.index = st_.index.astype(str); st_.columns = [label(c) for c in st_.columns]
        st_.T.to_excel(xw, sheet_name="Statements")
        r = bundle["ratios"].copy(); r.index = r.index.astype(str); r.T.to_excel(xw, sheet_name="Ratios")
        bundle["score_table"].drop(columns=["Value"], errors="ignore").to_excel(xw, sheet_name="Health score", index=False)
        for name, fc in (bundle.get("forecasts") or {}).items():
            fc["table"].to_excel(xw, sheet_name=f"Forecast {name}"[:31], index=False)
            fc["leaderboard"].to_excel(xw, sheet_name=f"Backtest {name}"[:31], index=False)
        ins = []
        for kind in ("findings", "risks", "recs"):
            for it in bundle["insights"][kind]:
                ins.append({"Type": {"findings": "Finding", "risks": "Risk", "recs": "Recommendation"}[kind], "Area": it.get("area"),
                            "Priority": it.get("priority", ""), "Title": it["title"], "Detail": it.get("detail", ""), "Target KPI": it.get("kpi", "")})
        pd.DataFrame(ins).to_excel(xw, sheet_name="Insights", index=False)
        if bundle.get("bench") is not None:
            bundle["bench"].to_excel(xw, sheet_name="Peer benchmark", index=False)
    return buf.getvalue()


def _png(fig) -> str:
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=170, bbox_inches="tight"); b.seek(0)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(b.read()).decode()


def _charts(bundle: dict) -> Dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#E7EAF0", "axes.edgecolor": "#C9CFDA", "axes.titleweight": "bold", "axes.titlelocation": "left"})
    from matplotlib.ticker import FuncFormatter
    def lab(p):
        fs = p.freqstr.upper()
        return f"FY{p.year}" if fs.startswith(("Y", "A")) else str(p)
    def compact(v, _):
        a = abs(v)
        for div, s_ in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if a >= div:
                return f"{v/div:,.1f}{s_}"
        return f"{v:,.0f}"
    out = {}
    d = bundle["data"]; x = [lab(p) for p in d.index]
    fc = (bundle.get("forecasts") or {}).get("Revenue")
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.plot(x, d["revenue"], color="#2F5BD3", lw=1.8, label="Revenue")
    if fc is not None:
        t = fc["table"]; xf = [x[-1]] + t["Period"].astype(str).tolist()
        ax.fill_between(xf[1:], t["Low 95%"], t["High 95%"], color="#2F5BD3", alpha=0.10, lw=0)
        ax.fill_between(xf[1:], t["Low 80%"], t["High 80%"], color="#2F5BD3", alpha=0.22, lw=0)
        ax.plot(xf, [d["revenue"].iloc[-1]] + t["Forecast"].tolist(), color="#2F5BD3", ls="--", lw=1.6, label="Forecast")
    step = max(1, (len(x) + (len(fc["table"]) if fc is not None else 0)) // 8)
    ax.set_xticks(range(0, len(x) + (len(fc["table"]) if fc is not None else 0), step)); ax.yaxis.set_major_formatter(FuncFormatter(compact))
    ax.tick_params(axis="x", rotation=0, labelsize=7.5); ax.set_title("Revenue and forecast (80% / 95% ranges)"); ax.legend(frameon=False, fontsize=8)
    out["rev"] = _png(fig)
    r = bundle["ratios"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for k, c in [("Gross margin", "#2F5BD3"), ("EBIT margin", "#1E9E6A"), ("Net margin", "#D9822B")]:
        if k in r and r[k].notna().any():
            ax.plot([lab(p) for p in r.index], r[k] * 100, color=c, lw=1.6, label=k)
    ax.axhline(0, color="#888", lw=0.7); ax.set_xticks(range(0, len(r), max(1, len(r) // 8))); ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title("Margins (%)"); ax.legend(frameon=False, fontsize=8, ncol=3)
    out["margins"] = _png(fig)
    return out


try:
    import weasyprint  # noqa: F401
    PDF_OK = True
except Exception:
    PDF_OK = False
REPORT_MIME = "application/pdf" if PDF_OK else "text/html"
REPORT_EXT = "pdf" if PDF_OK else "html"


def board_report(bundle: dict) -> tuple[bytes, str]:
    """Returns (bytes, mime). PDF via WeasyPrint when available, otherwise printable HTML."""
    e = html.escape
    ch = _charts(bundle)
    last = bundle["ratios"].iloc[-1]
    kp = [("Revenue (annualised)", f"{last['Revenue (annualised)']:,.0f}"), ("Revenue growth", fmt_ratio("Revenue growth YoY", last.get("Revenue growth YoY"))),
          ("Net margin", fmt_ratio("Net margin", last.get("Net margin"))), ("ROE", fmt_ratio("ROE", last.get("ROE"))),
          ("Current ratio", fmt_ratio("Current ratio", last.get("Current ratio"))), ("Interest coverage", fmt_ratio("Interest coverage", last.get("Interest coverage")))]
    def lst(items, rec=False):
        return "".join(f"<li><b>{(e(i['priority']) + ' · ') if rec else ''}{e(i['title'])}</b><br><span>{e(i.get('detail',''))}</span>"
                       + (f"<br><i>Target: {e(i['kpi'])}</i>" if i.get("kpi") else "") + "</li>" for i in items) or "<li>None.</li>"
    fc_rows = ""
    for name, fc in (bundle.get("forecasts") or {}).items():
        for _, row in fc["table"].iterrows():
            fc_rows += f"<tr><td>{e(name)}</td><td>{e(str(row['Period']))}</td><td>{row['Forecast']:,.0f}</td><td>{row['Low 80%']:,.0f} – {row['High 80%']:,.0f}</td><td>{e(fc['model'])}</td></tr>"
    sc = bundle["score"]
    doc = f"""<html><head><meta charset='utf-8'><style>
    @page {{ size: A4; margin: 16mm 15mm; @bottom-right {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; }} }}
    body {{ font-family: Inter, 'DejaVu Sans', sans-serif; color: #172033; font-size: 9.6pt; line-height: 1.45; }}
    h1 {{ font-size: 19pt; margin: 0; }} h2 {{ font-size: 12pt; margin: 16px 0 6px; color: #2F5BD3; border-bottom: 1px solid #E3E7EF; padding-bottom: 3px; }}
    .sub {{ color: #66708A; margin: 2px 0 12px; }} .k {{ display: inline-block; width: 31%; margin: 0 1% 8px 0; border: 1px solid #E3E7EF; border-radius: 6px; padding: 6px 8px; }}
    .k b {{ display:block; font-size: 13pt; }} .k span {{ color: #66708A; font-size: 8.5pt; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt; }} th {{ background: #172033; color: white; text-align: left; padding: 4px 6px; }}
    td {{ border-bottom: 1px solid #E8EBF1; padding: 3px 6px; }} li {{ margin-bottom: 6px; }} li span {{ color: #4A5368; }}
    img {{ width: 100%; }} .note {{ color: #7A8399; font-size: 8pt; }}
    </style></head><body>
    <h1>{e(bundle['company'])} — financial review</h1>
    <div class='sub'>{e(bundle['freq'])} data, {e(str(bundle['data'].index[0]))} – {e(str(bundle['data'].index[-1]))} · amounts in {e(bundle['unit'] or 'reported units')} · generated {dt.date.today():%d %b %Y}</div>
    <h2>Financial health score: {sc:.0f} / 100 ({e(bundle['grade'])})</h2>
    {''.join(f"<div class='k'><span>{e(a)}</span><b>{e(b)}</b></div>" for a, b in kp)}
    <h2>Key findings</h2><ul>{lst(bundle['insights']['findings'][:8])}</ul>
    <h2>Risks to watch</h2><ul>{lst(bundle['insights']['risks'][:8])}</ul>
    <h2>Recommendations</h2><ul>{lst(bundle['insights']['recs'], True)}</ul>
    <h2>Performance</h2><img src='data:image/png;base64,{ch['rev']}'/><img src='data:image/png;base64,{ch['margins']}'/>
    <h2>Forecasts</h2><table><tr><th>Metric</th><th>Period</th><th>Forecast</th><th>80% range</th><th>Model (backtest-selected)</th></tr>{fc_rows or '<tr><td colspan=5>Not computed.</td></tr>'}</table>
    <p class='note'>Forecasts come from the model with the lowest rolling-origin backtest error among naive, seasonal, exponential-smoothing, ARIMA, Theta and combination methods. Ranges are empirical quantiles of past forecast errors. Insights are generated from the figures shown and are management considerations, not investment advice.</p>
    </body></html>"""
    try:
        from weasyprint import HTML
        return HTML(string=doc).write_pdf(), "application/pdf"
    except Exception:
        return doc.encode("utf-8"), "text/html"


def template_xlsx() -> bytes:
    from .schema import FIELDS
    buf = io.BytesIO()
    cols = ["Period"] + [v["label"] for v in FIELDS.values()]
    ex = pd.DataFrame([["FY2023"] + [None] * (len(cols) - 1), ["FY2024"] + [None] * (len(cols) - 1)], columns=cols)
    guide = pd.DataFrame([{"Column": v["label"], "Statement": v["stmt"], "Type": "flow (period total)" if v["kind"] == "flow" else "stock (period end)",
                           "Also recognised as": ", ".join(v["syn"][:5])} for v in FIELDS.values()])
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        ex.to_excel(xw, sheet_name="Data", index=False)
        guide.to_excel(xw, sheet_name="Field guide", index=False)
        pd.DataFrame({"How to use": [
            "One row per period. Periods can be written as 2024, FY2024, 2023/24, 2024Q1, Q1 2024, 2024-03 or Mar 2024.",
            "Only Revenue is required. Each additional item unlocks more analysis (margins, liquidity, solvency, efficiency).",
            "Enter flows (income statement, cash flow) as totals for the period, and balance-sheet items as period-end values.",
            "A wide layout also works: line items in rows and periods in columns, as in a five-year summary.",
            "Use one consistent unit (for example LKR '000) and state it in the app."]}).to_excel(xw, sheet_name="Read me", index=False)
    return buf.getvalue()
