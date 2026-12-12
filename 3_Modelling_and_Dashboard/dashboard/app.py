"""Forecast Intelligence — financial review and forecasting workspace for companies.

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from fi import analysis as A                      # noqa: E402
from fi import forecast as FC                     # noqa: E402
from fi import ingest as IN                       # noqa: E402
from fi import insights as INS                    # noqa: E402
from fi import macro as MA                        # noqa: E402
from fi import peers as PE                        # noqa: E402
from fi import report as RP                       # noqa: E402
from fi import research as RS                     # noqa: E402
from fi import sector_pages as SP                 # noqa: E402
from fi import ui                                 # noqa: E402
from fi.schema import FIELDS, FREQS, RECOMMENDED, label   # noqa: E402

st.set_page_config(page_title="Forecast Intelligence", page_icon=str(APP_DIR / "assets" / "icon.svg"), layout="wide", initial_sidebar_state="expanded")
ui.inject()
st.logo(str(APP_DIR / "assets" / "logo.svg"), size="large", icon_image=str(APP_DIR / "assets" / "icon.svg"))
ss = st.session_state
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
SAMPLES = {"DIMO PLC — annual (25 years)": ("sample_DIMO_annual.xlsx", "Annual"),
           "DIMO PLC — quarterly (100 quarters)": ("sample_DIMO_quarterly.csv", "Quarterly")}
ss.setdefault("upload_cfg", dict(company="", unit="LKR '000", freq="Annual", fye=3, horizon=3, peers=True))
ss.setdefault("workspaces", {})        # key -> dict(data, derived, checks, cfg); listed companies are created on demand
ss.setdefault("listed_freq", "Quarterly")      # persistent (non-widget) state survives page changes
ss.setdefault("entity_sel", "listed|DIMO.N0000")
ss.setdefault("data", None)
ss.setdefault("cfg", None)
ss.setdefault("pending", None)
ss.setdefault("macro_override", None)


# ======================================================================================== helpers
def money(v, d=1) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    a = abs(v)
    for div, s in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{v/div:,.{d}f}{s}"
    return f"{v:,.0f}"


def plabel(p: pd.Period) -> str:
    """Label from the period's own frequency, so labels can never collide."""
    fs = p.freqstr.upper()
    if fs.startswith("Y") or fs.startswith("A"):
        return f"FY{p.year}"
    return str(p)


def unit_sfx() -> str:
    return f" {ss.cfg['unit']}" if ss.cfg.get("unit") else ""


def hlabel(h: int) -> str:
    u = FREQS[ss.cfg["freq"]].unit
    return f"{h} {u}{'s' if h != 1 else ''}"


@st.cache_data(show_spinner=False)
def cached_core(values: tuple, m: int, Hmax: int):
    s = pd.Series(values, dtype=float)
    return FC.run_backtest(s, m, Hmax)


def forecast_for(key: str, H: int):
    d = ss.data
    s = d[key].dropna() if key in d else pd.Series(dtype=float)
    fq = FREQS[ss.cfg["freq"]]
    if len(s) < 3:
        return None
    # require a contiguous recent block of observations
    s = s.loc[s.index[s.index >= s.index[-1] - (len(s) - 1)]]
    core = cached_core(tuple(s.to_numpy()), fq.m, fq.max_h)
    res = FC.select(core, H)
    res.notes = [re.sub(r"\[\[(\d+)\]\]", lambda mm: plabel(s.index[int(mm.group(1))]), n) for n in res.notes]
    idx = FC.future_index(s.index[-1], H)
    table = pd.DataFrame({"Period": [plabel(p) for p in idx], "Forecast": res.point, "Low 80%": res.lo80, "High 80%": res.hi80,
                          "Low 95%": res.lo95, "High 95%": res.hi95})
    return dict(res=res, idx=idx, table=table, series=s, model=res.selected, leaderboard=res.leaderboard)


@st.cache_data(show_spinner=False)
def cached_peer_ratios():
    return PE.peer_ratios()


@st.cache_data(show_spinner=False)
def cached_sector_sens(macro_json: str):
    return MA.sector_sensitivity(pd.read_json(io.StringIO(macro_json)))


def macro_df() -> pd.DataFrame:
    return MA.load_macro(ss.macro_override)


def build_bundle(with_forecast=True) -> dict:
    """Everything the pages need, computed from the confirmed data."""
    d = ss.data; fq = FREQS[ss.cfg["freq"]]
    r = A.ratios(d, fq.m)
    rr = r.dropna(subset=["Revenue (annualised)"])
    last = rr.iloc[-1] if len(rr) else r.iloc[-1]
    score, st_ = A.health_score(last)
    grade, gtone = A.grade(score)
    cs = A.cost_structure(d, fq.m)
    mac = macro_df()
    my = MA.macro_year(d.index[-1], ss.cfg["fye"])
    bench, byear = (None, None)
    if ss.cfg["peers"]:
        try:
            bench, byear = PE.benchmark(last, my, cached_peer_ratios(), exclude=ss.cfg.get("ticker"))
        except Exception:
            bench = None
    fcs = {}
    fc_head = None
    if with_forecast:
        f = forecast_for("revenue", ss.cfg["horizon"])
        if f is not None:
            fcs["Revenue"] = f
            lastv = f["series"].iloc[-1]
            row0 = f["table"].iloc[0]
            lb = f["leaderboard"]
            w = float(lb.loc[lb.Model == f["model"], "Backtest WAPE %"].iloc[0]) if len(lb) else np.nan
            tb = f["table"]
            if fq.m > 1 and len(tb) >= fq.m and len(f["series"]) >= fq.m:
                # sub-annual: compare the next 12 months with the last 12 months (removes seasonality from the comparison)
                nxt, prv = tb.Forecast.iloc[:fq.m].sum(), f["series"].iloc[-fq.m:].sum()
                fc_head = dict(point=nxt, lo=np.nan, hi=np.nan, chg=nxt / prv - 1 if prv else np.nan, model=f["model"], wape=w,
                               unit="12 months", first=row0)
            else:
                ref = f["series"].iloc[-fq.m] if (fq.m > 1 and len(f["series"]) >= fq.m) else lastv
                fc_head = dict(point=row0["Forecast"], lo=row0["Low 80%"], hi=row0["High 80%"], chg=row0["Forecast"] / ref - 1 if ref else np.nan,
                               model=f["model"], wape=w, unit=fq.unit)
    ins = INS.build(r, fq.m, unit_sfx(), plabel(rr.index[-1]) if len(rr) else "", fc_head, mac, bench, cs, my)
    return dict(company=ss.cfg["company"] or "Company", freq=ss.cfg["freq"], unit=ss.cfg["unit"], data=d, ratios=r, last=last,
                score=score, score_table=st_, grade=grade, gtone=gtone, cs=cs, macro=mac, macro_year=my, bench=bench, bench_year=byear,
                forecasts=fcs, insights=ins, fc_head=fc_head)


# ======================================================================================== onboarding
def merge_parsed(parts):
    data = None; maps = []; notes = []; unit = ""
    for p in parts:
        data = p.data if data is None else data.combine_first(p.data)
        maps.append(p.mapping.assign(File=p.source)); notes += [f"{p.source}: {n}" for n in p.notes]
        unit = unit or p.unit_hint
    return data.sort_index(), pd.concat(maps, ignore_index=True), notes, unit


def page_start():
    ui.page_title("Add your company", "Financial review & forecasting for your company",
                  "Upload financial statements or an annual report. You get the same full analysis as the listed companies: performance, financial health and risk, "
                  "peer benchmarks, Sri Lankan macro context, scenarios and forecasts, with model choice and ranges from backtesting on your own history.")
    left, right = st.columns([1, 1.25], gap="large")
    cfg = ss.upload_cfg
    with left:
        ui.section("1 · Company")
        cfg["company"] = st.text_input("Company name", value=cfg["company"], placeholder="e.g. Diesel & Motor Engineering PLC")
        cfg["unit"] = st.text_input("Currency and unit of the figures", value=cfg["unit"], help="Shown next to values, e.g. LKR '000 or LKR Mn.")
        ui.section("2 · Data and horizon")
        if "_force_freq" in ss:                      # frequency changed by a sample / PDF: sync the widget before it is drawn
            ss["freq_sel"] = ss.pop("_force_freq")
        fr = st.segmented_control("Data frequency", list(FREQS), default=cfg["freq"], key="freq_sel")
        cfg["freq"] = fr or cfg["freq"]
        fq = FREQS[cfg["freq"]]
        c1, c2 = st.columns(2)
        if cfg["freq"] == "Annual":
            cfg["fye"] = c1.selectbox("Financial year ends in", range(1, 13), index=cfg["fye"] - 1, format_func=lambda i: MONTH_NAMES[i - 1],
                                      help="Used to align each fiscal year with the right macro year (a year ending in March 2024 is mostly 2023).")
        cfg["horizon"] = int(c2.slider(f"Forecast horizon ({fq.unit}s)", 1, fq.max_h, min(max(cfg["horizon"], 1), fq.max_h)))
        cfg["peers"] = st.toggle("Benchmark against listed Sri Lankan motor-sector peers", value=cfg["peers"])
    with right:
        ui.section("3 · Upload statements")
        files = st.file_uploader("Drag and drop files here", type=["xlsx", "xls", "csv", "pdf"], accept_multiple_files=True,
                                 help="Excel/CSV: one row per period, or line items in rows and periods in columns. "
                                      "PDF: a text-based annual report (both years are read from the primary statements). Several files are merged.")
        c1, c2 = st.columns([1.3, 1], vertical_alignment="bottom")
        sample = c1.selectbox("Or try a sample", ["—"] + list(SAMPLES))
        c2.download_button("Download template", RP.template_xlsx(), "financial_statements_template.xlsx", width="stretch",
                           icon=":material/download:")
        go_parse = st.button("Read data", type="primary", width="stretch", disabled=not files and sample == "—")
        st.markdown("<div class='note'>Supported: .xlsx, .xls, .csv and text-based .pdf annual reports. Scanned PDFs need to be converted to Excel first. "
                    "Files are processed in this session only.</div>", unsafe_allow_html=True)
    if go_parse:
        try:
            parts = []
            if files:
                for f in files:
                    fr_use = "Annual" if f.name.lower().endswith(".pdf") else cfg["freq"]
                    parts.append(IN.parse_upload(f.name, f.getvalue(), fr_use))
                if any(f.name.lower().endswith(".pdf") for f in files) and cfg["freq"] != "Annual":
                    cfg["freq"] = "Annual"; ss["_force_freq"] = "Annual"
            else:
                fn, fr_s = SAMPLES[sample]
                cfg["freq"] = fr_s; ss["_force_freq"] = fr_s
                cfg["horizon"] = FREQS[fr_s].default_h
                if not cfg["company"]:
                    cfg["company"] = "Diesel & Motor Engineering PLC (sample)"
                cfg["fye"] = 12
                parts.append(IN.parse_upload(fn, (APP_DIR / "data" / "samples" / fn).read_bytes(), fr_s))
            data, mp, notes, unit = merge_parsed(parts)
            if unit and cfg["unit"] in ("", "LKR '000"):
                cfg["unit"] = "LKR '000" if unit == "thousands" else ("LKR Mn" if unit == "millions" else cfg["unit"])
            ss.pending = dict(data=data, mapping=mp, notes=notes, freq=cfg["freq"])
            st.rerun()
        except Exception as e:
            st.error(f"Could not read the data: {e}")
    if ss.pending is None:
        st.write("")
        feats = [("Financial review", "Margins, returns, liquidity, solvency and efficiency, with a 0–100 health score, the Altman Z'' and break-even analysis."),
                 ("Backtested forecasts", "Eight methods compete on your own history; the most accurate is used, with ranges taken from its real past errors."),
                 ("Macro scenarios", "Sri Lankan inflation, GDP, lending rate and exchange-rate data built in. Stress-test revenue and profit against shocks."),
                 ("Peers and reporting", "Benchmark against listed motor-sector companies; export a board-ready PDF report and a full Excel workbook.")]
        cols = st.columns(4)
        for c, (t, x) in zip(cols, feats):
            c.markdown(f"<div class='card' style='height:100%'><div style='font-weight:600;font-size:14px;margin-bottom:6px'>{t}</div><div class='note'>{x}</div></div>",
                       unsafe_allow_html=True)
    if ss.pending is not None:
        review_pending()


def review_pending():
    p = ss.pending
    data = p["data"]
    ui.section("4 · Review what was read", "edit any value before running the analysis")
    found = [k for k in FIELDS if k in data and data[k].notna().any()]
    missing_rec = [label(k) for k in RECOMMENDED if k not in found]
    c1, c2, c3 = st.columns(3)
    ui.kpi(c1, "Periods", f"{len(data)}", f"{plabel(data.index[0])} – {plabel(data.index[-1])}", "info")
    ui.kpi(c2, "Line items recognised", f"{len(found)} / {len(FIELDS)}", "", "info")
    ui.kpi(c3, "Revenue periods", f"{int(data['revenue'].notna().sum()) if 'revenue' in data else 0}", "required", "good" if "revenue" in data else "bad")
    if missing_rec:
        st.markdown(f"<div class='note' style='margin-top:8px'>Not found (optional, unlocks more analysis): {', '.join(missing_rec)}</div>", unsafe_allow_html=True)
    with st.expander("How the file was read"):
        for n in p["notes"]:
            st.markdown(f"- {n}")
        st.dataframe(p["mapping"], hide_index=True, width="stretch")
    view = data[found].copy()
    view.index = [plabel(i) for i in view.index]
    view = view.T; view.index = [label(k) for k in view.index]
    edited = st.data_editor(view, width="stretch", height=min(42 + 35 * len(view), 560), key="editor_pending",
                            column_config={c_: st.column_config.NumberColumn(format="%,.0f") for c_ in view.columns})
    n_rev = int(data["revenue"].notna().sum()) if "revenue" in data else 0
    ok = n_rev >= 2
    if not ok:
        st.warning("At least two periods of revenue are needed for the analysis.")
    elif n_rev < 3:
        st.info("Two periods are enough for the ratio analysis. Forecasting needs at least three; upload more annual reports or a multi-year summary to enable it.")
    if p.get("freq") and p["freq"] != ss.upload_cfg["freq"]:
        st.warning(f"The data was read as {p['freq']} but the frequency is now set to {ss.upload_cfg['freq']}. Click 'Read data' again to re-read it.")
        ok = False
    if st.button("Run analysis", type="primary", disabled=not ok):
        inv = {label(k): k for k in FIELDS}
        e = edited.T.apply(pd.to_numeric, errors="coerce"); e.columns = [inv.get(c, c) for c in e.columns]; e.index = data.index
        d, derived, checks = IN.complete(e)
        cfg = dict(ss.upload_cfg); cfg["kind"] = "upload"; cfg["company"] = cfg["company"] or "My company"
        key = f"upload|{cfg['company']}"
        ss.workspaces[key] = dict(data=d, derived=derived, checks=checks, cfg=cfg)
        ss.pending = None
        ss["entity_sel"] = key
        st.switch_page(PAGES["overview"])


# ======================================================================================== pages
def eyebrow(x: str) -> str:
    return f"{ss.cfg['company']} · {x}" if ss.cfg and ss.cfg.get("company") else x


def page_overview():
    with st.spinner("Analysing statements and backtesting forecast models…"):
        B = build_bundle()
    r, last, d = B["ratios"], B["last"], B["data"]
    fq = FREQS[B["freq"]]
    top_l, top_r = st.columns([3, 1.1])
    with top_l:
        ui.page_title("Overview", B["company"], f"{B['freq']} statements · {plabel(d.index[0])} – {plabel(d.index[-1])} · {B['unit'] or 'reported units'}"
                      + (" · ratios use trailing-twelve-month totals" if fq.m > 1 else ""))
    with top_r:
        st.write("")
        st.download_button("Board report", lambda: RP.board_report(B)[0], f"{B['company'][:40]}_financial_review.{RP.REPORT_EXT}", RP.REPORT_MIME,
                           width="stretch", icon=":material/description:", type="primary", on_click="ignore")
        st.download_button("Excel workbook", lambda: RP.excel(B), f"{B['company'][:40]}_analysis.xlsx", width="stretch",
                           icon=":material/table_view:", on_click="ignore")
    g = last.get("Revenue growth YoY", np.nan)
    cols = st.columns(6)
    tone = lambda v, good, bad, hi=True: ("good" if (v >= good if hi else v <= good) else "bad" if (v <= bad if hi else v >= bad) else "warn") if np.isfinite(v) else "neutral"
    ui.kpi(cols[0], "Revenue (annualised)", money(last.get("Revenue (annualised)")), f"{g*100:+.1f}% YoY" if np.isfinite(g) else "", tone(g, 0.03, -0.03))
    ui.kpi(cols[1], "EBIT margin", A.fmt_ratio("EBIT margin", last.get("EBIT margin")), "", tone(last.get("EBIT margin", np.nan), 0.08, 0.02))
    ui.kpi(cols[2], "Net margin", A.fmt_ratio("Net margin", last.get("Net margin")), "", tone(last.get("Net margin", np.nan), 0.05, 0.0))
    ui.kpi(cols[3], "Return on equity", A.fmt_ratio("ROE", last.get("ROE")), "", tone(last.get("ROE", np.nan), 0.12, 0.03))
    ui.kpi(cols[4], "Current ratio", A.fmt_ratio("Current ratio", last.get("Current ratio")), "", tone(last.get("Current ratio", np.nan), 1.5, 1.0))
    ui.kpi(cols[5], "Interest coverage", A.fmt_ratio("Interest coverage", last.get("Interest coverage")), "", tone(last.get("Interest coverage", np.nan), 3, 1.5))
    st.write("")
    c1, c2 = st.columns([1, 2.2], gap="medium")
    with c1:
        pil = A.pillar_scores(B["score_table"])
        col = ui.TONE[B["gtone"]]
        rows = "".join(f"<div class='row'><span>{p}</span><span class='mono'>{'—' if not np.isfinite(v) else f'{v:.0f}'}</span></div>{ui.bar_html(v, ui.ACCENT)}" for p, v in pil.items())
        score_txt = "—" if not np.isfinite(B["score"]) else f"{B['score']:.0f}"
        st.markdown(f"<div class='card'><div class='l' style='color:{ui.MUTED};font-size:12px'>Financial health score</div>"
                    f"<div style='display:flex;align-items:baseline;gap:10px;margin:8px 0 2px'><div class='score' style='color:{col}'>{score_txt}</div>"
                    f"<div>{ui.pill(B['grade'], B['gtone'])}</div></div><div class='note'>0–100, from {int(B['score_table'].Score.notna().sum())} ratios across five pillars</div>"
                    f"<div style='margin-top:10px'>{rows}</div></div>", unsafe_allow_html=True)
    with c2:
        f = B["forecasts"].get("Revenue")
        fig = go.Figure()
        s = d["revenue"].dropna()
        fig.add_trace(go.Scatter(x=[plabel(p) for p in s.index], y=s.values, name="Revenue", line=dict(color=ui.ACCENT, width=2.2)))
        if f is not None:
            add_fan(fig, f, ui.ACCENT, bands=("80",))
        fig.update_layout(title=f"Revenue and {hlabel(ss.cfg['horizon'])} forecast (80% range)", height=350, yaxis_title=None)
        ui.show(fig, "ov_rev")
        if f is not None and any("level shift" in n for n in f["res"].notes):
            st.caption("Wide upper range: the backtest window includes an abrupt level shift, so past forecast errors were large. Details on the Forecast page.")
    if ss.cfg.get("kind") == "listed":
        Bo = SP.outputs()
        if Bo is not None:
            M = SP._meta(Bo); fc = Bo["forecasts"][Bo["forecasts"].Company_Ticker == ss.cfg["ticker"]]
            ui.section(f"Research model · next quarter ({M['origin']} → {M['fq']})", "panel model selected by walk-forward CV; details on the Forecast page")
            k = st.columns(3)
            for col, tg in zip(k, RS.TARGETS):
                f_ = fc[fc.Target == tg]
                if len(f_):
                    f_ = f_.iloc[0]
                    ui.kpi(col, f"{RS.TARGET_LONG[tg]} ({f_.Model})", money(f_.Forecast), f"{f_['Change_%']:+.1f}% vs {M['origin']}",
                           "good" if f_["Change_%"] > 0 else "bad", f"80% range {money(f_.lo80)} – {money(f_.hi80)}")
    c1, c2 = st.columns(2, gap="medium")
    ins = B["insights"]
    with c1:
        ui.section("What we found")
        st.markdown(ui.items(ins["findings"][:6]), unsafe_allow_html=True)
        ui.section("Risks to watch")
        st.markdown(ui.items(ins["risks"][:5], empty="No ratio breaches a warning threshold."), unsafe_allow_html=True)
    with c2:
        ui.section("Recommended actions")
        st.markdown(ui.items(ins["recs"][:5]), unsafe_allow_html=True)
        st.markdown("<div class='note' style='margin-top:8px'>Generated from the figures shown in this workspace; management considerations, not investment advice.</div>", unsafe_allow_html=True)


def add_fan(fig, f, color, row=None, col=None, bands=("95", "80")):
    t = f["table"]; s = f["series"]
    x0 = plabel(s.index[-1]); xs = [x0] + t["Period"].tolist(); y0 = s.iloc[-1]
    kw = dict(row=row, col=col) if row else {}
    for lo, hi, a, nm in [("Low 95%", "High 95%", 0.12, "95% range"), ("Low 80%", "High 80%", 0.25, "80% range")]:
        if nm[:2] not in bands:
            continue
        fig.add_trace(go.Scatter(x=xs + xs[::-1], y=[y0] + t[hi].tolist() + t[lo].tolist()[::-1] + [y0], fill="toself", mode="lines",
                                 line=dict(width=0), fillcolor=ui.rgba(color, a), name=nm, hoverinfo="skip"), **kw)
    fig.add_trace(go.Scatter(x=xs, y=[y0] + t["Forecast"].tolist(), name=f"Forecast ({f['model']})", mode="lines+markers",
                             line=dict(color=color, width=2, dash="dot"), marker=dict(size=[0] + [6] * len(t))), **kw)


def page_performance():
    B = build_bundle(with_forecast=False); d, r = B["data"], B["ratios"]; fq = FREQS[B["freq"]]
    ui.page_title(eyebrow("Performance"), "Growth and profitability", "How revenue and profit have developed, where margin is earned and lost, and what drives return on equity.")
    x = [plabel(p) for p in d.index]
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=x, y=d["revenue"], name="Revenue", marker_color=ui.rgba(ui.ACCENT, 0.55)))
        for k, c in [("ebit", ui.POS), ("net_profit", ui.WARN)]:
            if k in d and d[k].notna().any():
                fig.add_trace(go.Scatter(x=x, y=d[k], name=label(k), line=dict(color=c, width=2), yaxis="y2"))
        fig.update_layout(title="Revenue (bars) and profit (lines)", height=340, yaxis2=dict(overlaying="y", side="right", showgrid=False, tickfont=dict(color=ui.MUTED)))
        ui.show(fig, "pf_rev")
    with c2:
        fig = go.Figure()
        for k, c in [("Gross margin", ui.ACCENT), ("EBIT margin", ui.POS), ("Net margin", ui.WARN)]:
            if r[k].notna().any():
                fig.add_trace(go.Scatter(x=x, y=r[k] * 100, name=k, line=dict(color=c, width=2)))
        fig.add_hline(y=0, line=dict(color=ui.MUTED, width=1))
        fig.update_layout(title="Margins (%)" + (" — trailing twelve months" if fq.m > 1 else ""), height=340)
        ui.show(fig, "pf_marg")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        gr = r["Revenue growth YoY"] * 100
        fig = go.Figure(go.Bar(x=x, y=gr, marker_color=[ui.POS if v >= 0 else ui.NEG for v in gr.fillna(0)], name="YoY growth"))
        fig.update_layout(title="Revenue growth, year on year (%)", height=320, showlegend=False)
        ui.show(fig, "pf_gr")
    with c2:
        a = A.ttm(d, fq.m).iloc[-1]
        steps = [("Revenue", a.get("revenue"), "absolute")]
        if np.isfinite(a.get("cost_of_sales", np.nan)):
            steps.append(("Cost of sales", -abs(a["cost_of_sales"]), "relative"))
        if np.isfinite(a.get("gross_profit", np.nan)) and np.isfinite(a.get("ebit", np.nan)):
            steps.append(("Operating costs", a["ebit"] - a["gross_profit"], "relative"))
        if np.isfinite(a.get("ebit", np.nan)) and np.isfinite(a.get("finance_cost", np.nan)):
            steps.append(("Finance cost", -abs(a["finance_cost"]), "relative"))
        if np.isfinite(a.get("pbt", np.nan)) and np.isfinite(a.get("finance_cost", np.nan)) and np.isfinite(a.get("ebit", np.nan)):
            other = a["pbt"] - (a["ebit"] - abs(a["finance_cost"]))
            if abs(other) > 1e-6 * abs(a["revenue"]):
                steps.append(("Other items", other, "relative"))
        if np.isfinite(a.get("tax", np.nan)):
            steps.append(("Tax", -a["tax"], "relative"))
        if np.isfinite(a.get("net_profit", np.nan)):
            steps.append(("Profit after tax", a["net_profit"], "total"))
        if len(steps) >= 3:
            fig = go.Figure(go.Waterfall(x=[s[0] for s in steps], y=[s[1] if s[2] != "total" else 0 for s in steps], measure=[s[2] for s in steps],
                                         increasing=dict(marker=dict(color=ui.POS)), decreasing=dict(marker=dict(color=ui.NEG)),
                                         totals=dict(marker=dict(color=ui.ACCENT)), connector=dict(line=dict(color=ui.LINE)),
                                         text=[money(s[1]) for s in steps], textposition="inside", insidetextfont=dict(color="#0B0F17", size=11),
                                         outsidetextfont=dict(color=ui.MUTED, size=11)))
            fig.update_layout(title=f"Where revenue goes — {plabel(d.index[-1])}" + (" (TTM)" if fq.m > 1 else ""), height=320, showlegend=False)
            fig.update_xaxes(tickfont=dict(size=10.5), nticks=len(steps) + 1)
            ui.show(fig, "pf_wf")
        else:
            st.info("Add cost of sales, operating profit and tax to see the profit bridge.")
    du = A.dupont(r)
    if du[["Net margin", "Asset turnover", "Equity multiplier"]].notna().all(axis=1).any():
        ui.section("DuPont analysis", "ROE = net margin × asset turnover × equity multiplier")
        fig = make_subplots(rows=1, cols=4, subplot_titles=["ROE (%)", "Net margin (%)", "Asset turnover (×)", "Equity multiplier (×)"], horizontal_spacing=0.06)
        for i, (k, mul, c) in enumerate([("ROE", 100, ui.ACCENT), ("Net margin", 100, ui.WARN), ("Asset turnover", 1, ui.POS), ("Equity multiplier", 1, ui.VIOLET)], 1):
            fig.add_trace(go.Scatter(x=[plabel(p) for p in du.index], y=du[k] * mul, line=dict(color=c, width=2), showlegend=False), 1, i)
        fig.update_layout(height=260, margin=dict(t=40))
        fig.update_xaxes(nticks=5)
        ui.show(fig, "pf_dupont")
        l = du.dropna().iloc[-1]; p = du.dropna().iloc[-1 - fq.m] if len(du.dropna()) > fq.m else None
        if p is not None:
            parts = {k: (l[k] - p[k]) for k in ["Net margin", "Asset turnover", "Equity multiplier"]}
            main = max(parts, key=lambda k: abs(np.log(l[k] / p[k])) if l[k] > 0 and p[k] > 0 else 0)
            st.markdown(f"<div class='note'>ROE moved from {p['ROE']*100:.1f}% to {l['ROE']*100:.1f}% over the last year; the largest proportional change came from the <b>{main.lower()}</b>.</div>", unsafe_allow_html=True)


def page_health():
    B = build_bundle(with_forecast=False); r, d = B["ratios"], B["data"]; x = [plabel(p) for p in r.index]
    ui.page_title(eyebrow("Financial health"), "Liquidity, solvency and efficiency",
                  "Each ratio is scored from 0 to 100 against transparent thresholds and combined into five pillars. Balance-sheet ratios use period-end values; flows are annualised.")
    t = B["score_table"].copy()
    c1, c2 = st.columns([1.05, 1], gap="medium")
    with c1:
        ui.section("Scorecard")
        rows = ""
        for p in A.PILLARS:
            g = t[t.Pillar == p]
            rows += f"<div style='margin:10px 0 2px;font-weight:600;font-size:13px'>{p}</div>"
            for _, row in g.iterrows():
                sc = row.Score; colr = ui.POS if sc >= 70 else ui.WARN if sc >= 40 else ui.NEG
                rows += (f"<div class='row'><span>{ui.esc(row.Ratio)}</span><span class='mono'>{row.Display}</span></div>"
                         + (ui.bar_html(sc, colr) if np.isfinite(sc) else "<div class='note'>not available</div>"))
        st.markdown(f"<div class='card'>{rows}</div>", unsafe_allow_html=True)
        with st.expander("How the score is calculated"):
            st.dataframe(t[["Pillar", "Ratio", "Display", "Score", "Weight", "Benchmark"]].rename(columns={"Display": "Value"}),
                         hide_index=True, width="stretch", column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
    with c2:
        z = r["Altman Z''"]
        if z.notna().any():
            fig = go.Figure()
            zmax = max(4.0, float(z.max()) + 0.5); zmin = min(0.0, float(z.min()) - 0.3)
            for a, b, c, nm in [(zmin, 1.1, ui.NEG, "Distress"), (1.1, 2.6, ui.WARN, "Grey"), (2.6, zmax, ui.POS, "Safe")]:
                fig.add_hrect(y0=a, y1=b, fillcolor=ui.rgba(c, 0.08), line_width=0, annotation_text=nm, annotation_position="top left",
                              annotation_font=dict(color=c, size=11))
            fig.add_trace(go.Scatter(x=x, y=z, line=dict(color=ui.TEXT, width=2), name="Altman Z''"))
            fig.update_layout(title="Altman Z'' (emerging-market model)", height=300, showlegend=False, yaxis=dict(range=[zmin, zmax]))
            ui.show(fig, "h_z")
        fig = go.Figure()
        for k, c in [("Current ratio", ui.ACCENT), ("Quick ratio", ui.POS), ("Cash ratio", ui.WARN)]:
            if r[k].notna().any():
                fig.add_trace(go.Scatter(x=x, y=r[k], name=k, line=dict(color=c, width=2)))
        fig.add_hline(y=1, line=dict(color=ui.MUTED, dash="dot", width=1))
        fig.update_layout(title="Liquidity (×)", height=280)
        ui.show(fig, "h_liq")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        if r["Debt to equity"].notna().any():
            fig.add_trace(go.Scatter(x=x, y=r["Debt to equity"], name="Debt to equity (×)", line=dict(color=ui.VIOLET, width=2)), secondary_y=False)
        if r["Interest coverage"].notna().any():
            fig.add_trace(go.Scatter(x=x, y=r["Interest coverage"].clip(-5, 30), name="Interest coverage (×, capped at 30)", line=dict(color=ui.POS, width=2)), secondary_y=True)
        fig.update_layout(title="Leverage and debt service", height=300); fig.update_yaxes(showgrid=False, secondary_y=True)
        ui.show(fig, "h_lev")
    with c2:
        fig = go.Figure()
        for k, c in [("Inventory days", ui.WARN), ("Receivable days", ui.ACCENT), ("Payable days", ui.ROSE)]:
            if r[k].notna().any():
                fig.add_trace(go.Scatter(x=x, y=r[k], name=k, line=dict(color=c, width=2)))
        fig.update_layout(title="Working-capital days", height=300)
        ui.show(fig, "h_wc")
    cs = B["cs"]
    ui.section("Cost structure and break-even", "fixed vs variable operating costs estimated from your history")
    if cs and cs.get("valid"):
        c = st.columns(4)
        ui.kpi(c[0], "Break-even revenue (annual)", money(cs["breakeven"]), unit_sfx().strip(), "info")
        ui.kpi(c[1], "Margin of safety", f"{cs['margin_of_safety']*100:.0f}%", "revenue above break-even", "good" if cs["margin_of_safety"] > 0.25 else "warn" if cs["margin_of_safety"] > 0.1 else "bad")
        ui.kpi(c[2], "Variable cost ratio", f"{cs['v']*100:.0f}%", f"fixed costs ≈ {money(cs['F'])}", "info")
        ui.kpi(c[3], "Operating leverage", f"{cs['DOL']:.1f}×" if np.isfinite(cs["DOL"]) else "—", "% change in EBIT per 1% revenue", "info")
        st.markdown(f"<div class='note' style='margin-top:6px'>Linear fit of operating costs (revenue − EBIT) on revenue across {cs['n']} annual observations, R² = {cs['r2']:.2f}. "
                    "Indicative: a single fixed/variable split cannot capture step costs or strategic changes.</div>", unsafe_allow_html=True)
    else:
        why = cs.get("reason") if cs else "it needs revenue and operating profit for at least five years"
        st.markdown(f"<div class='note'>Break-even analysis is not shown: {why}.</div>", unsafe_allow_html=True)


def page_forecast():
    ui.page_title("Forecast", f"{ss.cfg['company']}: what the next periods look like",
                  "Eight forecasting methods are backtested on this company's own history at several past points in time. The one with the lowest error is used, "
                  "and the forecast ranges come from its actual past errors."
                  + (" The research tab shows the project's panel model: its next-quarter forecast and its track record for this company." if ss.cfg.get("kind") == "listed" else ""))
    if ss.cfg.get("kind") == "listed":
        t1, t2 = st.tabs(["Multi-horizon forecast (backtested)", "Research model · next quarter"])
        with t1:
            forecast_body()
        with t2:
            SP.research_company(ss.cfg["ticker"], money)
    else:
        forecast_body()


def forecast_body():
    d = ss.data; fq = FREQS[ss.cfg["freq"]]
    opts = [k for k in ["revenue", "gross_profit", "ebit", "net_profit", "operating_cash_flow"] if k in d and d[k].notna().sum() >= 3]
    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    key = c1.selectbox("Metric", opts, format_func=label)
    H = int(c2.slider(f"Horizon ({fq.unit}s)", 1, fq.max_h, min(ss.cfg["horizon"], fq.max_h), key=f"fc_h_{ss.cfg['freq']}"))
    show_all = c3.toggle("Show alternative models", value=False)
    with st.spinner("Backtesting models…"):
        f = forecast_for(key, H)
    if f is None:
        st.info("Forecasting needs at least three periods of history. A single annual report provides two years; add earlier reports or a multi-year summary (Get started → upload several files)."); return
    res, t, s = f["res"], f["table"], f["series"]
    ref = s.iloc[-fq.m] if (fq.m > 1 and len(s) >= fq.m) else s.iloc[-1]
    k = st.columns(4)
    ui.kpi(k[0], f"Next {fq.unit} ({t.Period.iloc[0]})", money(t.Forecast.iloc[0]),
           f"{(t.Forecast.iloc[0]/ref-1)*100:+.1f}% vs {'same period last year' if fq.m > 1 else 'last year'}" if ref else "",
           ("neutral" if ref and abs(t.Forecast.iloc[0] / ref - 1) < 0.005 else "good" if ref and t.Forecast.iloc[0] > ref else "bad"))
    ui.kpi(k[1], "80% range, next period", f"{money(t['Low 80%'].iloc[0])} – {money(t['High 80%'].iloc[0])}", "", "info")
    ui.kpi(k[2], f"End of horizon ({t.Period.iloc[-1]})", money(t.Forecast.iloc[-1]), f"80%: {money(t['Low 80%'].iloc[-1])} – {money(t['High 80%'].iloc[-1])}", "info")
    lb = res.leaderboard
    w = float(lb.loc[lb.Model == res.selected, "Backtest WAPE %"].iloc[0]) if len(lb) else np.nan
    ui.kpi(k[3], "Selected model", res.selected, f"backtest error (WAPE) {w:.1f}%" if np.isfinite(w) else "", "info", text=True)
    fig = go.Figure()
    hist = s.iloc[-max(4 * fq.m, 12):] if fq.m > 1 else s
    fig.add_trace(go.Scatter(x=[plabel(p) for p in hist.index], y=hist.values, name="Actual", line=dict(color=ui.TEXT, width=2)))
    add_fan(fig, f, ui.ACCENT)
    if show_all:
        for nm, v in res.all_forecasts.items():
            if nm != res.selected:
                fig.add_trace(go.Scatter(x=[plabel(hist.index[-1])] + t.Period.tolist(), y=[hist.iloc[-1]] + list(v[:H]), name=nm, line=dict(width=1), opacity=0.55))
    fig.update_layout(title=f"{label(key)}: forecast with 80% and 95% ranges", height=380)
    ui.show(fig, "fc_main")
    for n in res.notes:
        st.info(n)
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        ui.section("Why this model", "lower backtest error is better")
        if len(lb):
            lbs = lb.sort_values("Backtest WAPE %", ascending=True)
            fig = go.Figure(go.Bar(y=lbs.Model, x=lbs["Backtest WAPE %"], orientation="h",
                                   marker_color=[ui.ACCENT if m_ == res.selected else ui.rgba(ui.MUTED, 0.45) for m_ in lbs.Model],
                                   text=[f"{v:.1f}%" for v in lbs["Backtest WAPE %"]], textposition="outside", hovertext=lbs.Description))
            fig.update_layout(height=60 + 34 * len(lbs), yaxis=dict(autorange="reversed"), xaxis_title="Backtest WAPE % (all origins and steps)", showlegend=False, hovermode="closest")
            ui.show(fig, "fc_lb")
            sel = lb[lb.Model == res.selected].iloc[0]
            naive = lb[lb.Model == "Naive"]
            vs = ""
            if len(naive) and res.selected != "Naive":
                nv = float(naive["Backtest WAPE %"].iloc[0]); vs = f" It was {nv - sel['Backtest WAPE %']:+.1f} pp better than the naive benchmark ({nv:.1f}%)."
            st.markdown(f"<div class='note'><b>{res.selected}</b>: {FC.DESCRIPTION[res.selected]} Scored on {int(sel['Forecasts scored'])} out-of-sample forecasts from {int(sel['Origins'])} origins.{vs} "
                        "Ties within 2% go to the simpler model.</div>", unsafe_allow_html=True)
    with c2:
        ui.section("Forecast table")
        st.dataframe(t, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%,.0f") for c in t.columns if c != "Period"})
        st.download_button("Download forecast (CSV)", t.to_csv(index=False).encode(), f"forecast_{key}.csv", "text/csv", icon=":material/download:")
        ui.section("Accuracy by step ahead")
        st.dataframe(res.horizon_error, hide_index=True, width="stretch", column_config={"Backtest WAPE %": st.column_config.NumberColumn(format="%.1f")})
    with st.expander("Method details"):
        st.markdown(
            "- **Backtest (rolling origin):** each model is refitted at each of the last few periods using only data available then, and forecasts up to the horizon. Errors are measured against what actually happened.\n"
            "- **Selection:** lowest weighted absolute percentage error (WAPE) across all origins and steps; ties within 2 % favour the simpler model (naive → drift → Theta → ETS/ARIMA → combination).\n"
            "- **Ranges:** empirical 10–90 % and 2.5–97.5 % quantiles of the selected model's past errors. Errors are measured as log ratios for positive series, and step-specific when enough errors exist (otherwise pooled and scaled by √h).\n"
            "- **Models:** naive, seasonal naive, drift, seasonal-growth median, damped Holt–Winters ETS, ARIMA/SARIMA (small AIC-selected set incl. the airline model), Theta, and an equal-weight combination of ETS, ARIMA and Theta.\n"
            "- **Limitations:** forecasts extrapolate history. Structural breaks (policy changes, crises) are not anticipated; use the Scenarios page to stress-test them.")


def page_scenarios():
    B = build_bundle(with_forecast=False); fq = FREQS[B["freq"]]; d = B["data"]; mac = B["macro"]
    ui.page_title(eyebrow("Scenarios"), "Macro scenarios and stress tests",
                  "Shift Sri Lankan macro conditions and see the effect on revenue, operating profit and net profit. Revenue sensitivity is estimated from data; profit follows from your estimated cost structure.")
    H = ss.cfg["horizon"]
    f = forecast_for("revenue", H)
    if f is None:
        st.info("Scenarios need at least three periods of revenue history to build a baseline forecast."); return
    sens_sector = cached_sector_sens(mac[list(MA.MACRO_COLS)].to_json())
    ann_rev = None
    if fq.m == 1:
        ann_rev = d["revenue"].dropna()
    sens_co = MA.company_sensitivity(ann_rev, mac, ss.cfg["fye"]) if ann_rev is not None else None
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        ui.section("Scenario")
        name = st.selectbox("Preset", list(MA.SCENARIOS) + ["Custom"], index=2)
        base = MA.SCENARIOS.get(name, MA.SCENARIOS["Baseline"])
        gdp = st.slider("GDP growth vs baseline (pp)", -10.0, 5.0, float(base["gdp"]), 0.5, disabled=name != "Custom")
        rate = st.slider("Lending rate vs baseline (pp)", -5.0, 12.0, float(base["rate"]), 0.5, disabled=name != "Custom")
        fx = st.slider("Rupee vs USD (% change; + = stronger)", -50.0, 20.0, float(base["fx"]), 1.0, disabled=name != "Custom")
        if name != "Custom":
            st.markdown(f"<div class='note'>{base['text']}</div>", unsafe_allow_html=True)
        src_opts = ["Sector (listed peers)"] + (["This company"] if sens_co else [])
        src = st.radio("Sensitivity estimated from", src_opts, horizontal=True)
        sens = sens_co if src == "This company" else sens_sector
        persist = st.toggle("Shock persists for the whole horizon", value=True, help="Off: the shock hits the first year only and growth then returns to the forecast path.")
    shock = MA.growth_shock(sens, gdp, rate, fx)
    t = f["table"].copy()
    yrs = np.arange(1, H + 1) / fq.m
    years_hit = np.minimum(np.ceil(yrs), np.inf if persist else 1)
    factor = np.exp(shock * np.minimum(yrs, years_hit) if persist else shock * np.minimum(yrs, 1))
    t["Scenario revenue"] = t.Forecast * factor
    a = A.ttm(d, fq.m).iloc[-1]; cs = B["cs"]
    fin = abs(a.get("finance_cost", np.nan)) / fq.m if np.isfinite(a.get("finance_cost", np.nan)) else 0.0
    fin_s = fin * (1 + rate / max(mac.Lending_Rate.iloc[-1], 1)) if np.isfinite(rate) else fin
    tax_rate = float(np.clip(B["ratios"]["Effective tax rate"].dropna().iloc[-1], 0, 0.6)) if B["ratios"]["Effective tax rate"].notna().any() else 0.3
    def ebit_of(rev):
        if cs and cs.get("valid"):
            return rev * (1 - cs["v"]) - cs["F"] / fq.m
        m_ = B["ratios"]["EBIT margin"].dropna()
        return rev * (m_.iloc[-1] if len(m_) else np.nan)
    t["Base EBIT"] = ebit_of(t.Forecast); t["Scenario EBIT"] = ebit_of(t["Scenario revenue"])
    t["Base net profit"] = (t["Base EBIT"] - fin) * (1 - tax_rate)
    t["Scenario net profit"] = (t["Scenario EBIT"] - fin_s) * np.where(t["Scenario EBIT"] - fin_s > 0, 1 - tax_rate, 1)
    with c2:
        k = st.columns(3)
        tot = lambda c: t[c].sum()
        ui.kpi(k[0], f"Revenue over {hlabel(H)}", money(tot("Scenario revenue")), f"{(tot('Scenario revenue')/tot('Forecast')-1)*100:+.1f}% vs baseline", "bad" if shock < 0 else "good" if shock > 0 else "neutral")
        ui.kpi(k[1], "Operating profit (EBIT)", money(tot("Scenario EBIT")), f"{(tot('Scenario EBIT')/tot('Base EBIT')-1)*100:+.1f}% vs baseline" if tot("Base EBIT") else "", "bad" if tot("Scenario EBIT") < tot("Base EBIT") else "good")
        ui.kpi(k[2], "Net profit", money(tot("Scenario net profit")), f"baseline {money(tot('Base net profit'))}", "bad" if tot("Scenario net profit") < 0 else "info")
        fig = go.Figure()
        s = f["series"]; hist = s.iloc[-max(3 * fq.m, 6):]
        xs = [plabel(p) for p in hist.index]
        fig.add_trace(go.Scatter(x=xs, y=hist.values, name="Actual", line=dict(color=ui.TEXT, width=2)))
        fig.add_trace(go.Scatter(x=[xs[-1]] + t.Period.tolist(), y=[hist.iloc[-1]] + t.Forecast.tolist(), name="Baseline forecast", line=dict(color=ui.ACCENT, dash="dot", width=2)))
        fig.add_trace(go.Scatter(x=[xs[-1]] + t.Period.tolist(), y=[hist.iloc[-1]] + t["Scenario revenue"].tolist(), name=name, line=dict(color=ui.WARN if shock < 0 else ui.POS, width=2.4)))
        fig.update_layout(title="Revenue: baseline vs scenario", height=320)
        ui.show(fig, "sc_rev")
    ui.section("Profit impact", "EBIT = revenue × (1 − variable-cost ratio) − fixed costs; finance cost scaled with the lending rate")
    show_t = t[["Period", "Forecast", "Scenario revenue", "Base EBIT", "Scenario EBIT", "Base net profit", "Scenario net profit"]].rename(columns={"Forecast": "Baseline revenue"})
    st.dataframe(show_t, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%,.0f") for c in show_t.columns if c != "Period"})
    ui.section("Sensitivity used", sens.source)
    coef = pd.DataFrame({"Driver": ["GDP growth (+1 pp)", "Lending rate (+1 pp)", "LKR/USD (+10% depreciation)"],
                         "Effect on annual revenue growth": [sens.coef["GDP_Growth"], sens.coef["dL"], sens.coef["dFX"] * np.log(1.1)],
                         "Std. error": [sens.se["GDP_Growth"], sens.se["dL"], sens.se["dFX"] * np.log(1.1)]})
    coef["t-stat"] = coef["Effect on annual revenue growth"] / coef["Std. error"]
    coef["Evidence"] = np.where(coef["t-stat"].abs() >= 1.96, "significant (5%)", np.where(coef["t-stat"].abs() >= 1.64, "weak (10%)", "not significant"))
    st.dataframe(coef, hide_index=True, width="stretch", column_config={"Effect on annual revenue growth": st.column_config.NumberColumn(format="%+.3f"),
                 "Std. error": st.column_config.NumberColumn(format="%.3f"), "t-stat": st.column_config.NumberColumn(format="%.2f")})
    st.markdown(f"<div class='note'>Implied change in annual revenue growth for this scenario: <b>{shock*100:+.1f} pp</b>. R² = {sens.r2:.2f}, n = {sens.n}. "
                "Macro sensitivities estimated on about 25 years are imprecise: read scenario results as a range of plausible outcomes, not a prediction. "
                + ("Cost structure not estimable, so EBIT uses the latest EBIT margin." if not (cs and cs.get('valid')) else "") + "</div>", unsafe_allow_html=True)


def page_market():
    B = build_bundle(with_forecast=False); mac = B["macro"]; d = B["data"]
    ui.page_title(eyebrow("Market & peers"), "Sri Lanka macro context and peer benchmarks",
                  "Macro data is built in, so no upload is needed. Peer benchmarks compare your latest ratios with five listed motor-sector companies.")
    tab1, tab2, tab3 = st.tabs(["Macro environment", "Peer benchmark", "Sector research model"])
    with tab1:
        y0 = MA.macro_year(d.index[0], ss.cfg["fye"]); y1 = MA.macro_year(d.index[-1], ss.cfg["fye"])
        fig = make_subplots(rows=1, cols=4, subplot_titles=list(MA.MACRO_COLS.values()), horizontal_spacing=0.05)
        for i, (c, nm) in enumerate(MA.MACRO_COLS.items(), 1):
            fig.add_trace(go.Scatter(x=mac.index, y=mac[c], line=dict(color=ui.SERIES[i - 1], width=2), showlegend=False, name=nm), 1, i)
            fig.add_vrect(x0=y0 - 0.5, x1=y1 + 0.5, fillcolor=ui.rgba(ui.ACCENT, 0.06), line_width=0, row=1, col=i)
        fig.update_layout(height=270, margin=dict(t=40))
        ui.show(fig, "mk_macro")
        st.markdown(f"<div class='note'>Shaded: the years covered by your data. Annual averages for Sri Lanka, as included in the project dataset (2001–{int(mac.index.max())}). "
                    "Quarterly or monthly company data is matched to the macro value of its calendar year.</div>", unsafe_allow_html=True)
        q = mac[mac.Quality_note != ""]
        if len(q):
            st.markdown(f"<div class='card' style='border-color:{ui.rgba(ui.WARN,0.45)};margin:6px 0 10px'><span style='color:{ui.WARN};font-weight:600'>Data-quality flags</span>"
                        f"<div class='note' style='margin-top:4px'>" + "; ".join(f"{y}: {n}" for y, n in q.Quality_note.items())
                        + ". These look carried forward. Upload updated Central Bank of Sri Lanka figures below if available.</div></div>", unsafe_allow_html=True)
        c1, c2 = st.columns([1.4, 1])
        with c1:
            up = st.file_uploader("Update macro data (CSV with Year, Inflation_Rate, GDP_Growth, Lending_Rate, Exchange_Rate)", type=["csv"], key="macro_up")
            if up is not None:
                try:
                    ss.macro_override = pd.read_csv(up); st.success("Macro data updated for this session."); st.cache_data.clear()
                except Exception as e:
                    st.error(f"Could not read the file: {e}")
        with c2:
            st.download_button("Download macro data", mac.reset_index().to_csv(index=False).encode(), "macro_sri_lanka_annual.csv", "text/csv", width="stretch")
        st.dataframe(mac.reset_index().rename(columns=MA.MACRO_COLS), hide_index=True, width="stretch", height=260)
    with tab2:
        if B["bench"] is None or not len(B["bench"]):
            st.info("Peer benchmarking is off or unavailable. Turn it on in Data & settings.")
        else:
            b, yr = B["bench"], B["bench_year"]
            st.markdown(f"<div class='note'>Peers: The Autodrome, C M Holdings, DIMO, Sathosa Motors, United Motors Lanka (annual, project dataset). Compared year: {yr}.</div>", unsafe_allow_html=True)
            med = f"Peer median {yr}"
            fig = go.Figure()
            for i, row in b.iterrows():
                fig.add_trace(go.Scatter(x=[row["Peer min"], row["Peer max"]], y=[row.Ratio] * 2, mode="lines", line=dict(color=ui.rgba(ui.MUTED, 0.5), width=6), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=b[med], y=b.Ratio, mode="markers", marker=dict(symbol="line-ns-open", size=16, color=ui.MUTED, line=dict(width=2)), name="Peer median"))
            fig.add_trace(go.Scatter(x=b.Company, y=b.Ratio, mode="markers", marker=dict(size=11, color=ui.ACCENT, line=dict(color=ui.BG, width=1.5)), name=B["company"]))
            fig.update_layout(title="Your ratios against the peer range (bar = min–max)", height=60 + 34 * len(b), yaxis=dict(autorange="reversed"), hovermode="closest")
            ui.show(fig, "pe_rng")
            disp = b.copy()
            for c in ["Company", med, "Peer min", "Peer max", "Peer 5-yr median"]:
                disp[c] = [A.fmt_ratio(rn, v) for rn, v in zip(b.Ratio, b[c])]
            st.dataframe(disp, hide_index=True, width="stretch",
                         column_config={"Better than % of peers": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
            pr = cached_peer_ratios()
            k = st.selectbox("Trend for", PE.BENCH, index=PE.BENCH.index("EBIT margin"))
            fig = go.Figure()
            for nm, g in pr.groupby("Company"):
                fig.add_trace(go.Scatter(x=g.Year, y=g[k], name=nm, line=dict(width=1.2), opacity=0.6))
            own = B["ratios"][k]
            fig.add_trace(go.Scatter(x=[MA.macro_year(p, ss.cfg["fye"]) + (0 if FREQS[B['freq']].m == 1 else (p.quarter - 1) / 4 if B['freq'] == 'Quarterly' else (p.month - 1) / 12) for p in own.index],
                                     y=own.values, name=B["company"], line=dict(color=ui.TEXT, width=3)))
            fig.update_layout(title=f"{k}: you vs peers", height=340)
            ui.show(fig, "pe_tr")
    with tab3:
        out = None
        for cand in [APP_DIR.parent / "ultimate_model_output", Path.cwd() / "ultimate_model_output"]:
            if (cand / "tables" / "next_quarter_forecasts.csv").exists():
                out = cand; break
        if out is None:
            st.info("Run ultimate_financial_forecasting_pipeline.py in the project folder to show the research model's next-quarter outlook here.")
        else:
            fcq = pd.read_csv(out / "tables" / "next_quarter_forecasts.csv"); sel = pd.read_csv(out / "tables" / "selected_models.csv")
            st.markdown(f"<div class='note'>Next-quarter panel forecasts from the project's research pipeline (origin {fcq.From_Quarter.iloc[0]} → {fcq.Forecast_Quarter.iloc[0]}). "
                        "Selected by walk-forward CV with a seasonal-baseline guardrail; see the model-development notebook for the evidence.</div>", unsafe_allow_html=True)
            st.dataframe(sel[["Target", "Selected_Model", "CV_WAPE", "Baseline_Reference", "Baseline_CV_WAPE"]], hide_index=True, width="stretch")
            tg = st.segmented_control("Target", ["Turnover", "EBIT", "PAT"], default="Turnover", key="rs_t") or "Turnover"
            g = fcq[fcq.Target == tg]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=g.Company_Name, y=g.Latest, name=g.From_Quarter.iloc[0], marker_color=ui.rgba(ui.MUTED, 0.5)))
            fig.add_trace(go.Bar(x=g.Company_Name, y=g.Forecast, name=g.Forecast_Quarter.iloc[0], marker_color=ui.ACCENT,
                                 error_y=dict(type="data", symmetric=False, array=g.hi80 - g.Forecast, arrayminus=g.Forecast - g.lo80, color=ui.MUTED)))
            fig.update_layout(barmode="group", title=f"{tg}: latest quarter vs research-model forecast (80% range)", height=340)
            ui.show(fig, "rs_fc")


def page_data():
    d = ss.data; cfg = ss.cfg
    ui.page_title(eyebrow("Data & settings"), "Review, edit and export", "Check what the analysis is built on, correct values, change settings, or start a new analysis.")
    c = st.columns(4)
    ui.kpi(c[0], "Company", cfg["company"] or "—", "", "info", text=True)
    ui.kpi(c[1], "Frequency", cfg["freq"], f"FY ends {MONTH_NAMES[cfg['fye']-1]}" if cfg["freq"] == "Annual" else "", "info", text=True)
    ui.kpi(c[2], "Periods", f"{len(d)}", f"{plabel(d.index[0])} – {plabel(d.index[-1])}", "info")
    ui.kpi(c[3], "Horizon", hlabel(cfg["horizon"]), "", "info")
    c1, c2 = st.columns([1, 1])
    with c1:
        cfg["horizon"] = int(st.slider("Default forecast horizon", 1, FREQS[cfg["freq"]].max_h, cfg["horizon"]))
        cfg["unit"] = st.text_input("Unit", value=cfg["unit"])
    with c2:
        cfg["company"] = st.text_input("Company name", value=cfg["company"])
        cfg["peers"] = st.toggle("Peer benchmarking", value=cfg["peers"])
    if ss.get("checks"):
        st.warning("Consistency checks: " + " ".join(ss.checks))
    if ss.get("derived"):
        st.markdown("<div class='note'>Derived items: " + "; ".join(f"<b>{label(k)}</b> = {v}" for k, v in ss.derived.items()) + "</div>", unsafe_allow_html=True)
    ui.section("Statements used")
    view = d.copy(); view.index = [plabel(i) for i in view.index]; view = view.T; view.index = [label(k) for k in view.index]
    edited = st.data_editor(view, width="stretch", height=min(42 + 35 * len(view), 600), key="editor_data",
                            column_config={c_: st.column_config.NumberColumn(format="%,.0f") for c_ in view.columns})
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Apply edits", type="primary", width="stretch"):
        inv = {label(k): k for k in FIELDS}
        e = edited.T.apply(pd.to_numeric, errors="coerce"); e.columns = [inv.get(c_, c_) for c_ in e.columns]; e.index = d.index
        d2, der2, chk2 = IN.complete(e)
        ss.workspaces[ss.active_key].update(data=d2, derived=der2, checks=chk2); st.success("Updated."); st.rerun()
    B = build_bundle()
    b2.download_button("Excel workbook", lambda: RP.excel(B), "analysis.xlsx", width="stretch", on_click="ignore")
    b3.download_button("Board report", lambda: RP.board_report(B)[0], f"financial_review.{RP.REPORT_EXT}", RP.REPORT_MIME, width="stretch", on_click="ignore")
    if ss.cfg.get("kind") == "upload":
        if b4.button("Remove this company", width="stretch"):
            ss.workspaces.pop(ss.active_key, None); ss["entity_sel"] = "listed|DIMO.N0000"; ss.pending = None; st.switch_page(PAGES["sector"])
    elif b4.button("Add your own company", width="stretch"):
        st.switch_page(PAGES["start"])


# ======================================================================================== workspaces & navigation
@st.cache_data(show_spinner=False)
def listed_names() -> dict:
    t = RS.listed_companies()
    return dict(zip(t.Company_Ticker, t.Company_Name))


def ensure_listed(ticker: str, freq: str) -> str:
    key = f"listed|{ticker}|{freq}"
    if key not in ss.workspaces:
        d, der, chk = IN.complete(RS.listed_statements(ticker, freq))
        ss.workspaces[key] = dict(data=d, derived=der, checks=chk,
                                  cfg=dict(company=listed_names()[ticker], unit="", freq=freq, fye=12, horizon=FREQS[freq].default_h,
                                           peers=True, ticker=ticker, kind="listed"))
    return key


def activate():
    sel = ss.get("entity_sel") or "listed|DIMO.N0000"
    if sel.startswith("listed|"):
        key = ensure_listed(sel.split("|")[1], ss.get("listed_freq") or "Quarterly")
    else:
        key = sel if sel in ss.workspaces else ensure_listed("DIMO.N0000", ss.listed_freq)
    ws = ss.workspaces[key]
    ss.active_key = key
    ss.data, ss.cfg, ss.derived, ss.checks = ws["data"], ws["cfg"], ws["derived"], ws["checks"]


def open_company(ticker: str):
    ss["entity_sel"] = f"listed|{ticker}"
    st.switch_page(PAGES["overview"])


def page_sector():
    SP.page_sector(money, open_company)


def page_evidence():
    SP.page_evidence(money)


def page_lab():
    SP.page_lab(money)


PAGES = {
    "sector": st.Page(page_sector, title="Sector overview", icon=":material/apartment:", url_path="sector", default=True),
    "evidence": st.Page(page_evidence, title="Model evidence", icon=":material/fact_check:", url_path="evidence"),
    "lab": st.Page(page_lab, title="Model lab", icon=":material/science:", url_path="lab"),
    "overview": st.Page(page_overview, title="Overview", icon=":material/space_dashboard:", url_path="overview"),
    "performance": st.Page(page_performance, title="Performance", icon=":material/trending_up:", url_path="performance"),
    "health": st.Page(page_health, title="Financial health", icon=":material/health_and_safety:", url_path="health"),
    "forecast": st.Page(page_forecast, title="Forecast", icon=":material/insights:", url_path="forecast"),
    "scenarios": st.Page(page_scenarios, title="Scenarios", icon=":material/tune:", url_path="scenarios"),
    "market": st.Page(page_market, title="Market & peers", icon=":material/public:", url_path="market"),
    "data": st.Page(page_data, title="Data & settings", icon=":material/dataset:", url_path="data"),
    "start": st.Page(page_start, title="Add your company", icon=":material/upload_file:", url_path="start"),
}
COMPANY_PAGES = ["overview", "performance", "health", "forecast", "scenarios", "market", "data"]
_only = __import__("os").environ.get("FI_PAGE")          # used by automated tests to render a single page
if _only:
    nav = st.navigation([PAGES[_only]], position="hidden")
else:
    nav = st.navigation({"Sector": [PAGES[k] for k in ["sector", "evidence", "lab"]],
                         "Company analysis": [PAGES[k] for k in COMPANY_PAGES],
                         "Your data": [PAGES["start"]]})
on_company = nav.url_path in [PAGES[k].url_path for k in COMPANY_PAGES]
if on_company:
    names = listed_names()
    options = [f"listed|{t}" for t in names] + [k for k in ss.workspaces if k.startswith("upload|")]
    if ss.get("entity_sel") not in options:
        ss["entity_sel"] = "listed|DIMO.N0000"
    # widget keys are separate from the persistent state so the selection survives visits to other pages
    ss["_w_entity"] = ss["entity_sel"]; ss["_w_freq"] = ss.get("listed_freq") or "Quarterly"
    def _on_entity():
        ss["entity_sel"] = ss["_w_entity"]
    def _on_freq():
        ss["listed_freq"] = ss["_w_freq"] or ss.get("listed_freq") or "Quarterly"
    with st.sidebar:
        st.markdown("<div class='eyebrow' style='margin:14px 0 4px'>Company</div>", unsafe_allow_html=True)
        st.selectbox("Company", options, key="_w_entity", label_visibility="collapsed", on_change=_on_entity,
                     format_func=lambda k: names.get(k.split("|")[1], k) if k.startswith("listed|") else f"{k.split('|', 1)[1]} · uploaded")
        if ss["entity_sel"].startswith("listed|"):
            st.segmented_control("View", ["Quarterly", "Annual"], key="_w_freq", label_visibility="collapsed", on_change=_on_freq)
    activate()
    with st.sidebar:
        st.markdown(f"<div class='note' style='margin-top:6px'>{ss.cfg['freq']} · {plabel(ss.data.index[0])}–{plabel(ss.data.index[-1])}<br>"
                    f"Horizon {hlabel(ss.cfg['horizon'])}" + (" · listed company (project dataset)" if ss.cfg.get("kind") == "listed" else " · uploaded") + "</div>",
                    unsafe_allow_html=True)
nav.run()
