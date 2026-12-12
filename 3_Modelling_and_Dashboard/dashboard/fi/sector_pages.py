"""Sector pages: sector overview, research-model evidence and the model lab.

Everything here is read from the research pipeline's outputs or computed with the pipeline's own functions.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import analysis as A
from . import research as R
from . import ui

TCOL = {"Turnover": ui.ACCENT, "EBIT": ui.VIOLET, "PAT": ui.WARN}
TS_COL = ui.POS                                   # the three per-company time-series candidates


def is_ts(kind) -> bool:
    """True for the pipeline's time-series candidate kinds (ts_sarima, ts_ets, ts_bsm)."""
    return str(kind).startswith("ts_")
CO_COL = [ui.ACCENT, ui.POS, ui.WARN, ui.VIOLET, ui.ROSE]


# ======================================================================================== cached loaders
@st.cache_data(show_spinner=False)
def _outputs(path: str, sig: str):
    return R.load_outputs(Path(path))


@st.cache_resource(show_spinner=False)
def _pipeline(path: str, sig: str):
    return R.load_pipeline(Path(path))


@st.cache_resource(show_spinner=False)
def _panel(pipe_path: str, data_path: str, sig: str):
    mod = _pipeline(pipe_path, R.signature(Path(pipe_path)))
    d, feats = R.prepare_panel(mod, Path(data_path))
    return mod, d, feats


@st.cache_data(show_spinner=False)
def _baseline_test(pipe_path: str, data_path: str, sig: str, sel_json: str, test_start: str):
    mod, d, feats = _panel(pipe_path, data_path, sig)
    return R.baseline_on_test(mod, d, feats, pd.read_json(io.StringIO(sel_json)), test_start)


@st.cache_data(show_spinner=False)
def _ts_candidates_test(pipe_path: str, data_path: str, sig: str, test_start: str, tg: str):
    """Test-window forecasts of every time-series candidate, made with the pipeline's own fit_full_predict()."""
    mod, d, feats = _panel(pipe_path, data_path, sig)
    if not hasattr(mod, "TS_KINDS"):
        return pd.DataFrame()
    u = mod.usable(d, feats, tg)
    dev = u[u.target_idx <= mod.qindex(mod.DEV_TARGET_END)].copy(); te = u[u.target_idx >= mod.qindex(test_start)].copy()
    out = te[["Company_Ticker", "t_idx"]].reset_index(drop=True)
    for c in mod.candidate_grid():
        if c.kind in mod.TS_KINDS:
            s_ = mod.SelectedModel(tg, c.name, c.kind, c.params, "WAPE", "", 0.0, {}, 0.0, "")
            with contextlib.redirect_stdout(io.StringIO()):
                p_, _ = mod.fit_full_predict(s_, dev, te, feats, tg, baseline_history=d)
            out[c.name] = p_
    return out


def ts_candidates_test(B, tg):
    pp, dp = R.pipeline_path(), R.dataset_path()
    if pp is None or dp is None or B is None:
        return None
    try:
        return _ts_candidates_test(str(pp), str(dp), R.signature(pp) + R.signature(dp), _meta(B)["test_start"], tg)
    except Exception:
        return None


def outputs():
    out = R.output_dir()
    if out is None or not (out / "tables" / "selected_models.csv").exists():
        return None
    return _outputs(str(out), R.signature(out))


def panel():
    pp, dp = R.pipeline_path(), R.dataset_path()
    if pp is None or dp is None:
        return None
    try:
        return _panel(str(pp), str(dp), R.signature(pp) + R.signature(dp))
    except Exception:
        return None


def baseline_test(B):
    pp, dp = R.pipeline_path(), R.dataset_path()
    if pp is None or dp is None or B is None:
        return None
    try:
        return _baseline_test(str(pp), str(dp), R.signature(pp) + R.signature(dp), B["selected"].to_json(), _meta(B)["test_start"])
    except Exception:
        return None


def _meta(B):
    m = (B.get("dash") or {}).get("meta", {}) if B.get("dash") else {}
    md = B.get("meta") or {}
    fc = B["forecasts"]
    return dict(origin=m.get("latest_origin") or fc.From_Quarter.iloc[0], fq=m.get("forecast_quarter") or fc.Forecast_Quarter.iloc[0],
                dev_end=m.get("dev_end") or md.get("dev_target_end", "2020Q4"), test_start=m.get("test_start") or md.get("test_target_start", "2021Q1"),
                features=m.get("feature_count") or len(md.get("features", [])), folds=md.get("walk_forward_folds", 4), window=md.get("validation_window_quarters", 4))


def short(t: str) -> str:
    return str(t).split(".")[0]


def no_outputs():
    ui.page_title("Research model", "Pipeline outputs not found",
                  "Run `python ultimate_financial_forecasting_pipeline.py` (or the notebook) in the project folder. It writes ultimate_model_output/, which these pages read.")


def test_metrics_with_baseline(B, tg, BT):
    t = B["test"][B["test"].Target == tg].copy()
    if BT is not None:
        t = t.merge(BT[BT.Target == tg][["Company_Ticker", "t_idx", "baseline_pred"]], on=["Company_Ticker", "t_idx"], how="left")
    return t


def dm_for(t):
    if "baseline_pred" not in t:
        return np.nan, np.nan, 0
    L = t.assign(em=(t.actual - t.predicted).abs(), eb=(t.actual - t.baseline_pred).abs()).groupby("target_idx")[["em", "eb"]].sum()
    return R.dm_hln(L.em.values, L.eb.values)


# ======================================================================================== sector overview
def page_sector(money, open_company):
    B = outputs()
    pr = _peer_ratios()
    ui.page_title("Sector", "Sri Lanka motor sector: five listed companies",
                  "Sector performance, every company side by side, and the research model's next-quarter outlook. "
                  "Select any company to open its full analysis and forecasts.")
    lq = R.load_listed()
    ann = lq.groupby(["Year"]).agg(revenue=("revenue", "sum"), ebit=("ebit", "sum"), net_profit=("net_profit", "sum"))
    y1, y0 = ann.index.max(), ann.index.max() - 1
    g = ann.revenue[y1] / ann.revenue[y0] - 1
    k = st.columns(5)
    ui.kpi(k[0], f"Sector revenue {y1}", money(ann.revenue[y1]), f"{g*100:+.1f}% vs {y0}", "good" if g > 0 else "bad")
    ui.kpi(k[1], "Sector EBIT margin", f"{ann.ebit[y1]/ann.revenue[y1]*100:.1f}%", f"{(ann.ebit[y1]/ann.revenue[y1]-ann.ebit[y0]/ann.revenue[y0])*100:+.1f} pp", "info")
    ui.kpi(k[2], "Sector net margin", f"{ann.net_profit[y1]/ann.revenue[y1]*100:.1f}%", "", "info")
    loss = int((lq[lq.Year == y1].groupby("Company_Ticker").net_profit.sum() < 0).sum())
    ui.kpi(k[3], "Loss-making companies", f"{loss} of 5", f"in {y1}", "bad" if loss else "good")
    if B is not None:
        M = _meta(B); fc = B["forecasts"]; f = fc[fc.Target == "Turnover"]
        ch = f.Forecast.sum() / f.Latest.sum() - 1
        ui.kpi(k[4], f"Turnover forecast {M['fq']}", money(f.Forecast.sum()), f"{ch*100:+.1f}% vs {M['origin']}", "good" if ch > 0 else "bad", "research model")

    # ---------- research outlook
    if B is not None:
        BT = baseline_test(B)
        ui.section(f"Next-quarter outlook · research model ({_meta(B)['origin']} → {_meta(B)['fq']})", "selected by walk-forward CV with a seasonal-baseline guardrail")
        cols = st.columns(3)
        for col, tg in zip(cols, R.TARGETS):
            s = B["selected"][B["selected"].Target == tg].iloc[0]; f = B["forecasts"][B["forecasts"].Target == tg]
            t = test_metrics_with_baseline(B, tg, BT)
            tw = R.wape(t.actual, t.predicted); bw = R.wape(t.actual, t.baseline_pred) if "baseline_pred" in t else np.nan
            _, p, _ = dm_for(t)
            cov = B["coverage"]; c80 = cov[(cov.Target == tg) & (cov["Nominal_%"] == 80)]["Coverage_%"]
            verdict = ("significantly better than baseline" if (np.isfinite(p) and p < 0.05 and tw < bw) else
                       "baseline better on test" if (np.isfinite(bw) and bw < tw) else "not significantly different")
            tone = "good" if "significantly better" in verdict else ("warn" if "baseline" in verdict else "neutral")
            rows = "".join(f"<div class='row'><span>{a}</span><span class='mono'>{b}</span></div>" for a, b in [
                ("Panel forecast", money(f.Forecast.sum())), ("Change vs latest", f"{(f.Forecast.sum()/f.Latest.sum()-1)*100:+.1f}%"),
                ("CV WAPE · model / baseline", f"{s.CV_WAPE:.2f}% / {s.Baseline_CV_WAPE:.2f}%"),
                ("Test WAPE · model / baseline", f"{tw:.2f}% / {bw:.2f}%" if np.isfinite(bw) else f"{tw:.2f}%"),
                ("Diebold–Mariano p (test)", f"{p:.3f}" if np.isfinite(p) else "—"),
                ("80% interval coverage", f"{float(c80.iloc[0]):.0f}%" if len(c80) else "—")])
            col.markdown(f"<div class='card'><div class='l' style='color:{ui.MUTED};font-size:12px'>{R.TARGET_LONG[tg]}</div>"
                         f"<div style='font-size:19px;font-weight:600;margin:4px 0 6px'>{s.Selected_Model}</div>{ui.pill(verdict, tone)}"
                         f"<div style='margin-top:8px'>{rows}</div></div>", unsafe_allow_html=True)

    # ---------- comparison table
    ui.section("Company comparison", f"latest financial year ({int(pr.Year.max())}), annual figures")
    last = pr[pr.Year == pr.Year.max()].copy()
    rows = []
    for _, r in last.iterrows():
        sc, _ = A.health_score(r)
        row = {"Company": r.Company, "Ticker": r.Ticker, "Revenue": r["Revenue (annualised)"], "Growth": r["Revenue growth YoY"] * 100,
               "EBIT margin": r["EBIT margin"] * 100, "Net margin": r["Net margin"] * 100, "ROE": r["ROE"] * 100,
               "Current ratio": r["Current ratio"], "Debt/equity": r["Debt to equity"], "Altman Z''": r["Altman Z''"], "Health score": sc}
        if B is not None:
            f = B["forecasts"]; ff = f[(f.Target == "Turnover") & (f.Company_Ticker == r.Ticker)]
            row[f"Turnover {_meta(B)['fq']} vs {_meta(B)['origin']}"] = float(ff["Change_%"].iloc[0]) if len(ff) else np.nan
        rows.append(row)
    T = pd.DataFrame(rows).sort_values("Revenue", ascending=False)
    cfg = {"Revenue": st.column_config.NumberColumn(format="%,.0f"), "Growth": st.column_config.NumberColumn("Growth %", format="%+.1f"),
           "EBIT margin": st.column_config.NumberColumn("EBIT margin %", format="%.1f"), "Net margin": st.column_config.NumberColumn("Net margin %", format="%.1f"),
           "ROE": st.column_config.NumberColumn("ROE %", format="%.1f"), "Current ratio": st.column_config.NumberColumn(format="%.2f"),
           "Debt/equity": st.column_config.NumberColumn(format="%.2f"), "Altman Z''": st.column_config.NumberColumn(format="%.2f"),
           "Health score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")}
    for c in T.columns:
        if c.startswith("Turnover "):
            cfg[c] = st.column_config.NumberColumn(c + " %", format="%+.1f")
    names = dict(zip(T.Company, T.Ticker))
    st.dataframe(T.drop(columns=["Ticker"]), hide_index=True, width="stretch", column_config=cfg)
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Open full company analysis", list(names), key="sector_pick")
    if c2.button("Open analysis", type="primary", width="stretch"):
        open_company(names[pick])

    # ---------- charts
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        a = lq.groupby(["Year", "Company_Name"]).revenue.sum().unstack()
        fig = go.Figure()
        for i, c in enumerate(a.columns):
            fig.add_trace(go.Scatter(x=a.index, y=a[c], stackgroup="one", name=c, line=dict(width=0.6, color=CO_COL[i % 5])))
        fig.update_layout(title="Annual revenue by company (stacked)", height=380, margin=dict(t=46, b=10),
                          legend=dict(orientation="h", y=-0.12, yanchor="top", x=0, font=dict(size=10.5)))
        ui.show(fig, "sec_stack")
    with c2:
        if B is not None:
            fc = B["forecasts"]
            piv = fc.pivot_table(index="Company_Name", columns="Target", values="Change_%")[R.TARGETS]
            z = piv.to_numpy(); lim = np.nanmax(np.abs(z))
            fig = go.Figure(go.Heatmap(z=z, x=[R.TARGET_LONG[t] for t in piv.columns], y=piv.index, zmin=-lim, zmax=lim,
                                       colorscale=[[0, ui.NEG], [0.5, ui.SURFACE2], [1, ui.POS]], text=[[f"{v:+.0f}%" for v in r_] for r_ in z],
                                       texttemplate="%{text}", showscale=False, hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
            fig.update_layout(title=f"Research-model change, {_meta(B)['fq']} vs {_meta(B)['origin']}", height=360, hovermode="closest")
            ui.show(fig, "sec_heat")
            st.markdown("<div class='note'>Q1 forecasts include the Q4→Q1 seasonal step of the quarterly template (Q1 ≈ 21 % above Q4 historically).</div>", unsafe_allow_html=True)
    if B is not None and B.get("shocks") is not None:
        sh = B["shocks"].sort_values("t_idx")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
        fig.add_trace(go.Scatter(x=sh.quarter, y=sh.sector_log_growth, name="Sector log growth", line=dict(color=ui.ACCENT, width=1.8)), 1, 1)
        fig.add_trace(go.Scatter(x=sh.quarter, y=sh.seasonal_norm, name="Seasonal norm", line=dict(color=ui.MUTED, dash="dot")), 1, 1)
        s_ = sh[sh.is_shock.astype(bool)]
        fig.add_trace(go.Scatter(x=s_.quarter, y=s_.sector_log_growth, mode="markers", name="Shock", marker=dict(color=ui.NEG, size=11, symbol="x")), 1, 1)
        fig.add_trace(go.Bar(x=sh.quarter, y=sh.shock_deviation, showlegend=False,
                             marker_color=[ui.NEG if b else ui.rgba(ui.VIOLET, 0.55) for b in sh.is_shock.astype(bool)]), 2, 1)
        for yv in (0.35, -0.35):
            fig.add_hline(y=yv, line=dict(color=ui.WARN, dash="dash", width=1), row=2, col=1)
        fig.update_layout(title=f"Sector shocks: quarters deviating ≥ 0.35 from the seasonal norm ({', '.join(s_.quarter)})", height=420)
        ui.show(fig, "sec_shock")


@st.cache_data(show_spinner=False)
def _peer_ratios():
    from .peers import peer_ratios
    return peer_ratios()


# ======================================================================================== model evidence
def page_evidence(money):
    B = outputs()
    if B is None:
        no_outputs(); return
    M = _meta(B); BT = baseline_test(B)
    ui.page_title("Research model", "Model evidence",
                  f"How the forecasting models were chosen and how well they performed. Walk-forward CV in the development period (targets ≤ {M['dev_end']}), "
                  f"one evaluation of the untouched test window (≥ {M['test_start']}), significance tests, uncertainty and explanations.")
    tabs = st.tabs(["Selection", "Test audit", "Benchmarks & significance", "Uncertainty", "Explainability", "Tuning & stability"])
    with tabs[0]:
        _ev_selection(B)
    with tabs[1]:
        _ev_test(B, BT, money)
    with tabs[2]:
        _ev_bench(B, BT)
    with tabs[3]:
        _ev_uncertainty(B)
    with tabs[4]:
        _ev_explain(B)
    with tabs[5]:
        _ev_tuning(B)


def _target_pick(key):
    return st.segmented_control("Target", R.TARGETS, default="Turnover", key=key) or "Turnover"


def _plabel_params(p):
    try:
        d = json.loads(p) if isinstance(p, str) and p else {}
    except Exception:
        return ""
    if "seasonal_order" in d:                       # SARIMA(p,d,q)(P,D,Q)s
        o, so = d.get("order", []), d["seasonal_order"]
        return f" ({','.join(map(str, o))})({','.join(map(str, so[:3]))}){so[3]}"
    if "damped_trend" in d:                         # ETS(error, trend, season)
        return " (A,Ad,A)" if d.get("damped_trend") else " (A,A,A)"
    if "level" in d:                                # basic structural model
        return f" ({d['level']} + seasonal)"
    short_ = {"alpha": "α", "max_depth": "depth", "max_features": "feat", "min_samples_leaf": "leaf", "learning_rate": "lr", "max_leaf_nodes": "leaves"}
    parts = [f"{short_.get(k, k)}={v}" for k, v in d.items() if k not in ("n_estimators", "max_iter")]
    return f" ({', '.join(parts)})" if parts else ""


def _ev_selection(B):
    tg = _target_pick("ev_sel")
    cv = B["cv"][B["cv"].Target == tg].copy(); s = B["selected"][B["selected"].Target == tg].iloc[0]
    cv["Label"] = cv.Model + cv.Params.fillna("").map(_plabel_params)
    c1, c2 = st.columns([1.6, 1], gap="medium")
    with c1:
        d = cv.sort_values("WAPE", ascending=False)
        colors = [TCOL[tg] if bool(x) else (ui.rgba(ui.MUTED, 0.45) if k == "baseline" else (ui.rgba(TS_COL, 0.55) if is_ts(k) else ui.rgba(TCOL[tg], 0.3)))
                  for x, k in zip(d.Selected.fillna(False), d.Kind)]
        fig = go.Figure(go.Bar(y=d.Label, x=d.WAPE, orientation="h", marker_color=colors, text=[f"{v:.2f}%" for v in d.WAPE], textposition="outside",
                               customdata=np.stack([d.RMSE, d.sMAPE, d.Directional_Accuracy], axis=1),
                               hovertemplate="%{y}<br>WAPE %{x:.2f}%<br>RMSE %{customdata[0]:,.0f}<br>sMAPE %{customdata[1]:.2f}%<br>Direction %{customdata[2]:.0f}%<extra></extra>"))
        fig.add_vline(x=float(s.Baseline_CV_WAPE), line=dict(color=ui.WARN, dash="dash"), annotation_text="baseline guardrail", annotation_font=dict(color=ui.WARN, size=11))
        fig.update_layout(title=f"{R.TARGET_LONG[tg]}: walk-forward CV WAPE (lower is better)", height=80 + 30 * len(d), hovermode="closest",
                          xaxis=dict(range=[0, d.WAPE.max() * 1.18]))
        ui.show(fig, "ev_board")
        n_ml = int(((cv.Kind != "baseline") & ~cv.Kind.map(is_ts)).sum()); n_ts = int(cv.Kind.map(is_ts).sum())
        st.markdown(f"<div class='note'>{n_ml + n_ts} candidates: {n_ml} machine-learning configurations (pale) and {n_ts} per-company time-series models "
                    f"(<span style='color:{TS_COL}'>green</span>: SARIMA, ETS, BSM), plus the seasonal baselines (grey). The selected model is solid.</div>", unsafe_allow_html=True)
    with c2:
        try:
            pr = json.loads(s.Params) if isinstance(s.Params, str) and s.Params else {}
        except Exception:
            pr = {}
        rows = "".join(f"<div class='row'><span>{k}</span><span class='mono'>{v}</span></div>" for k, v in
                       [("CV WAPE", f"{s.CV_WAPE:.3f}%"), (f"Baseline ({s.Baseline_Reference})", f"{s.Baseline_CV_WAPE:.3f}%"),
                        ("Selection score", f"{s.Selection_Score:.3f}" if pd.notna(s.Selection_Score) else "—")] + list(pr.items()))
        st.markdown(f"<div class='card'><div class='l' style='color:{ui.MUTED};font-size:12px'>Selected for {R.TARGET_LONG[tg]}</div>"
                    f"<div style='font-size:21px;font-weight:600;margin:4px 0 8px'>{s.Selected_Model}</div>{rows}"
                    f"<div class='note' style='margin-top:10px'>{ui.esc(s.Reason)}</div></div>", unsafe_allow_html=True)
        st.markdown("<div class='note' style='margin-top:10px'>Rule: a candidate (ML or time-series) is eligible only if its CV WAPE ≤ the best baseline. Eligible models are ranked "
                    "50 % WAPE · 25 % RMSE · 15 % sMAPE · 10 % directional accuracy.</div>", unsafe_allow_html=True)
    base = cv[cv.Kind == "baseline"].WAPE.min()
    el = cv[(cv.Kind != "baseline") & (cv.WAPE <= base + 1e-9)].copy()
    if len(el):
        for col, asc, w in [("WAPE", True, .5), ("RMSE", True, .25), ("sMAPE", True, .15), ("Directional_Accuracy", False, .10)]:
            el[col + " part"] = w * el[col].rank(ascending=asc, method="average") / len(el)
        el["Score"] = el.filter(like=" part").sum(axis=1)
        el = el.sort_values("Score")
        fig = go.Figure()
        for col, c, nm in [("WAPE part", ui.ACCENT, "WAPE · 50%"), ("RMSE part", ui.VIOLET, "RMSE · 25%"), ("sMAPE part", ui.WARN, "sMAPE · 15%"), ("Directional_Accuracy part", ui.POS, "Direction · 10%")]:
            fig.add_trace(go.Bar(y=el.Label, x=el[col], orientation="h", name=nm, marker_color=c))
        fig.update_layout(barmode="stack", title="Selection score of eligible models (lower wins)", height=110 + 36 * len(el), yaxis=dict(autorange="reversed"), hovermode="closest")
        ui.show(fig, "ev_score")
    with st.expander("Full CV table"):
        st.dataframe(cv.drop(columns=["Label"]), hide_index=True, width="stretch")


def _ev_test(B, BT, money):
    tg = _target_pick("ev_test")
    t = test_metrics_with_baseline(B, tg, BT)
    pc = B["per_company"]
    m = {k: v for k, v in zip(["WAPE", "R²", "Direction"], [R.wape(t.actual, t.predicted), np.nan, np.nan])}
    k = st.columns(4)
    ui.kpi(k[0], "Test WAPE (model)", f"{R.wape(t.actual, t.predicted):.2f}%", "", "info")
    if "baseline_pred" in t:
        ui.kpi(k[1], "Test WAPE (baseline)", f"{R.wape(t.actual, t.baseline_pred):.2f}%", t.iloc[0].get("Baseline", "") if "Baseline" in t else "", "info")
    yy = t.actual; r2 = 1 - ((yy - t.predicted) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    ui.kpi(k[2], "R² (pooled)", f"{r2:.3f}", "includes between-company scale", "info")
    da = (np.sign(t.actual - t.previous) == np.sign(t.predicted - t.previous)).mean() * 100
    ui.kpi(k[3], "Directional accuracy", f"{da:.0f}%", "", "info")
    g = t.groupby("target_label").agg(actual=("actual", "sum"), predicted=("predicted", "sum"), idx=("target_idx", "first"),
                                      **({"base": ("baseline_pred", "sum")} if "baseline_pred" in t else {})).sort_values("idx")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g.actual, name="Actual", line=dict(color=ui.TEXT, width=2.4)))
    fig.add_trace(go.Scatter(x=g.index, y=g.predicted, name="Selected model", line=dict(color=TCOL[tg], width=2.2)))
    if "base" in g:
        fig.add_trace(go.Scatter(x=g.index, y=g.base, name="Seasonal baseline", line=dict(color=ui.WARN, width=1.6, dash="dash")))
    fig.update_layout(title=f"{R.TARGET_LONG[tg]}: actual vs predicted, all five companies (test window, model fitted once)", height=360)
    ui.show(fig, "ev_ts")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        rows = []
        for co, gg in t.groupby("Company_Ticker"):
            rows.append({"Company": short(co), "Model WAPE %": R.wape(gg.actual, gg.predicted),
                         "Baseline WAPE %": R.wape(gg.actual, gg.baseline_pred) if "baseline_pred" in gg else np.nan})
        P = pd.DataFrame(rows)
        fig = go.Figure([go.Bar(x=P.Company, y=P["Model WAPE %"], name="Selected model", marker_color=TCOL[tg]),
                         go.Bar(x=P.Company, y=P["Baseline WAPE %"], name="Baseline", marker_color=ui.rgba(ui.WARN, 0.8))])
        fig.update_layout(barmode="group", title="Test WAPE by company", height=330)
        ui.show(fig, "ev_pc")
    with c2:
        t2 = t.assign(Q=t.target_idx % 4 + 1, year=t.target_idx // 4)
        rows = []
        for nm, msk in [("Q1 (year boundary)", t2.Q == 1), ("Q2–Q4 (within year)", t2.Q != 1)]:
            gg = t2[msk]; rows.append({"Segment": nm, "Model": R.wape(gg.actual, gg.predicted), "Baseline": R.wape(gg.actual, gg.baseline_pred) if "baseline_pred" in gg else np.nan})
        Y = pd.DataFrame(rows)
        fig = go.Figure([go.Bar(x=Y.Segment, y=Y.Model, name="Selected model", marker_color=TCOL[tg], text=[f"{v:.0f}%" for v in Y.Model], textposition="outside"),
                         go.Bar(x=Y.Segment, y=Y.Baseline, name="Baseline", marker_color=ui.rgba(ui.WARN, 0.8))])
        fig.update_layout(barmode="group", title="Error by target quarter type", height=330)
        ui.show(fig, "ev_yb")
    st.markdown("<div class='note'>The quarterly data is derived from annual statements, so quarters inside a year are largely pinned by the annual level; "
                "the genuine forecasting challenge is the year boundary (Q4 → Q1). See notebook §B.3 and §F.4.</div>", unsafe_allow_html=True)
    by = t2.groupby("year").apply(lambda g_: pd.Series({"Model": R.wape(g_.actual, g_.predicted),
                                                       "Baseline": R.wape(g_.actual, g_.baseline_pred) if "baseline_pred" in g_ else np.nan}), include_groups=False)
    st.dataframe(by.T.round(1), width="stretch")
    with st.expander("Per-company test metrics (pipeline output)"):
        if pc is not None:
            st.dataframe(pc[pc.Target == tg], hide_index=True, width="stretch")


def _ev_bench(B, BT):
    st.markdown("<div class='note'>All methods are evaluated on the same 100 test rows (2021Q1–2025Q4). Baselines come from the pipeline's own "
                "<span class='mono'>baseline_predictions()</span>. SARIMA/ETS benchmarks are fitted per company on data to 2020Q4 and run forward with fixed parameters "
                "(computed in the notebook). <i>Candidate</i> rows are the pipeline's three time-series candidates, forecast with its own <span class='mono'>fit_full_predict()</span>. Diebold–Mariano tests use absolute errors aggregated over companies per quarter, with the Harvey–Leybourne–Newbold correction.</div>",
                unsafe_allow_html=True)
    rows, dm_rows = [], []
    panel_ = panel()
    pick = _target_pick("ev_bench")
    for tg in [pick]:
        t = B["test"][B["test"].Target == tg].copy()
        cands = {f"Selected: {B['selected'][B['selected'].Target == tg].Selected_Model.iloc[0]}": t.predicted.to_numpy()}
        if panel_ is not None:
            mod, d, feats = panel_
            u = mod.usable(d, feats, tg); te = u[u.target_idx >= mod.qindex(_meta(B)["test_start"])]
            bp = mod.baseline_predictions(d, te, tg)
            key = te[["Company_Ticker", "t_idx"]].reset_index(drop=True)
            for k_, v in bp.items():
                cands[f"Baseline: {k_}"] = t[["Company_Ticker", "t_idx"]].merge(key.assign(v=v), on=["Company_Ticker", "t_idx"], how="left").v.to_numpy()
        if B.get("classical") is not None:
            for nm, g in B["classical"][B["classical"].Target == tg].groupby("Model"):
                cands[nm] = t[["Company_Ticker", "t_idx"]].merge(g, on=["Company_Ticker", "t_idx"], how="left").predicted.to_numpy()
        tsc = ts_candidates_test(B, tg)
        if tsc is not None and not tsc.empty:
            for nm in [c for c in tsc.columns if c not in ("Company_Ticker", "t_idx")]:
                cands[f"Candidate: {nm}"] = t[["Company_Ticker", "t_idx"]].merge(tsc[["Company_Ticker", "t_idx", nm]], on=["Company_Ticker", "t_idx"], how="left")[nm].to_numpy()
        sel = list(cands)[0]
        for nm, p in cands.items():
            rows.append({"Target": tg, "Method": nm, "Test WAPE %": R.wape(t.actual, p)})
            if nm != sel:
                L = t.assign(em=(t.actual - t.predicted).abs(), eb=(t.actual - p).abs()).groupby("target_idx")[["em", "eb"]].sum()
                st_, pv, T = R.dm_hln(L.em.values, L.eb.values)
                dm_rows.append({"Target": tg, "Selected model vs": nm, "ΔWAPE (pp)": R.wape(t.actual, t.predicted) - R.wape(t.actual, p),
                                "DM-HLN": st_, "p-value": pv, "Verdict": ("model better" if st_ < 0 else "alternative better") if pv < 0.05 else "no significant difference"})
    LB = pd.DataFrame(rows).sort_values("Test WAPE %", ascending=False)
    fig = go.Figure(go.Bar(y=LB.Method, x=LB["Test WAPE %"], orientation="h",
                           marker_color=[TCOL[pick] if m.startswith("Selected") else (TS_COL if m.startswith("Candidate") else (ui.ACCENT if ("SARIMA" in m or "ETS" in m) else ui.rgba(ui.MUTED, 0.5))) for m in LB.Method],
                           text=[f"{v:.1f}%" for v in LB["Test WAPE %"]], textposition="outside"))
    fig.update_layout(height=90 + 34 * len(LB), title=f"{R.TARGET_LONG[pick]}: test WAPE by method",
                      hovermode="closest", xaxis=dict(range=[0, LB["Test WAPE %"].max() * 1.15]))
    ui.show(fig, "ev_lb")
    if dm_rows:
        st.dataframe(pd.DataFrame(dm_rows), hide_index=True, width="stretch",
                     column_config={"ΔWAPE (pp)": st.column_config.NumberColumn(format="%+.2f"), "DM-HLN": st.column_config.NumberColumn(format="%.2f"),
                                    "p-value": st.column_config.NumberColumn(format="%.3f")})
    if panel_ is None:
        st.info("Place the dataset and pipeline script in the project folder to add all baselines and significance tests.")


def _ev_uncertainty(B):
    cov = B["coverage"]
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure()
        for lvl, c in [(80, ui.ACCENT), (95, ui.VIOLET)]:
            q = cov[cov["Nominal_%"] == lvl]
            fig.add_trace(go.Bar(x=q.Target, y=q["Coverage_%"], name=f"Observed · {lvl}% interval", marker_color=c, text=[f"{v:.0f}%" for v in q["Coverage_%"]], textposition="outside"))
            fig.add_hline(y=lvl, line=dict(color=c, dash="dot", width=1))
        fig.update_layout(barmode="group", title="Nominal vs observed coverage on the test window", height=340, yaxis=dict(range=[0, 108]))
        ui.show(fig, "ev_cov")
    with c2:
        t = B["test"].assign(year=lambda x: x.target_idx // 4)
        fig = go.Figure()
        for tg in R.TARGETS:
            g = t[t.Target == tg].groupby("year").apply(lambda x: ((x.actual >= x.lo_80) & (x.actual <= x.hi_80)).mean() * 100, include_groups=False)
            fig.add_trace(go.Scatter(x=g.index, y=g.values, name=tg, mode="lines+markers", line=dict(color=TCOL[tg], width=2)))
        fig.add_hline(y=80, line=dict(color=ui.MUTED, dash="dot"))
        fig.update_layout(title="80% interval coverage by test year", height=340, yaxis=dict(range=[-5, 105]), xaxis=dict(dtick=1))
        ui.show(fig, "ev_covy")
    st.markdown("<div class='note'>Intervals are empirical quantiles of walk-forward out-of-fold residuals (development period only). They under-cover in 2022–2023 because "
                "error volatility in the crisis was several times the calibration period's (ARCH effects; notebook §B.6, §G). Adaptive conformal intervals are the recommended next step.</div>",
                unsafe_allow_html=True)


def _ev_explain(B):
    tg = _target_pick("ev_exp")
    n = st.slider("Features shown", 5, 30, 12, key="ev_n")
    imp, shp = B.get("importance"), B.get("shap")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if imp is not None and (imp.Target == tg).any():
            d = imp[imp.Target == tg].nlargest(n, "Importance").iloc[::-1]
            fig = go.Figure(go.Bar(y=d.Feature, x=d.Importance, orientation="h", marker_color=TCOL[tg],
                                   error_x=dict(type="data", array=d.Importance_STD, color=ui.MUTED, thickness=1)))
            fig.update_layout(title="Permutation importance (Δ MAE in target space)", height=90 + 24 * len(d), hovermode="closest")
            ui.show(fig, "ev_perm")
    with c2:
        if shp is not None and (shp.Target == tg).any():
            d = shp[shp.Target == tg].nlargest(n, "MeanAbsSHAP").iloc[::-1]
            fig = go.Figure(go.Bar(y=d.Feature, x=d.MeanAbsSHAP, orientation="h", marker_color=ui.rgba(TCOL[tg], 0.75)))
            fig.update_layout(title="Mean |SHAP|", height=90 + 24 * len(d), hovermode="closest")
            ui.show(fig, "ev_shap")
        else:
            k_ = B["selected"][B["selected"].Target == tg].Kind.iloc[0]
            msg = ("This target uses a per-company time-series model, which has no feature inputs, so feature importance and SHAP do not apply." if is_ts(k_) else
                   "This target uses a seasonal baseline, which has no feature inputs, so feature importance and SHAP do not apply." if k_ == "baseline" else
                   "SHAP is computed for tree models only; this target uses a linear model, so its standardised coefficients and the permutation importance are the explanation.")
            st.markdown(f"<div class='card note'>{msg}</div>", unsafe_allow_html=True)
    st.markdown("<div class='note'>Model explanations, not causal effects. Seasonality and own momentum dominate every target; sector growth is the strongest non-calendar driver of EBIT and PAT.</div>",
                unsafe_allow_html=True)


def _ev_tuning(B):
    ts, picks = B.get("tuning_search"), B.get("rolling_picks")
    if ts is None:
        st.info("Run the notebook (Part E) to populate the hyperparameter-search evidence."); return
    S = ts[ts.curve == "search"] if "curve" in ts else ts
    st.markdown("<div class='note'>63 configurations per target were scored by walk-forward CV on development data only. Test WAPE is shown afterwards as an audit; "
                "it was never used to choose anything.</div>", unsafe_allow_html=True)
    tg = _target_pick("ev_tune_t")
    fam = {"Lasso": ui.POS, "Ridge": ui.ACCENT, "Extra Trees": ui.VIOLET, "Random Forest": ui.WARN, "HistGradientBoosting": ui.ROSE}
    g = S[S.Target == tg]; fig = go.Figure()
    for f_, gg in g.groupby("Model"):
        fig.add_trace(go.Scatter(x=gg.CV_WAPE, y=gg.Test_WAPE, mode="markers", name=f_, marker=dict(color=fam.get(f_, ui.MUTED), size=8),
                                 text=gg.Params.map(_plabel_params), hovertemplate="%{text}<br>CV %{x:.2f}% · test %{y:.2f}%<extra>" + f_ + "</extra>"))
    s_ = B["selected"][B["selected"].Target == tg].iloc[0]; tt = B["test"][B["test"].Target == tg]
    fig.add_trace(go.Scatter(x=[s_.CV_WAPE], y=[R.wape(tt.actual, tt.predicted)], mode="markers", marker=dict(symbol="star", size=18, color=ui.TEXT), name="Pipeline choice"))
    from scipy import stats as _st
    rho = _st.spearmanr(g.CV_WAPE, g.Test_WAPE).statistic
    fig.update_layout(height=400, title=f"{R.TARGET_LONG[tg]}: CV WAPE vs test WAPE for every configuration (Spearman ρ = {rho:.2f})", hovermode="closest",
                      xaxis_title="Walk-forward CV WAPE % (development)", yaxis_title="Test WAPE % (audit only)")
    ui.show(fig, "ev_tune")
    rows = []
    for tg in R.TARGETS:
        g = S[S.Target == tg]; b = g.loc[g.CV_WAPE.idxmin()]; s = B["selected"][B["selected"].Target == tg].iloc[0]
        rows.append({"Target": tg, "Pipeline best CV %": s.CV_WAPE, "Wide-search best CV %": b.CV_WAPE, "CV gain (pp)": s.CV_WAPE - b.CV_WAPE,
                     "Wide-search winner": f"{b.Model}{_plabel_params(b.Params)}", "Its test WAPE %": b.Test_WAPE})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["Pipeline best CV %", "Wide-search best CV %", "CV gain (pp)", "Its test WAPE %"]})
    if picks is not None:
        ui.section("Selection stability", "the full selection procedure re-run at each test year on all data available before it")
        st.dataframe(picks.pivot(index="Year", columns="Target", values="Re-selected model")[R.TARGETS], width="stretch")
    stab = ""
    if picks is not None:
        parts = []
        for tg_ in R.TARGETS:
            pk = picks[picks.Target == tg_]
            if len(pk):
                top = pk["Re-selected model"].value_counts()
                parts.append(f"{tg_}: {top.index[0]} in {int(top.iloc[0])} of {len(pk)} years")
        stab = " Selection stability — " + "; ".join(parts) + "."
    st.markdown("<div class='note'>Conclusion: tuning matters at the level of model family and regularisation; finer tuning improves CV by less than fold-to-fold noise "
                f"and transfers poorly to the test window.{stab}</div>", unsafe_allow_html=True)


# ======================================================================================== model lab
def page_lab(money):
    B = outputs()
    if B is None:
        no_outputs(); return
    M = _meta(B)
    ui.page_title("Research model", "Model lab",
                  "Probe the deployed research models: shift a company's input drivers and watch the next-quarter forecast respond, or review the run configuration and re-run the pipeline.")
    tab1, tab2 = st.tabs(["Driver sensitivity", "Run & lineage"])
    with tab1:
        _lab_sensitivity(B, M, money)
    with tab2:
        _lab_lineage(B, M)


@st.cache_resource(show_spinner=False)
def _load_model(path: str, sig: str):
    import joblib
    return joblib.load(path)


def _lab_sensitivity(B, M, money):
    p_ = panel()
    if p_ is None:
        st.info("The dataset and pipeline script are needed in the project folder."); return
    mod, d, feats = p_
    c1, c2 = st.columns(2)
    tg = c1.segmented_control("Target", R.TARGETS, default="EBIT", key="lab_t") or "EBIT"
    sel_row = B["selected"][B["selected"].Target == tg].iloc[0]
    if sel_row.Kind == "baseline":
        st.info("This target uses a seasonal baseline — there is no learned model to probe."); return
    if is_ts(sel_row.Kind):
        st.info(f"This target uses a per-company time-series model ({sel_row.Selected_Model}). It forecasts from each company's own history and has no feature drivers to shift."); return
    want = f"{tg}_{str(sel_row.Selected_Model).replace(' ', '_')}_final.joblib"
    mp = next((m for m in B["models"] if Path(m).name == want), None)
    if mp is None:
        st.warning("Saved model not found."); return
    bundle = _load_model(mp, R.signature(Path(mp))); pipe = bundle["pipeline"]; F = bundle.get("features", feats)
    cos = sorted(d.Company_Ticker.unique())
    co = c2.selectbox("Company", cos, format_func=short, key="lab_co")
    latest = int(d.t_idx.max()); launch = mod.usable(d, F, tg, require_target=False)
    row = launch[(launch.t_idx == latest) & (launch.Company_Ticker == co)].iloc[[0]]
    raw = mod.TARGETS[tg]["raw"]; base_v = float(row[raw].iloc[0]); turn = float(row.Turnover.iloc[0]); mode = mod.TARGETS[tg]["mode"]
    to_level = (lambda z: base_v * np.exp(np.clip(z, -3, 3))) if mode == "log_growth" else (lambda z: base_v + z * turn)
    stds = d[F].std(numeric_only=True)
    imp = B.get("importance")
    ranked = imp[imp.Target == tg].sort_values("Importance", ascending=False).Feature.tolist() if imp is not None else list(F)
    cand = [f for f in ranked if f in F and not f.startswith(("company_", "target_Q")) and np.isfinite(stds.get(f, np.nan)) and stds[f] > 0]
    drivers = st.multiselect("Drivers", cand, default=cand[:5], max_selections=8, key=f"lab_d_{tg}")
    x0 = row[F].copy(); f0 = float(to_level(pipe.predict(x0)[0])); x1 = x0.copy()
    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        for f in drivers:
            k = st.slider(f, -3.0, 3.0, 0.0, 0.25, key=f"lab_{tg}_{co}_{f}", help=f"current {float(x0[f].iloc[0]):.4g}; 1σ = {stds[f]:.4g}")
            if k:
                x1[f] = float(x0[f].iloc[0]) + k * float(stds[f])
        f1 = float(to_level(pipe.predict(x1)[0]))
    with c2:
        k = st.columns(3)
        ui.kpi(k[0], f"Latest ({M['origin']})", money(base_v))
        ui.kpi(k[1], f"Model forecast ({M['fq']})", money(f0), f"{(f0/base_v-1)*100:+.1f}%" if base_v else "", "info")
        ui.kpi(k[2], "With shocked drivers", money(f1), f"{(f1/f0-1)*100:+.1f}% vs model" if f0 else "", "warn" if f1 < f0 else "good")
        pool = cand[:12]; lo, hi = [], []
        for f in pool:
            v = float(x0[f].iloc[0]); xl, xh = x0.copy(), x0.copy(); xl[f] = v - stds[f]; xh[f] = v + stds[f]
            lo.append(float(to_level(pipe.predict(xl)[0]))); hi.append(float(to_level(pipe.predict(xh)[0])))
        tor = pd.DataFrame({"f": pool, "lo": lo, "hi": hi}); tor["span"] = (tor.hi - tor.lo).abs(); tor = tor.sort_values("span")
        fig = go.Figure([go.Bar(y=tor.f, x=tor.lo - f0, base=f0, orientation="h", name="−1σ", marker_color=ui.NEG),
                         go.Bar(y=tor.f, x=tor.hi - f0, base=f0, orientation="h", name="+1σ", marker_color=ui.POS)])
        fig.add_vline(x=f0, line=dict(color=ui.TEXT, dash="dot"))
        fig.update_layout(barmode="overlay", title="Sensitivity: forecast at ±1σ of each driver", height=110 + 28 * len(tor), hovermode="closest")
        ui.show(fig, "lab_tor")
    st.markdown(f"<div class='note'>Model file <span class='mono'>{Path(mp).name}</span>, trained through {bundle.get('trained_through_origin', '—')}. "
                "Sensitivities describe the model, not causal effects; tree models respond in steps and saturate outside the training range.</div>", unsafe_allow_html=True)


def _lab_lineage(B, M):
    meta = B.get("meta") or {}
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        rows = "".join(f"<div class='row'><span>{a}</span><span class='mono'>{b}</span></div>" for a, b in [
            ("Rows / companies", f"{meta.get('rows', '—')} / {meta.get('companies', '—')}"), ("Features", M["features"]),
            ("Development targets ≤", M["dev_end"]), ("Test targets ≥", M["test_start"]), ("Walk-forward folds × window", f"{M['folds']} × {M['window']} quarters"),
            ("Candidates", (lambda c: f"{len(c)} ({sum(not str(x.get('kind', '')).startswith('ts_') for x in c)} ML + {sum(str(x.get('kind', '')).startswith('ts_') for x in c)} time-series)")(meta.get("candidates")) if meta.get("candidates") else "—"),
            ("Primary metric", meta.get("primary_metric", "WAPE")), ("Seed", meta.get("seed", "—")), ("Forecast", f"{M['origin']} → {M['fq']}")])
        st.markdown(f"<div class='card'>{rows}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='note' style='margin-top:8px'>{ui.esc(meta.get('information_policy', ''))}</div>", unsafe_allow_html=True)
    with c2:
        out = Path(B["root"])
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted((out / "tables").glob("*.csv")):
                zf.write(p, f"tables/{p.name}")
            for n in ("metadata.json", "dashboard_data.json", "model_development_summary.txt"):
                if (out / n).exists():
                    zf.write(out / n, n)
        st.download_button("Download all model tables (.zip)", buf.getvalue(), "research_model_outputs.zip", width="stretch")
        pp, dp = R.pipeline_path(), R.dataset_path()
        fast = st.checkbox("FAST_MODE (smaller grid)", value=False)
        if st.button("Re-run the pipeline", type="primary", disabled=pp is None or dp is None, width="stretch"):
            env = dict(os.environ, DATA_PATH=str(dp), OUTPUT_DIR=str(out), FAST_MODE="1" if fast else "0")
            with st.spinner("Running the pipeline (≈ 2–3 minutes)…"):
                proc = subprocess.run([sys.executable, str(pp)], env=env, cwd=str(pp.parent), capture_output=True, text=True)
            st.code((proc.stdout or "")[-4000:] + ("\n" + proc.stderr[-2000:] if proc.returncode else ""), language=None)
            if proc.returncode == 0:
                st.cache_data.clear(); st.cache_resource.clear(); st.success("Done. Outputs reloaded.")
    if B.get("summary_txt"):
        with st.expander("Pipeline execution summary"):
            st.code(B["summary_txt"], language=None)
    if B.get("plots"):
        with st.expander("Static plots written by the pipeline"):
            cols = st.columns(3)
            for i, p in enumerate(B["plots"]):
                cols[i % 3].image(p, caption=Path(p).name)


# ======================================================================================== research panel for one listed company
def research_company(ticker: str, money, show_history=True):
    """Research-model forecast and track record for one listed company (used on the company Forecast page)."""
    B = outputs()
    if B is None:
        st.info("Pipeline outputs not found."); return
    M = _meta(B); BT = baseline_test(B)
    fc = B["forecasts"][B["forecasts"].Company_Ticker == ticker]
    k = st.columns(3)
    for col, tg in zip(k, R.TARGETS):
        f = fc[fc.Target == tg]
        if len(f):
            f = f.iloc[0]
            ui.kpi(col, f"{R.TARGET_LONG[tg]} · {M['fq']} ({f.Model})", money(f.Forecast), f"{f['Change_%']:+.1f}% vs {M['origin']}",
                   "good" if f["Change_%"] > 0 else "bad", f"80%: {money(f.lo80)} – {money(f.hi80)}")
    tg = st.segmented_control("Series", R.TARGETS, default="Turnover", key=f"rc_t_{ticker}") or "Turnover"
    lq = R.load_listed(); h = lq[lq.Company_Ticker == ticker].sort_values(["Year", "Quarter"])
    h = h.assign(label=h.Year.astype(str) + "Q" + h.Quarter.astype(str))
    raw = R.TARGET_RAW[tg]
    t = test_metrics_with_baseline(B, tg, BT); t = t[t.Company_Ticker == ticker].sort_values("target_idx")
    fig = go.Figure()
    hh = h[h.Year >= 2014]
    fig.add_trace(go.Scatter(x=hh.label, y=hh[raw], name="Actual", line=dict(color=ui.TEXT, width=2)))
    if len(t):
        xs = t.target_label.tolist()
        fig.add_trace(go.Scatter(x=xs + xs[::-1], y=list(t.hi_80) + list(t.lo_80)[::-1], fill="toself", mode="lines", line=dict(width=0),
                                 fillcolor=ui.rgba(TCOL[tg], 0.18), name="80% interval (test)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=t.predicted, name="Research model (test, fitted to 2020)", line=dict(color=TCOL[tg], width=2)))
        if "baseline_pred" in t:
            fig.add_trace(go.Scatter(x=xs, y=t.baseline_pred, name="Seasonal baseline", line=dict(color=ui.WARN, width=1.4, dash="dash")))
    f = fc[fc.Target == tg]
    if len(f):
        f = f.iloc[0]
        fig.add_trace(go.Scatter(x=[M["origin"], M["fq"], M["fq"], M["origin"]], y=[f.Latest, f.hi80, f.lo80, f.Latest], fill="toself", mode="lines",
                                 line=dict(width=0), fillcolor=ui.rgba(TCOL[tg], 0.3), name=f"{M['fq']} 80% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[M["origin"], M["fq"]], y=[f.Latest, f.Forecast], mode="lines+markers", line=dict(color=TCOL[tg], dash="dot", width=2),
                                 marker=dict(size=[0, 9]), name=f"{M['fq']} forecast"))
    if raw == "net_profit":
        fig.add_hline(y=0, line=dict(color=ui.MUTED, width=1))
    fig.update_layout(title=f"{R.TARGET_LONG[tg]}: history, test-window track record and next-quarter forecast", height=380)
    ui.show(fig, f"rc_fig_{ticker}")
    if len(t):
        mw = R.wape(t.actual, t.predicted); bw = R.wape(t.actual, t.baseline_pred) if "baseline_pred" in t else np.nan
        cov = ((t.actual >= t.lo_80) & (t.actual <= t.hi_80)).mean() * 100
        da = (np.sign(t.actual - t.previous) == np.sign(t.predicted - t.previous)).mean() * 100
        k = st.columns(4)
        ui.kpi(k[0], "Test WAPE · this company", f"{mw:.1f}%", f"baseline {bw:.1f}%" if np.isfinite(bw) else "", "good" if np.isfinite(bw) and mw < bw else "warn")
        ui.kpi(k[1], "Direction correct", f"{da:.0f}%", "of 20 test quarters", "info")
        ui.kpi(k[2], "80% interval coverage", f"{cov:.0f}%", "nominal 80%", "good" if cov >= 70 else "warn")
        ui.kpi(k[3], "Panel model", B["selected"][B["selected"].Target == tg].Selected_Model.iloc[0], "one model for all five companies", "info", text=True)
    st.markdown("<div class='note'>The research model is a panel model trained on all five companies with walk-forward selection (see Sector → Model evidence). "
                "Its test predictions come from a single fit on data to 2020Q4, so 2022–2025 errors include the crisis it never saw.</div>", unsafe_allow_html=True)
