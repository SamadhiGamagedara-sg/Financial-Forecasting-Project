"""Visual system: CSS, Plotly template and small HTML components."""
from __future__ import annotations

import html as _html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG, SURFACE, SURFACE2, LINE = "#0B0F17", "#111723", "#161E2D", "#1F2838"
TEXT, MUTED, FAINT = "#E8ECF4", "#8E98AC", "#5D6679"
ACCENT, POS, WARN, NEG, VIOLET, ROSE = "#6E93F7", "#3DC48C", "#EDB548", "#EE6B6B", "#9B87F5", "#E58AB4"
SERIES = [ACCENT, POS, WARN, VIOLET, ROSE, "#4FC3D9", "#C9A86A"]
TONE = {"good": POS, "ok": ACCENT, "warn": WARN, "bad": NEG, "neutral": MUTED, "info": ACCENT}


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"


pio.templates["fi"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=SERIES,
    font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=TEXT, size=12.5),
    title=dict(font=dict(size=14, color=TEXT), x=0.012, xanchor="left", y=0.975, yanchor="top"),
    xaxis=dict(gridcolor="rgba(142,152,172,0.08)", linecolor=LINE, zerolinecolor="rgba(142,152,172,0.25)", tickfont=dict(color=MUTED), automargin=True,
               nticks=9, tickangle=0),
    yaxis=dict(gridcolor="rgba(142,152,172,0.08)", linecolor=LINE, zerolinecolor="rgba(142,152,172,0.25)", tickfont=dict(color=MUTED), automargin=True),
    legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11.5)),
    hoverlabel=dict(bgcolor=SURFACE2, bordercolor=LINE, font=dict(color=TEXT, family="Inter")),
    margin=dict(l=10, r=10, t=78, b=10), hovermode="x unified"))
pio.templates.default = "fi"
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"]}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, .stApp, [class*="css"] {{ font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: {BG}; color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
section[data-testid="stSidebar"] {{ background: #0D121C; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.015em; }}
.mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
.eyebrow {{ color: {ACCENT}; font-size: 11px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; }}
.ptitle {{ font-size: 26px; font-weight: 700; margin: 4px 0 4px 0; color: {TEXT}; }}
.psub {{ color: {MUTED}; font-size: 14px; margin: 0 0 18px 0; max-width: 820px; line-height: 1.5; }}
.brand {{ display:flex; gap:10px; align-items:center; margin: 0 0 18px 2px; }}
.brand .mark {{ width: 28px; height: 28px; border-radius: 8px; background: linear-gradient(135deg, {ACCENT}, {VIOLET}); }}
.brand .name {{ font-weight: 700; font-size: 14.5px; line-height: 1.1; }}
.brand .tag {{ color: {MUTED}; font-size: 11.5px; }}
.kpi {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 14px 16px 12px; height: 100%; }}
.kpi .l {{ color: {MUTED}; font-size: 12px; font-weight: 500; }}
.kpi .v {{ font-family: 'IBM Plex Mono', monospace; font-size: 23px; font-weight: 500; margin: 6px 0 2px; color: {TEXT}; }}
.kpi .d {{ font-size: 12px; }}
.kpi .f {{ color: {FAINT}; font-size: 11.5px; margin-top: 2px; }}
.card {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 16px 18px; }}
.sec {{ font-size: 15px; font-weight: 600; margin: 26px 0 10px 0; color: {TEXT}; }}
.sec small {{ color: {MUTED}; font-weight: 400; font-size: 12.5px; margin-left: 8px; }}
.item {{ display:flex; gap: 12px; padding: 11px 2px; border-bottom: 1px solid {LINE}; }}
.item:last-child {{ border-bottom: 0; }}
.dot {{ width: 8px; height: 8px; border-radius: 50%; margin-top: 7px; flex: 0 0 8px; }}
.item .t {{ font-weight: 600; font-size: 13.8px; }}
.item .x {{ color: {MUTED}; font-size: 13px; margin-top: 2px; line-height: 1.45; }}
.item .k {{ color: {FAINT}; font-size: 12px; margin-top: 4px; }}
.pill {{ display:inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }}
.score {{ font-family: 'IBM Plex Mono', monospace; font-size: 44px; font-weight: 500; line-height: 1; }}
.bar {{ height: 6px; background: {SURFACE2}; border-radius: 4px; overflow: hidden; margin-top: 6px; }}
.bar > div {{ height: 100%; border-radius: 4px; }}
.row {{ display:flex; justify-content: space-between; align-items: center; font-size: 13px; padding: 7px 0; }}
.row span:first-child {{ color: {MUTED}; }}
.step {{ display:flex; gap: 12px; align-items:flex-start; }}
.step .n {{ width: 24px; height: 24px; border-radius: 50%; border: 1px solid {LINE}; color: {ACCENT}; font-size: 12px; font-weight: 600;
            display:flex; align-items:center; justify-content:center; flex: 0 0 24px; }}
.note {{ color: {MUTED}; font-size: 12.5px; line-height: 1.5; }}
div[data-testid="stPlotlyChart"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 8px 6px 2px; }}
div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {{ border: 1px solid {LINE}; border-radius: 10px; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 14px; }}
div[data-testid="stExpander"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px; }}
div[data-testid="stFileUploaderDropzone"] {{ background: {SURFACE}; border: 1px dashed #2C3850; border-radius: 12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 18px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: 8px 2px; background: transparent; }}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {{ background: {ACCENT}; border: 0; color: #0A0F1A; font-weight: 600; }}
footer {{ visibility: hidden; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(s) -> str:
    return _html.escape(str(s))


def page_title(eyebrow: str, title: str, sub: str = ""):
    st.markdown(f"<div class='eyebrow'>{esc(eyebrow)}</div><div class='ptitle'>{esc(title)}</div>"
                + (f"<div class='psub'>{esc(sub)}</div>" if sub else ""), unsafe_allow_html=True)


def section(title: str, small: str = ""):
    st.markdown(f"<div class='sec'>{esc(title)}" + (f"<small>{esc(small)}</small>" if small else "") + "</div>", unsafe_allow_html=True)


def kpi(col, label: str, value: str, delta: str = "", tone: str = "neutral", foot: str = "", text: bool = False):
    c = TONE.get(tone, MUTED)
    vstyle = " style=\"font-family:Inter,sans-serif;font-size:16px;font-weight:600;line-height:1.3\"" if text else ""
    col.markdown(f"<div class='kpi'><div class='l'>{esc(label)}</div><div class='v'{vstyle}>{esc(value)}</div>"
                 + (f"<div class='d' style='color:{c}'>{esc(delta)}</div>" if delta else "")
                 + (f"<div class='f'>{esc(foot)}</div>" if foot else "") + "</div>", unsafe_allow_html=True)


def pill(text: str, tone: str = "neutral") -> str:
    c = TONE.get(tone, MUTED)
    return f"<span class='pill' style='color:{c};background:{rgba(c,0.12)};border:1px solid {rgba(c,0.35)}'>{esc(text)}</span>"


def items(lst, show_area=True, empty="Nothing to report.") -> str:
    if not lst:
        return f"<div class='note'>{esc(empty)}</div>"
    out = []
    for it in lst:
        c = TONE.get(it.get("tone", "neutral"), MUTED)
        if "priority" in it:
            c = {"High": NEG, "Medium": WARN, "Low": ACCENT}[it["priority"]]
        head = (pill(it["priority"], {"High": "bad", "Medium": "warn", "Low": "info"}[it["priority"]]) + " " if "priority" in it else "")
        area = f"<span style='color:{FAINT};font-size:11.5px;margin-left:6px'>{esc(it.get('area',''))}</span>" if show_area else ""
        kpi_ = f"<div class='k'>Target: {esc(it['kpi'])}</div>" if it.get("kpi") else ""
        out.append(f"<div class='item'><div class='dot' style='background:{c}'></div><div><div class='t'>{head}{esc(it['title'])}{area}</div>"
                   f"<div class='x'>{esc(it.get('detail',''))}</div>{kpi_}</div></div>")
    return "<div class='card' style='padding:4px 16px'>" + "".join(out) + "</div>"


def show(fig, key=None, height=None):
    if height:
        fig.update_layout(height=height)
    has_title = bool(fig.layout.title and fig.layout.title.text)
    n_named = sum(1 for t in fig.data if getattr(t, "showlegend", None) is not False and getattr(t, "name", None))
    if not has_title and fig.layout.margin.t is None:
        fig.update_layout(margin=dict(t=46 if n_named > 1 else 16))
    st.plotly_chart(fig, config=CONFIG, theme=None, key=key)


def bar_html(score: float, color: str) -> str:
    w = 0 if score != score else max(0, min(100, score))
    return f"<div class='bar'><div style='width:{w:.0f}%;background:{color}'></div></div>"
