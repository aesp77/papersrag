"""House style, verbatim from the streamlit-polish skill (aesp77/skills).

Do not restyle here: change the skill, then re-copy. Sections: CSS
injection (§4), page header (§5), Plotly templates (§6), number formatting
(§7), custom components (§8).
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

import streamlit as st  # noqa: E402


def inject_house_style() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #0E1116;
  --panel: #161A21;
  --panel-2: #1E232C;
  --border: #262C36;
  --text: #E6E8EB;
  --text-dim: #8A929E;
  --accent: #E8A317;
  --pos: #3DB47A;
  --neg: #E06C5B;
}

@media (prefers-color-scheme: light) {
  :root {
    --bg: #F7F7F5;
    --panel: #FFFFFF;
    --panel-2: #F0F0ED;
    --border: #DFDFD9;
    --text: #1A1D22;
    --text-dim: #6B7280;
    --accent: #B8820F;
    --pos: #1E7E4F;
    --neg: #B94A3C;
  }
}

html, body, [class*="css"] {
  font-family: 'IBM Plex Sans', sans-serif;
  color: var(--text);
  background: var(--bg);
}

/* tighten default padding */
.block-container {
  padding-top: 1.2rem;
  padding-bottom: 1.2rem;
  padding-left: 2rem;
  padding-right: 2rem;
}

/* st.metric -> bordered panel, mono numerics, uppercase dim label */
[data-testid="stMetric"] {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 0;
  padding: 14px 16px;
}
[data-testid="stMetricLabel"] {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim);
  font-weight: 500;
}
[data-testid="stMetricValue"] {
  font-family: 'IBM Plex Mono', monospace;
  font-feature-settings: "tnum";
  font-size: 22px;
  font-weight: 500;
  color: var(--text);
}
[data-testid="stMetricDelta"] {
  font-family: 'IBM Plex Mono', monospace;
  font-feature-settings: "tnum";
  font-size: 12px;
}

/* tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0;
  border-bottom: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
  background: transparent;
  border: none;
  border-radius: 0;
  padding: 8px 14px;
  font-size: 13px;
  color: var(--text-dim);
}
.stTabs [aria-selected="true"] {
  color: var(--text);
  border-bottom: 2px solid var(--accent);
}

/* tables / dataframes */
[data-testid="stTable"] table,
[data-testid="stDataFrame"] table {
  font-family: 'IBM Plex Mono', monospace;
  font-feature-settings: "tnum";
  font-size: 13px;
  border-collapse: collapse;
}
[data-testid="stTable"] thead th,
[data-testid="stDataFrame"] thead th {
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 11px;
  color: var(--text-dim);
  font-family: 'IBM Plex Sans', sans-serif;
  border-bottom: 1px solid var(--border);
  background: transparent;
}
[data-testid="stTable"] tbody tr,
[data-testid="stDataFrame"] tbody tr {
  border-bottom: 1px solid var(--border);
}
[data-testid="stTable"] tbody tr:hover,
[data-testid="stDataFrame"] tbody tr:hover {
  background: var(--panel-2);
}
[data-testid="stTable"] td.numeric,
[data-testid="stDataFrame"] td.numeric {
  text-align: right;
}

/* sidebar — lighter weight than main pane */
[data-testid="stSidebar"] {
  background: var(--panel);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * {
  font-size: 13px;
}

/* header bar fix */
[data-testid="stHeader"] {
  background: var(--bg);
  border-bottom: 1px solid var(--border);
}

/* visible focus rings (accessibility) */
button:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
[role="tab"]:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}

/* kill default radius on buttons / inputs */
.stButton > button,
.stDownloadButton > button,
[data-baseweb="input"] input,
[data-baseweb="select"] {
  border-radius: 0 !important;
}
.stButton > button {
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--text);
  font-size: 13px;
}
.stButton > button:hover {
  background: var(--panel-2);
  border-color: var(--accent);
  color: var(--text);
}
</style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "", status: str = "live") -> None:
    """Top-of-page header: title + subtitle + status strip."""
    dot = {"live": "var(--pos)", "stale": "var(--accent)", "down": "var(--neg)"}[status]
    st.markdown(
        f"""
<div style="border-bottom:1px solid var(--border);padding-bottom:10px;margin-bottom:18px;">
  <div style="display:flex;align-items:center;gap:10px;">
    <span style="display:inline-block;width:6px;height:6px;border-radius:50%;background:{dot};"></span>
    <span style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-dim);">{status}</span>
  </div>
  <div style="font-size:22px;font-weight:600;margin-top:4px;">{title}</div>
  <div style="font-size:13px;color:var(--text-dim);">{subtitle}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


HOUSE_DARK = go.layout.Template(
    layout=dict(
        paper_bgcolor="#161A21",
        plot_bgcolor="#0E1116",
        font=dict(family="IBM Plex Sans, sans-serif", color="#E6E8EB", size=12),
        colorway=[
            "#E8A317",  # amber (accent)
            "#5FA8A0",  # muted teal
            "#6E8FB8",  # muted blue
            "#9B7FB8",  # muted purple
            "#7FB089",  # muted green
            "#C8745F",  # muted red
        ],
        xaxis=dict(
            gridcolor="#262C36",
            zerolinecolor="#262C36",
            linecolor="#262C36",
            tickfont=dict(family="IBM Plex Mono, monospace", size=11),
        ),
        yaxis=dict(
            gridcolor="#262C36",
            zerolinecolor="#262C36",
            linecolor="#262C36",
            showgrid=True,
            tickfont=dict(family="IBM Plex Mono, monospace", size=11),
        ),
        legend=dict(
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="#262C36",
            borderwidth=1,
        ),
        margin=dict(l=48, r=24, t=36, b=40),
        hoverlabel=dict(
            bgcolor="#161A21",
            bordercolor="#262C36",
            font=dict(family="IBM Plex Mono, monospace", size=12, color="#E6E8EB"),
        ),
    )
)
pio.templates["house_dark"] = HOUSE_DARK
pio.templates.default = "house_dark"

# Sequential single-hue amber ramp (heatmaps, surfaces):
HOUSE_AMBER_SEQ = [
    [0.00, "#1E232C"],
    [0.25, "#5C4514"],
    [0.50, "#8A6A1B"],
    [0.75, "#B8820F"],
    [1.00, "#E8A317"],
]

HOUSE_LIGHT = go.layout.Template(
    layout=dict(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F7F7F5",
        font=dict(family="IBM Plex Sans, sans-serif", color="#1A1D22", size=12),
        colorway=["#B8820F", "#3F7E78", "#4F6E91", "#7B5F94", "#5C8A66", "#A85844"],
        xaxis=dict(gridcolor="#DFDFD9", zerolinecolor="#DFDFD9", linecolor="#DFDFD9"),
        yaxis=dict(gridcolor="#DFDFD9", zerolinecolor="#DFDFD9", linecolor="#DFDFD9"),
    )
)
pio.templates["house_light"] = HOUSE_LIGHT


def fmt_bps(x: float) -> str:
    return f"{x*1e4:+,.1f} bps"

def fmt_pct(x: float, dp: int = 2) -> str:
    return f"{x*100:+.{dp}f}%"

def fmt_ccy(x: float, ccy: str = "USD", dp: int = 0) -> str:
    sym = {"USD": "$", "EUR": "€", "GBP": "£"}.get(ccy, "")
    sign = "-" if x < 0 else ""
    return f"{sign}{sym}{abs(x):,.{dp}f}"

def fmt_num(x: float, dp: int = 0) -> str:
    """Tables: 12,500,000 — never 1.25e7."""
    return f"{x:,.{dp}f}"

def fmt_sci(x: float, dp: int = 3) -> str:
    """Scientific — for tiny model coefficients only."""
    return f"{x:.{dp}e}"


def kpi_strip(items: list[tuple[str, str, str]]) -> None:
    """items = [(label, value, delta), ...]; delta starts with '+' or '-' or ''."""
    cells = ""
    for label, value, delta in items:
        delta_color = "var(--pos)" if delta.startswith("+") else "var(--neg)" if delta.startswith("-") else "var(--text-dim)"
        cells += f"""
        <div style="border:1px solid var(--border);padding:14px 16px;background:var(--panel);">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-dim);">{label}</div>
          <div style="font-family:'IBM Plex Mono',monospace;font-feature-settings:'tnum';font-size:22px;font-weight:500;margin-top:4px;">{value}</div>
          <div style="font-family:'IBM Plex Mono',monospace;font-feature-settings:'tnum';font-size:12px;color:{delta_color};">{delta}</div>
        </div>"""
    st.markdown(
        f'<div style="display:grid;grid-template-columns:repeat({len(items)},1fr);gap:0;border:1px solid var(--border);">{cells}</div>',
        unsafe_allow_html=True,
    )


def status_pill(label: str, state: str = "ok") -> str:
    color = {"ok": "var(--pos)", "warn": "var(--accent)", "err": "var(--neg)"}[state]
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;'
        f'border:1px solid {color};padding:2px 8px;font-size:11px;'
        f'text-transform:uppercase;letter-spacing:0.08em;color:{color};">'
        f'<span style="width:6px;height:6px;border-radius:50%;background:{color};"></span>'
        f'{label}</span>'
    )


def log_block(lines: list[str], height: int = 240) -> None:
    body = "\n".join(lines)
    st.markdown(
        f'<pre style="background:var(--panel);border:1px solid var(--border);'
        f'padding:12px;font-family:\'IBM Plex Mono\',monospace;font-size:12px;'
        f'color:var(--text);max-height:{height}px;overflow:auto;margin:0;">{body}</pre>',
        unsafe_allow_html=True,
    )
