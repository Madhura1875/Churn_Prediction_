"""
theme.py - visual layer for the churn dashboard.
Put this file next to app.py. It replaces the inline CSS, hero banner, kpi_row and show_chart.
"""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK, MUTED, LINE = "#16302f", "#5b6f6e", "#dbe6e4"
TEAL, AMBER, RED, GREEN, VIOLET = "#0f766e", "#d97706", "#c2362f", "#2f855a", "#6d4fc2"
PALETTE = [TEAL, AMBER, VIOLET, RED, "#0ea5e9", "#84a321"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea {{font-family: 'Inter', sans-serif !important;}}
.stApp {{background: #f4f8f7;}}
.block-container {{padding-top: 3.6rem !important; padding-bottom: 2.5rem; max-width: 1360px;}}
header[data-testid="stHeader"] {{background: transparent;}}
#MainMenu, footer {{visibility: hidden;}}

/* ---- hero ---- */
.hero {{background: {INK}; border-radius: 14px; padding: 26px 32px; margin-bottom: 18px;
        display: flex; justify-content: space-between; align-items: center; gap: 24px; flex-wrap: wrap;}}
.hero h1 {{color: #fff !important; font-size: 1.7rem; font-weight: 700; margin: 0 0 4px 0; padding: 0; letter-spacing: -0.01em;}}
.hero p {{color: #a9c7c3 !important; margin: 0; font-size: .95rem; max-width: 620px;}}
.hero .chips {{display: flex; gap: 8px; flex-wrap: wrap;}}
.chip {{border: 1px solid rgba(255,255,255,.22); color: #d3e8e5; border-radius: 6px; padding: 4px 10px; font-size: .78rem;}}

/* ---- KPI cards ---- */
.kpi {{background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 14px 18px 12px 18px;
       border-left: 4px solid var(--tone, {TEAL}); height: 100%;}}
.kpi .k {{font-size: .82rem; color: {MUTED}; font-weight: 500;}}
.kpi .v {{font-size: 1.7rem; font-weight: 700; color: {INK}; line-height: 1.3; letter-spacing: -0.02em;}}
.kpi .s {{font-size: .8rem; color: {MUTED};}}

/* ---- panels, findings, section headings ---- */
.panel {{background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 16px 20px; color: {INK};}}
.panel h4 {{color: {INK}; margin-bottom: 6px;}}
.panel li {{margin-bottom: 4px;}}
.finding {{background: #fff; border: 1px solid {LINE}; border-left: 4px solid {TEAL}; border-radius: 8px;
           padding: 10px 14px; margin-bottom: 8px; color: {INK}; font-size: .93rem;}}
.section {{margin: 22px 0 8px 0; padding-bottom: 6px; border-bottom: 1px solid {LINE};}}
.section h3 {{margin: 0; font-size: 1.15rem; font-weight: 650; color: {INK};}}
.section p {{margin: 2px 0 0 0; color: {MUTED}; font-size: .88rem;}}
.callout {{background: #e7f3f1; border-radius: 8px; padding: 10px 14px; color: {INK}; font-size: .92rem; margin: 8px 0;}}
.pill {{display: inline-block; color: #fff; padding: 5px 16px; border-radius: 999px; font-weight: 600;}}

/* ---- tabs ---- */
.stTabs [data-baseweb="tab-list"] {{gap: 2px; flex-wrap: wrap; border-bottom: 1px solid {LINE};}}
.stTabs [data-baseweb="tab"] {{font-weight: 500; color: {MUTED}; padding: 8px 14px; border-radius: 8px 8px 0 0; background: transparent;}}
.stTabs [aria-selected="true"] {{color: {TEAL}; font-weight: 600; background: #fff;}}
.stTabs [data-baseweb="tab-highlight"] {{background-color: {TEAL};}}

/* ---- inputs, buttons, tables, sidebar ---- */
.stButton > button, .stDownloadButton > button {{border-radius: 8px; font-weight: 600;}}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{background: {TEAL}; border: none;}}
[data-testid="stDataFrame"] {{border: 1px solid {LINE}; border-radius: 10px; overflow: hidden;}}
section[data-testid="stSidebar"] {{background: #fff; border-right: 1px solid {LINE};}}
.footer {{text-align: center; color: #8aa09e; font-size: .8rem; margin-top: 32px;}}
@media (max-width: 700px) {{.hero h1 {{font-size: 1.3rem;}} .kpi .v {{font-size: 1.35rem;}}}}
</style>
"""

# one shared Plotly look
pio.templates["churn"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, sans-serif", color=INK, size=13),
    colorway=PALETTE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
    title=dict(font=dict(size=15, color=INK), x=0.01, xanchor="left"),
    xaxis=dict(gridcolor="#edf2f1", linecolor=LINE, zeroline=False),
    yaxis=dict(gridcolor="#edf2f1", linecolor=LINE, zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
    hoverlabel=dict(font_family="Inter, sans-serif"),
))
pio.templates.default = "churn"


def apply_theme(title, subtitle, chips=()):
    """Call once, right after st.set_page_config."""
    chips_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(CSS + f'<div class="hero"><div><h1>{title}</h1><p>{subtitle}</p></div>'
                      f'<div class="chips">{chips_html}</div></div>', unsafe_allow_html=True)


def section(title, subtitle=""):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="section"><h3>{title}</h3>{sub}</div>', unsafe_allow_html=True)


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def kpi_row(items):
    """items: (label, value, sub) or (label, value, sub, tone) where tone is 'good', 'warn' or 'bad'."""
    tones = {"good": GREEN, "warn": AMBER, "bad": RED}
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        label, value, sub = it[:3]
        color = tones.get(it[3], TEAL) if len(it) > 3 else TEAL
        c.markdown(f'<div class="kpi" style="--tone:{color}"><div class="k">{label}</div>'
                   f'<div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def show_chart(fig, height=None):
    fig.update_layout(margin=dict(t=56, b=20, l=10, r=10), **({"height": height} if height else {}))
    try:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        