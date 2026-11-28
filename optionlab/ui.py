"""Look and feel: page style, chart layout and small display helpers."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from optionlab.config import PLOT_BG


def style_app() -> None:
    st.markdown("""
    <style>
      .stApp {background: radial-gradient(ellipse at 50% -20%, #15243A 0%, #080F1F 63%, #070D1A 100%);}
      section[data-testid="stSidebar"] {background: #0D1728; border-right: 1px solid #23334A;}
      h1,h2,h3 {letter-spacing: -0.02em;}
      div[data-testid="stMetric"] {background: linear-gradient(145deg,#15253B,#0D182A);
         border:1px solid #2A3B53; border-radius: 14px; padding: 15px 16px;}
      .hero {padding: 22px 25px; border: 1px solid #2B4560; border-radius: 20px;
        background: linear-gradient(113deg,#132741 5%, #142338 60%, #261D42 100%);
        margin-bottom: 18px;}
      .hero-eyebrow {font-size: .78rem; font-weight:700; letter-spacing:.2em; color:#5EEAD4;}
      .hero-title {font-weight:800; font-size:clamp(1.6rem,3.2vw,2.5rem); color:#F8FAFC;
        letter-spacing:-.04em; margin:4px 0 6px 0; line-height:1.15;}
      .hero-sub {color:#C3D0E2; font-size:1rem; margin:0; max-width: 62rem;}
      .reading {color:#DCE6F3; border-left:3px solid #2DD4BF; padding: 6px 0 6px 14px; margin:10px 0 14px;}
      .tag {display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.06em;
        border-radius:6px; padding:1px 7px; margin-right:6px;}
      .tag-obs {background:#0F3B36; color:#5EEAD4;}
      .tag-calc {background:#2E2552; color:#C4B5FD;}
      .tag-hyp {background:#45340B; color:#FCD34D;}
    </style>""", unsafe_allow_html=True)


def beautify(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, meta=title,
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#DFE8F4", size=12),
        margin=dict(l=12, r=12, t=40, b=20),
        hovermode="x unified", legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    return fig


def show_chart(fig: go.Figure) -> None:
    """Print the chart title above the chart, so it never collides with the legend."""
    if fig.layout.meta:
        st.markdown(f"**{fig.layout.meta}**")
    st.plotly_chart(fig, width="stretch")


def show_table(table, **kwargs) -> None:
    st.dataframe(table, width="stretch", hide_index=True, **kwargs)


def reading(text: str) -> None:
    st.markdown(f'<div class="reading">{text}</div>', unsafe_allow_html=True)


TAGS = (
    '<span class="tag tag-obs">OBSERVED</span> historical market data &nbsp; '
    '<span class="tag tag-calc">CALCULATED</span> result of a formula &nbsp; '
    '<span class="tag tag-hyp">ASSUMPTION</span> value chosen by the user'
)
