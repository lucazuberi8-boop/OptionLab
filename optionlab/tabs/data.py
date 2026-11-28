"""Tab 5 — the data and where it comes from."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optionlab.config import AMBER, DATE, PERIODS, TEAL
from optionlab.market_data import Market
from optionlab.position import Position
from optionlab.pricing import TRADING_DAYS
from optionlab.ui import TAGS, beautify, show_chart, show_table


def render(p: Position, m: Market) -> None:
    """Source, cleaning report, price history and CSV export."""
    st.markdown("### Data used and traceability")
    st.markdown(TAGS, unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Source")
        show_table(pd.DataFrame([
            ("Provider", m.provenance),
            ("Link", f"https://finance.yahoo.com/quote/{p.ticker}/history"),
            ("Observation period", f"{m.data.index[0]:{DATE}} → {m.data.index[-1]:{DATE}}"),
            ("Retrieval date", m.fetched_at),
            ("Frequency", "daily (trading days)"),
            ("Fields used", "Close (current price), Adj Close (returns)"),
            ("Unit", "the share's quote currency, per share"),
        ], columns=["Item", "Value"]))
    with right:
        st.markdown("#### Cleaning")
        show_table(pd.DataFrame(list(m.report.items()), columns=["Step", "Rows"]))
        st.caption("Returns are computed on the adjusted close (dividends and stock splits corrected "
                   "by Yahoo); otherwise a dividend payment would look like a fall in price. "
                   "The first day has no return.")
    if m.is_fallback:
        st.warning("Saved file: only adjusted closes are available, and they also serve as the "
                   "current price. The figures are not up to date.")

    fig = go.Figure(go.Scatter(x=m.data.index, y=m.data["Adjusted_Close"], name="Adjusted close",
                               line=dict(color=TEAL, width=2.4), fill="tozeroy",
                               fillcolor="rgba(45,212,191,0.06)"))
    fig.update_yaxes(title="Adjusted close (currency / share)")
    show_chart(beautify(fig, f"{p.ticker} · observed adjusted closes", 360))

    rolling = m.returns.rolling(30).std(ddof=1) * math.sqrt(TRADING_DAYS) * 100
    fig = go.Figure(go.Scatter(x=rolling.index, y=rolling, name="30-day volatility",
                               line=dict(color=AMBER, width=2.4)))
    fig.add_hline(y=p.sigma * 100, line=dict(color=TEAL, dash="dot"),
                  annotation_text="Volatility used by the tool")
    fig.update_yaxes(title="Annualised volatility (%)")
    show_chart(beautify(fig, "Rolling 30-day volatility (calculated)", 320))
    st.caption("Volatility is not constant over time, whereas the model assumes it is: "
               "this is its main limit (Validation & limits tab).")

    export = m.data.copy()
    export["Log_Return"] = m.returns.reindex(export.index)
    export.insert(0, "Ticker", p.ticker)
    export.insert(1, "Source", m.provenance)
    export.insert(2, "Retrieved", m.fetched_at)
    st.download_button("↓ Download the data and returns (CSV)",
                       export.reset_index().to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"optionlab_{p.ticker}_{m.data.index[-1]:%Y%m%d}.csv", mime="text/csv")
    st.caption(f"Chosen window: {PERIODS[m.period]}. This file lets you redo every calculation by hand.")
