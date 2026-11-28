"""Tab 2 — a market shock before expiry, without and with the option."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from optionlab.config import AMBER, MUTED, PURPLE, TEAL
from optionlab.formatting import money, signed
from optionlab.position import Position
from optionlab.pricing import black_scholes, pnl_at_expiry
from optionlab.ui import beautify, reading, show_chart


def render(p: Position) -> dict:
    """Apply a shock before expiry and return it, so other tabs can reuse it."""
    N, opt = p.shares, p.opt
    st.markdown("### What if the market moves before expiry?")
    st.write(f"The chart in the Decision tab is only true at expiry. Before that, the {opt} is worth more "
             "than its immediate payoff: its value depends on the price, the volatility and the time "
             f"left. Choose a shock and compare the position without and with the {opt}.")
    a, b, c = st.columns(3)
    with a:
        # Default: a 20% move against the position (a fall for a put, a rise for a call).
        spot_pct = st.slider("Change in share price (%)", -50, 50, -20 * p.side, 1, key=f"shock_spot_{opt}")
    with b:
        vol_pp = st.slider("Change in volatility (percentage points)", -20, 40, 10, 1, key="shock_vol",
                           help="In a crash, volatility usually rises. It often does in a sharp rise too.")
    with c:
        elapsed = st.slider("Days elapsed", 0, p.days, min(30, p.days), 1, key=f"shock_days_{p.days}")

    S1 = p.S0 * (1 + spot_pct / 100.0)
    sigma1 = max(1e-4, p.sigma + vol_pp / 100.0)
    T1 = (p.days - elapsed) / 365.0
    if p.sigma + vol_pp / 100.0 <= 0:
        st.warning("This shock would give a zero or negative volatility, which is meaningless: "
                   "it is set to 0.01% instead.")
    option_value = black_scholes(S1, p.K, T1, p.r, sigma1, p.option_type, p.q).price
    # p.side is +1 for shares held and −1 for shares sold short.
    unhedged = N * (p.side * (S1 - p.S0))
    hedged = N * (p.side * (S1 - p.S0) + option_value - p.premium)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Without {opt} (baseline)", signed(unhedged))
    m2.metric(f"With {opt} (alternative)", signed(hedged))
    m3.metric("Gain from the protection", signed(hedged - unhedged))
    m4.metric(f"{p.option_type} value / share", f"{option_value:,.4f}",
              delta=f"{option_value - p.premium:+,.4f} vs premium paid")

    left, right = st.columns([0.8, 1.2])
    with left:
        fig = go.Figure(go.Bar(
            x=[f"Without {opt}", f"With {opt}"], y=[unhedged, hedged],
            marker_color=[PURPLE, TEAL], text=[signed(unhedged), signed(hedged)], textposition="outside",
        ))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_yaxes(title="Profit or loss on the position")
        show_chart(beautify(fig, "Chosen scenario", 400))
    with right:
        shocks = np.linspace(-50, 50, 101)
        spots = p.S0 * (1 + shocks / 100.0)
        before = np.array([
            black_scholes(float(s), p.K, T1, p.r, sigma1, p.option_type, p.q).price for s in spots
        ])
        at_expiry = pnl_at_expiry(p.S0, p.K, p.premium, spots, p.option_type)[1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=N * (p.side * (spots - p.S0)), name=f"Without {opt}",
                                 line=dict(color=PURPLE, width=2.2, dash="dot")))
        fig.add_trace(go.Scatter(x=shocks, y=N * (p.side * (spots - p.S0) + before - p.premium),
                                 name=f"With {opt}, after {elapsed} days", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=shocks, y=N * at_expiry, name=f"With {opt}, at expiry",
                                 line=dict(color=AMBER, width=1.8, dash="dash")))
        fig.add_trace(go.Scatter(x=[spot_pct], y=[hedged], mode="markers", name="Chosen scenario",
                                 marker=dict(size=13, color="#F8FAFC", line=dict(color="#101B31", width=2))))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_xaxes(title="Change in share price (%)")
        fig.update_yaxes(title="Profit or loss on the position")
        show_chart(beautify(fig, "Every price shock, at the scenario's volatility and date", 400))

    if hedged > unhedged:
        verdict = (f"In this scenario the {opt} improves the result by <b>{money(hedged - unhedged)}</b>: "
                   f"{signed(hedged)} instead of {signed(unhedged)}.")
    else:
        verdict = (f"In this scenario the {opt} costs <b>{money(unhedged - hedged)}</b> more than it pays back: "
                   f"{signed(hedged)} instead of {signed(unhedged)}. That is the price of insurance when "
                   "the accident does not happen.")
    reading(f"<b>In plain words.</b> {verdict} All these figures recompute the {opt} with the full formula "
            "(“repricing”), using the new price, the new volatility and the time left.")
    if T1 == 0:
        st.info(f"All days have elapsed: the {opt} is worth exactly its payoff at expiry.")
    return {"spot_pct": spot_pct, "vol_pp": (sigma1 - p.sigma) * 100.0, "elapsed": elapsed,
            "S1": S1, "sigma1": sigma1, "T1": T1, "option_value": option_value}
