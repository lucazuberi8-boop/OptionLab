"""Tab 1 — the decision: is the protection worth its price, and at which strike?"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optionlab.config import AMBER, MUTED, PURPLE, TEAL
from optionlab.formatting import money
from optionlab.position import Position
from optionlab.pricing import black_scholes, hedge_summary, pnl_at_expiry
from optionlab.tabs.quoted_options import quoted_options
from optionlab.ui import beautify, reading, show_chart, show_table

# Strikes compared, as a fraction of the share price: out of the money on the left for a put,
# on the right for a call.
STRIKE_LEVELS = {"Put": [0.80, 0.85, 0.90, 0.95, 1.00, 1.05], "Call": [0.95, 1.00, 1.05, 1.10, 1.15, 1.20]}
STRIKE_RANGE = {"Put": (0.70, 1.10), "Call": (0.90, 1.30)}


def render(p: Position) -> None:
    """Cost, maximum loss and pay-off threshold; the position alone against position plus option."""
    summary = hedge_summary(p.S0, p.K, p.premium, p.T, p.option_type)
    N = p.shares
    opt = p.opt
    source = "Black–Scholes model price" if p.premium_is_model else "entered premium"

    st.markdown(f"### Buy a {opt} on {p.ticker} with strike {money(p.K)}, expiring in {p.days} days?")
    st.caption(
        f"Position: {N:,} {p.holding} × {money(p.S0)} = {money(p.value)}. "
        f"Premium used: {p.premium:,.4f} per share ({source}). "
        f"Without the {opt} = baseline scenario; with the {opt} = alternative scenario."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Cost of protection", money(N * p.premium))
        st.caption(f"{summary['cost_pct']:.2%} of the position, paid today "
                   f"(≈ {summary['cost_pct_annual']:.2%} per year).")
    with c2:
        st.metric(f"Maximum loss with {opt}", money(N * summary["max_loss"]))
        st.caption(f"{summary['max_loss'] / p.S0:.2%} of the position, however far the price {p.adverse}s.")
    with c3:
        st.metric(f"{p.option_type} pays off {p.beyond}", money(summary["payoff_threshold"]))
        st.caption(f"A {p.adverse} of more than {p.side * (1 - summary['payoff_threshold'] / p.S0):.1%} "
                   f"at expiry (strike {'−' if p.is_put else '+'} premium).")
    with c4:
        st.metric(f"Hedged position profits {p.profit_side}", money(summary["breakeven"]))
        st.caption(f"A {p.favourable} of {p.side * (summary['breakeven'] / p.S0 - 1):.1%} "
                   f"(current price {'+' if p.is_put else '−'} premium).")

    intrinsic = max(p.side * (p.K - p.S0), 0.0)
    if p.premium < intrinsic:
        st.warning(f"The entered premium ({p.premium:,.4f}) is below the {opt}'s intrinsic value "
                   f"({intrinsic:,.4f}). No market would quote such a premium: check the input.")
    if p.model_price < 0.005:
        st.info(f"This strike is so far from the price that the model makes the {opt} almost free: "
                f"it only protects against an extreme {p.adverse}. Try a strike closer to the price.")
    if N % 100:
        st.info(f"A standard option contract covers 100 shares, so {N:,} shares cannot be covered "
                f"exactly. The calculations assume one {opt} per share.")

    _expiry_chart(p)

    crash = 0.30  # an adverse move of 30%: a fall for shares held, a rise for shares sold short
    crash_unhedged, crash_hedged = pnl_at_expiry(p.S0, p.K, p.premium, p.S0 * (1 - p.side * crash),
                                                 p.option_type)
    if math.isclose(-float(crash_hedged), summary["max_loss"]):
        capped = f"and no {p.adverse}, however large, can cost more"
    else:
        capped = f"and the loss can never exceed {money(N * summary['max_loss'])}"
    reading(
        f"<b>In plain words.</b> Without the {opt}, a {crash:.0%} {p.adverse} costs "
        f"<b>{money(-float(crash_unhedged) * N)}</b>. With this {opt}, the same {p.adverse} costs "
        f"<b>{money(-float(crash_hedged) * N)}</b>, {capped}. "
        f"In exchange, {money(N * p.premium)} is paid today: "
        f"if the share ends {p.profit_side} {money(summary['payoff_threshold'])}, the protection will have "
        "cost more than it paid back. The tool quantifies this trade-off; it does not say whether to buy."
    )

    _strike_comparison(p)
    quoted_options(p)


def _expiry_chart(p: Position) -> None:
    """Profit or loss at expiry: baseline (no option) against alternative (with the option)."""
    N, opt = p.shares, p.opt
    low = 0.5 * min(p.S0, p.K)
    high = 1.5 * max(p.S0, p.K)
    prices = np.linspace(low, high, 201)
    unhedged, hedged = pnl_at_expiry(p.S0, p.K, p.premium, prices, p.option_type)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices, y=unhedged * N, name=f"Without {opt} (baseline)",
                             line=dict(color=PURPLE, width=2.4, dash="dot")))
    fig.add_trace(go.Scatter(x=prices, y=hedged * N, name=f"With {opt} (alternative)",
                             line=dict(color=TEAL, width=3)))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    strike_side, spot_side = ("top left", "top right") if p.K <= p.S0 else ("top right", "top left")
    fig.add_vline(x=p.S0, line_color=MUTED, line_dash="dot",
                  annotation_text="Current price", annotation_position=spot_side)
    fig.add_vline(x=p.K, line_color=AMBER, line_dash="dot",
                  annotation_text="Strike", annotation_position=strike_side)
    fig.update_xaxes(title="Share price at expiry (assumption)")
    fig.update_yaxes(title="Profit or loss on the position")
    show_chart(beautify(fig, f"Profit or loss at expiry, without and with the {opt}", 420))


def _strike_comparison(p: Position) -> None:
    """Which strike? A table and a curve of cost against maximum loss, all at the model price."""
    st.markdown("#### Which strike? Cost against protection")
    pays_off = f"Pays off {p.beyond}"
    rows = []
    others = {round(p.S0 * lvl, 2) for lvl in STRIKE_LEVELS[p.option_type] if abs(p.S0 * lvl - p.K) > 0.01 * p.S0}
    for strike in sorted(others | {round(p.K, 2)}):
        premium = black_scholes(p.S0, strike, p.T, p.r, p.sigma, p.option_type, p.q).price
        s = hedge_summary(p.S0, strike, premium, p.T, p.option_type)
        rows.append({
            "Strike": strike,
            "Strike / price": strike / p.S0,
            "Model premium / share": premium,
            "Cost (% of position)": s["cost_pct"],
            "Max loss (% of position)": s["max_loss"] / p.S0,
            pays_off: s["payoff_threshold"],
            "Chosen": "◀" if math.isclose(strike, round(p.K, 2)) else "",
        })
    table = pd.DataFrame(rows)
    show_table(table.style.format({
        "Strike": "{:,.2f}", "Strike / price": "{:.0%}", "Model premium / share": "{:,.4f}",
        "Cost (% of position)": "{:.2%}", "Max loss (% of position)": "{:.2%}", pays_off: "{:,.2f}",
    }))
    st.caption("Every row uses the model price, so strikes are compared under the same assumptions. "
               f"A {'higher' if p.is_put else 'lower'} strike protects more and costs more.")

    lowest, highest = STRIKE_RANGE[p.option_type]
    grid = np.linspace(lowest, highest, 81) * p.S0
    premiums = np.array([
        black_scholes(p.S0, float(k), p.T, p.r, p.sigma, p.option_type, p.q).price for k in grid
    ])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=(p.side * (p.S0 - grid) + premiums) / p.S0 * 100, y=premiums / p.S0 * 100,
                             name=f"Strikes from {lowest:.0%} to {highest:.0%} of the price",
                             line=dict(color=TEAL, width=3),
                             customdata=grid, hovertemplate="Strike %{customdata:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[(p.side * (p.S0 - p.K) + p.model_price) / p.S0 * 100],
                             y=[p.model_price / p.S0 * 100], mode="markers", name="Chosen strike",
                             marker=dict(size=13, color=AMBER, line=dict(color="#101B31", width=2))))
    fig.update_xaxes(title="Maximum loss (% of position)")
    fig.update_yaxes(title="Cost of protection (% of position)")
    show_chart(beautify(fig, "A smaller possible loss costs more", 340))
