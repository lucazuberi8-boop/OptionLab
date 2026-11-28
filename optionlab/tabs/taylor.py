"""Tab 3 — the mathematics: Taylor approximation against full repricing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optionlab.config import RED, TEAL
from optionlab.formatting import money
from optionlab.position import Position
from optionlab.pricing import black_scholes, taylor_terms, tolerance_range
from optionlab.ui import beautify, reading, show_chart, show_table


def render(p: Position, scenario: dict) -> None:
    """Delta only and Delta + Gamma against full repricing, with their errors."""
    N = p.shares
    g = p.greeks
    st.markdown("### Can the sensitivities shortcut be trusted?")
    opt = p.opt
    V = "P" if p.is_put else "C"  # symbol of the option's value in the formulas
    st.write(f"Brokers display a {opt}'s Delta and Gamma. They let you estimate, without recomputing "
             f"anything, how the {opt} reacts to a move in the share price: this is a Taylor expansion "
             f"of the {opt}'s value around the current price.")
    st.latex(rf"{V}(S_0+\Delta S)-{V}(S_0)\;\approx\;\underbrace{{\Delta\cdot\Delta S}}_{{\text{{1st order}}}}"
             rf"\;+\;\underbrace{{\tfrac12\,\Gamma\cdot(\Delta S)^2}}_{{\text{{2nd order}}}}"
             rf"\qquad \Delta=\frac{{\partial {V}}}{{\partial S}},"
             rf"\quad \Gamma=\frac{{\partial^2 {V}}}{{\partial S^2}}")

    k1, k2, k3 = st.columns(3)
    k1.metric(f"{p.option_type} Delta", f"{g['Delta']:+.4f}",
              help=f"Change in the {opt} for +1 in the share price.")
    k2.metric(f"{p.option_type} Gamma", f"{g['Gamma']:.5f}", help="Change in Delta for +1 in the share price.")
    with k3:
        tolerance_pct = st.number_input(
            "Tolerated error (% of the position's value)", min_value=0.01, max_value=10.0,
            value=0.50, step=0.05, key="tolerance",
            help="Beyond this error the approximation is no longer considered acceptable.")
    tolerance = tolerance_pct / 100.0 * p.value

    shocks = np.arange(-50.0, 50.5, 0.5)
    dS = p.S0 * shocks / 100.0
    exact = np.array([
        black_scholes(p.S0 + float(d), p.K, p.T, p.r, p.sigma, p.option_type, p.q).price for d in dS
    ]) - p.model_price
    order1 = g["Delta"] * dS
    order2 = order1 + 0.5 * g["Gamma"] * dS**2

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=exact, name="Full repricing",
                                 line=dict(color="#F8FAFC", width=3)))
        fig.add_trace(go.Scatter(x=shocks, y=order1, name="Delta only (1st order)",
                                 line=dict(color=RED, width=2.2, dash="dot")))
        fig.add_trace(go.Scatter(x=shocks, y=order2, name="Delta + Gamma (2nd order)",
                                 line=dict(color=TEAL, width=2.2, dash="dash")))
        fig.update_xaxes(title="Change in share price (%)")
        fig.update_yaxes(title=f"Change in {opt} value / share")
        show_chart(beautify(fig, f"Change in the {opt}: three ways to compute it", 400))
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=(order1 - exact) * N, name="Error, Delta only",
                                 line=dict(color=RED, width=2.4)))
        fig.add_trace(go.Scatter(x=shocks, y=(order2 - exact) * N, name="Error, Delta + Gamma",
                                 line=dict(color=TEAL, width=2.4)))
        fig.add_hrect(y0=-tolerance, y1=tolerance, fillcolor="rgba(251,191,36,0.10)", line_width=0,
                      annotation_text="Tolerated zone", annotation_position="top left")
        fig.update_xaxes(title="Change in share price (%)")
        fig.update_yaxes(title="Error on the position (approximation − repricing)")
        show_chart(beautify(fig, "Approximation error on the whole position", 400))

    low1, high1 = tolerance_range(shocks, (order1 - exact) * N, tolerance)
    low2, high2 = tolerance_range(shocks, (order2 - exact) * N, tolerance)
    r1, r2 = st.columns(2)
    r1.metric("Delta only: reliable from", f"{low1:+.1f}% to {high1:+.1f}%")
    r2.metric("Delta + Gamma: reliable from", f"{low2:+.1f}% to {high2:+.1f}%")
    reading(
        f"<b>In plain words.</b> With a tolerance of {money(tolerance)}, Delta alone is enough for moves "
        f"from {low1:+.1f}% to {high1:+.1f}%; adding Gamma widens the range to {low2:+.1f}% … {high2:+.1f}%. "
        f"Delta alone assumes the {opt} always protects in the same proportion. In reality, the further the "
        f"price {p.adverse}s, the more the {opt} protects (its Delta moves towards {'−1' if p.is_put else '+1'}): "
        "the linear approximation "
        f"<b>underestimates the protection in a {'crash' if p.is_put else 'sharp rise'}</b>, exactly when it "
        "matters. For small day-to-day "
        f"moves the shortcut is enough; to decide on a hedge against a large {p.adverse}, full repricing is "
        "needed (Scenario tab)."
    )

    st.markdown("#### Breakdown of the chosen scenario")
    dS_s = scenario["S1"] - p.S0
    terms = taylor_terms(g, dS_s, scenario["vol_pp"], scenario["elapsed"])
    exact_s = scenario["option_value"] - p.model_price
    total = sum(terms.values())
    rows = [
        ("Delta · ΔS", f"{g['Delta']:+.4f} × {dS_s:+,.2f}", terms["Delta"]),
        ("½ · Gamma · ΔS²", f"0.5 × {g['Gamma']:.5f} × {dS_s:,.2f}²", terms["Gamma"]),
        ("Vega · Δσ", f"{g['Vega']:.4f} × {scenario['vol_pp']:+.1f} pt", terms["Vega"]),
        ("Theta · days", f"{g['Theta']:+.4f} × {scenario['elapsed']} d", terms["Theta"]),
        ("Sum of the terms (Taylor)", "", total),
        ("Full repricing", f"{V}(scenario) − {V}(today)", exact_s),
        ("Approximation error", "", total - exact_s),
    ]
    table = pd.DataFrame(rows, columns=["Term", "Calculation", "Per share"])
    table["For the position"] = table["Per share"] * N
    show_table(table.style.format({"Per share": "{:+,.4f}", "For the position": "{:+,.2f}"}))
    st.caption(f"Scenario from the previous tab: price {scenario['spot_pct']:+d}%, volatility "
               f"{scenario['vol_pp']:+.1f} pt, {scenario['elapsed']} days elapsed. Vega and Theta add "
               "the effects of volatility and time. Cross terms are ignored, hence the error.")
