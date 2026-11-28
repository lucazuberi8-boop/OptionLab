"""Tab 6 — validation and limits: are the results right, and how far can they be trusted?"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optionlab.config import AMBER, TEAL
from optionlab.formatting import money
from optionlab.market_data import Market
from optionlab.position import Position
from optionlab.pricing import binomial_price, black_scholes, consistency_checks, hedge_summary
from optionlab.ui import beautify, show_chart, show_table


def extreme_cases(p: Position) -> pd.DataFrame:
    """Run the pricer on extreme and invalid inputs and compare with theory."""
    opt = p.opt

    def price(K: float = p.K, T: float = p.T, sigma: float = p.sigma) -> float:
        return black_scholes(p.S0, K, T, p.r, sigma, p.option_type, p.q).price

    def certain_exercise(K: float) -> float:
        """Value when exercise is certain: discounted strike against discounted share price."""
        return p.side * (K * math.exp(-p.r * p.T) - p.S0 * math.exp(-p.q * p.T))

    if p.is_put:
        payoff, gap, bound = "max(K − S, 0)", "K·e^(−rT) − S·e^(−qT)", "strike"
        far, deep, far_text, deep_text = 0.2 * p.S0, 5 * p.S0, "20% of", "5 times"
        upper = p.K * math.exp(-p.r * p.T)
    else:
        payoff, gap, bound = "max(S − K, 0)", "S·e^(−qT) − K·e^(−rT)", "share price"
        far, deep, far_text, deep_text = 5 * p.S0, 0.2 * p.S0, "5 times", "20% of"
        upper = p.S0 * math.exp(-p.q * p.T)
    cases = [
        (f"Normal case: the chosen {opt}, positive and below the discounted {bound}", None, price),
        (f"Expiry today (T = 0): immediate payoff {payoff}",
         max(p.side * (p.K - p.S0), 0.0), lambda: price(T=0.0)),
        (f"Strike at {far_text} the price: worthless {opt}", 0.0, lambda: price(K=far)),
        (f"Strike at {deep_text} the price: {gap}", certain_exercise(deep), lambda: price(K=deep)),
        (f"Volatility of 0.01%: max({gap}, 0)", max(certain_exercise(p.K), 0.0), lambda: price(sigma=1e-4)),
        ("Invalid input: volatility = 0", "reject", lambda: price(sigma=0.0)),
        ("Invalid input: negative strike", "reject", lambda: price(K=-10.0)),
    ]
    rows = []
    for name, expected, run in cases:
        try:
            got = run()
            if expected == "reject":
                rows.append((name, "Error message", f"{got:,.4f}", "Check"))
            elif expected is None:
                ok = 0 < got < upper
                rows.append((name, f"between 0 and {upper:,.4f}", f"{got:,.4f}",
                             "OK" if ok else "Check"))
            else:
                ok = abs(got - expected) <= 1e-3 * max(1.0, abs(expected))
                rows.append((name, f"{expected:,.4f}", f"{got:,.4f}", "OK" if ok else "Check"))
        except ValueError as exc:
            rows.append((name, "Error message" if expected == "reject" else str(expected),
                         f"Rejected: {exc}", "OK" if expected == "reject" else "Check"))
    return pd.DataFrame(rows, columns=["Test", "Expected", "Obtained", "Verdict"])


def render(p: Position, m: Market) -> None:
    """Published value, second method, consistency, extreme cases, limits."""
    st.markdown("### Are the results right, and how far can they be trusted?")

    st.markdown("#### 1. Published reference value")
    hull_call = black_scholes(42, 40, 0.5, 0.10, 0.20, "Call").price
    hull_put = black_scholes(42, 40, 0.5, 0.10, 0.20, "Put").price
    show_table(pd.DataFrame([
        ("European call", 4.76, hull_call, abs(hull_call - 4.76)),
        ("European put", 0.81, hull_put, abs(hull_put - 0.81)),
    ], columns=["Option", "Published value", "OptionLab value", "Gap"]).style.format(
        {"Published value": "{:.2f}", "OptionLab value": "{:.4f}", "Gap": "{:.4f}"}))
    st.caption("Example from J. C. Hull, “Options, Futures, and Other Derivatives”, 9th edition (Pearson), "
               "Chapter 15, The Black–Scholes–Merton Model: S = 42, K = 40, r = 10%, σ = 20%, T = 0.5 year. "
               "The gaps come from the textbook rounding to two decimals.")

    st.markdown(f"#### 2. A second, independent method on the chosen {p.opt}")
    try:
        tree_eu = binomial_price(p.S0, p.K, p.T, p.r, p.sigma, p.option_type, p.q, steps=500)
        tree_am = binomial_price(p.S0, p.K, p.T, p.r, p.sigma, p.option_type, p.q, steps=500, american=True)
    except ValueError as exc:
        tree_eu = tree_am = None
        st.info(f"Binomial tree unavailable for these inputs: {exc}")
    if tree_eu is not None:
        b1, b2, b3 = st.columns(3)
        b1.metric("Black–Scholes formula", f"{p.model_price:,.4f}")
        b2.metric("Binomial tree, 500 steps", f"{tree_eu:,.4f}")
        b3.metric("Gap", f"{tree_eu - p.model_price:+.4f}")
        st.caption("The Cox–Ross–Rubinstein tree uses neither the normal distribution nor the closed "
                   "formula: it cuts the time to expiry into 500 steps in which the price goes up or "
                   "down. Two different methods giving the same price confirm each other.")

    st.markdown("#### 3. Internal consistency of the formulas")
    rows = []
    for name, (formula, reference) in consistency_checks(p.S0, p.K, p.T, p.r, p.sigma, p.option_type, p.q).items():
        gap = abs(formula - reference)
        limit = 2e-3 if name.startswith("Gamma") else 2e-5
        rows.append((name, formula, reference, gap, "OK" if gap <= limit else "Check"))
    checks = pd.DataFrame(rows, columns=["Test", "Formula", "Reference", "Gap", "Verdict"])
    show_table(checks.style.format({"Formula": "{:+.6f}", "Reference": "{:+.6f}", "Gap": "{:.2e}"}))
    st.caption("These tests show that the sensitivities really are the derivatives of the price. "
               "They reuse the price formula, so they do not replace the two checks above.")

    st.markdown("#### 4. Extreme cases and invalid inputs")
    show_table(extreme_cases(p))
    st.caption("In the interface the fields are bounded (strike > 0, expiry from 1 to 1,095 days, "
               "volatility from 1% to 300%): an invalid value is refused before any calculation.")

    st.markdown("#### 5. What the assumptions change")
    left, right = st.columns(2)
    with left:
        st.markdown("**Volatility is estimated, not known.**")
        vols = np.linspace(max(0.02, p.sigma * 0.5), p.sigma * 1.8, 60)
        costs = [black_scholes(p.S0, p.K, p.T, p.r, float(v), p.option_type, p.q).price * p.shares for v in vols]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=vols * 100, y=costs, name="Cost according to the model",
                                 line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=[p.sigma * 100], y=[p.model_price * p.shares], mode="markers",
                                 name="Volatility used",
                                 marker=dict(size=13, color=AMBER, line=dict(color="#101B31", width=2))))
        fig.update_xaxes(title="Assumed annual volatility (%)")
        fig.update_yaxes(title="Cost of protection")
        show_chart(beautify(fig, "Cost of protection depending on volatility", 340))
        st.caption(f"+1 point of volatility changes the cost by about {money(p.greeks['Vega'] * p.shares)} "
                   f"(Vega). The history gives {m.hist_sigma:.2%}; the market may expect a different one.")
    with right:
        st.markdown("**The model is European; options on shares are often American.**")
        if tree_eu is not None:
            e1, e2 = st.columns(2)
            e1.metric(f"American {p.opt} (tree)", f"{tree_am:,.4f}")
            e2.metric("Extra value of early exercise", f"{tree_am - tree_eu:+.4f}")
            no_dividend_call = ("" if p.is_put else " For a call on a share that pays no dividend, early "
                                "exercise is never worthwhile, so this amount is zero.")
            st.caption(f"An American {p.opt} can be exercised before expiry, so it is worth at least as "
                       f"much as the European {p.opt}. The tool therefore underestimates the premium of "
                       f"a quoted {p.opt} by about this amount per share.{no_dividend_call}")
        st.markdown(
            "**Do not rely on the tool when:**\n"
            "- an earnings announcement or a major event is expected before expiry "
            "(past volatility says nothing about the jump to come);\n"
            "- the share is illiquid: the gap between bid and ask can exceed the gap with the model;\n"
            "- a large dividend is paid before expiry (q is only an approximate continuous rate);\n"
            "- you need a live price: the price shown is a closing price;\n"
            "- brokerage fees and taxes matter: they are ignored."
        )

    report = {
        "app": "OptionLab", "decision": f"protective {p.opt}", "option_type": p.option_type,
        "ticker": p.ticker,
        "data_source": m.provenance, "retrieved": m.fetched_at,
        "date_first": str(m.data.index[0].date()), "date_last": str(m.data.index[-1].date()),
        "n_prices": len(m.data), "n_log_returns": len(m.returns), "historical_sigma_annual": m.hist_sigma,
        "inputs": {"shares": p.shares, "S": p.S0, "K": p.K, "days": p.days, "T_years": p.T,
                   "r_decimal": p.r, "q_decimal": p.q, "sigma_decimal": p.sigma},
        "option_model_price_per_share": p.model_price, "premium_used_per_share": p.premium,
        "greeks_per_share": p.greeks, "hedge_summary_per_share": hedge_summary(p.S0, p.K, p.premium, p.T, p.option_type),
        "binomial_500_steps": {"european": tree_eu, "american": tree_am},
        "hull_reference": {"call": hull_call, "put": hull_put},
    }
    st.download_button("↓ Export the inputs and results (JSON)",
                       json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                       file_name=f"optionlab_{p.ticker}.json", mime="application/json")
