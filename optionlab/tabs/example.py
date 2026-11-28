"""Tab 4 — one complete numerical example, from the source prices to the decision."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st
from scipy.stats import norm

from optionlab.config import DATE
from optionlab.formatting import money
from optionlab.market_data import Market
from optionlab.position import Position
from optionlab.pricing import TRADING_DAYS, black_scholes, hedge_summary
from optionlab.ui import TAGS, reading, show_table


def render(p: Position, m: Market) -> None:
    """Every step of one calculation, with the numbers substituted."""
    st.markdown("### One complete example, from the data to the result")
    st.markdown(TAGS, unsafe_allow_html=True)

    st.markdown("#### 1. The variables")
    sigma_nature = "Calculated (step 2)" if p.sigma_is_hist else "Assumption (entered)"
    variables = pd.DataFrame([
        ("S", "Share price (last close)", "currency / share", f"{p.S0:,.2f}", "Observed"),
        ("K", f"Strike of the {p.opt}", "currency / share", f"{p.K:,.2f}", "Assumption (choice)"),
        ("T", "Time to expiry", "years (days / 365)", f"{p.days} / 365 = {p.T:.4f}", "Assumption (choice)"),
        ("σ", "Annual volatility", "decimal / year", f"{p.sigma:.4f}", sigma_nature),
        ("r", "Risk-free rate", "decimal / year", f"{p.r:.4f}", "Assumption (default: US Treasury bill)"),
        ("q", "Dividend yield", "decimal / year", f"{p.q:.4f}", "Assumption"),
        ("N", f"Number of shares {'held' if p.is_put else 'sold short'}", "shares", f"{p.shares:,}", "Assumption (choice)"),
    ], columns=["Symbol", "Meaning", "Unit", "Value", "Nature"])
    show_table(variables)

    st.markdown("#### 2. From observed closes to volatility")
    tail = pd.DataFrame({
        "Date": m.data.index[-6:].strftime(DATE),
        "Adjusted close (observed)": m.data["Adjusted_Close"].iloc[-6:].to_numpy(),
        "Log return (calculated)": m.returns.reindex(m.data.index[-6:]).to_numpy(),
    })
    show_table(tail.style.format({"Adjusted close (observed)": "{:,.4f}",
                                  "Log return (calculated)": "{:+.6f}"}, na_rep="—"))
    p_t, p_prev = float(m.data["Adjusted_Close"].iloc[-1]), float(m.data["Adjusted_Close"].iloc[-2])
    daily = float(m.returns.std(ddof=1))
    st.latex(rf"r_t=\ln\!\left(\frac{{P_t}}{{P_{{t-1}}}}\right)"
             rf"=\ln\!\left(\frac{{{p_t:.4f}}}{{{p_prev:.4f}}}\right)={math.log(p_t / p_prev):+.6f}")
    st.latex(rf"\hat\sigma=s\cdot\sqrt{{{TRADING_DAYS}}}={daily:.6f}\times{math.sqrt(TRADING_DAYS):.4f}"
             rf"={m.hist_sigma:.4f}\quad(\text{{standard deviation of }}{len(m.returns)}\text{{ returns}})")
    if not p.sigma_is_hist:
        st.caption(f"Historical volatility is {m.hist_sigma:.2%}, but a custom volatility "
                   f"of {p.sigma:.2%} is used below.")

    st.markdown(f"#### 3. The price of the {p.opt} (Black–Scholes–Merton)")
    log_moneyness = math.log(p.S0 / p.K)
    drift = (p.r - p.q + 0.5 * p.sigma**2) * p.T
    vol_root = p.sigma * math.sqrt(p.T)
    d1, d2 = black_scholes(p.S0, p.K, p.T, p.r, p.sigma, p.option_type, p.q)[1:]
    disc_k = p.K * math.exp(-p.r * p.T)
    disc_s = p.S0 * math.exp(-p.q * p.T)
    st.latex(rf"d_1=\frac{{\ln(S/K)+(r-q+\sigma^2/2)\,T}}{{\sigma\sqrt{{T}}}}"
             rf"=\frac{{{log_moneyness:+.5f}{drift:+.5f}}}{{{vol_root:.5f}}}={d1:+.5f}")
    st.latex(rf"d_2=d_1-\sigma\sqrt{{T}}={d1:+.5f}-{vol_root:.5f}={d2:+.5f}")
    if p.is_put:
        st.latex(rf"N(-d_1)={norm.cdf(-d1):.5f}\qquad N(-d_2)={norm.cdf(-d2):.5f}")
        st.latex(rf"P=Ke^{{-rT}}N(-d_2)-Se^{{-qT}}N(-d_1)"
                 rf"={disc_k:.4f}\times{norm.cdf(-d2):.5f}-{disc_s:.4f}\times{norm.cdf(-d1):.5f}"
                 rf"={p.model_price:.4f}")
    else:
        st.latex(rf"N(d_1)={norm.cdf(d1):.5f}\qquad N(d_2)={norm.cdf(d2):.5f}")
        st.latex(rf"C=Se^{{-qT}}N(d_1)-Ke^{{-rT}}N(d_2)"
                 rf"={disc_s:.4f}\times{norm.cdf(d1):.5f}-{disc_k:.4f}\times{norm.cdf(d2):.5f}"
                 rf"={p.model_price:.4f}")
    exercised = "N(−d₂)" if p.is_put else "N(d₂)"
    st.caption("N is the cumulative distribution function of the standard normal distribution. "
               f"{exercised} is the probability, within the model (the “risk-neutral” one), that the {p.opt} "
               "ends up exercised.")

    st.markdown("#### 4. From the price to the decision")
    summary = hedge_summary(p.S0, p.K, p.premium, p.T, p.option_type)
    if not p.premium_is_model:
        st.caption(f"The entered premium ({p.premium:,.4f}) replaces the model price ({p.model_price:,.4f}).")
    st.latex(rf"\text{{Cost}}=N\cdot p={p.shares}\times{p.premium:.4f}={p.shares * p.premium:,.2f}")
    if p.is_put:
        st.latex(rf"\text{{Maximum loss}}=N\,(S-K+p)={p.shares}\times({p.S0:.2f}-{p.K:.2f}+{p.premium:.4f})"
                 rf"={p.shares * summary['max_loss']:,.2f}")
        st.latex(rf"\text{{Put pays off below}}=K-p={p.K:.2f}-{p.premium:.4f}"
                 rf"={summary['payoff_threshold']:,.2f}")
    else:
        st.latex(rf"\text{{Maximum loss}}=N\,(K-S+p)={p.shares}\times({p.K:.2f}-{p.S0:.2f}+{p.premium:.4f})"
                 rf"={p.shares * summary['max_loss']:,.2f}")
        st.latex(rf"\text{{Call pays off above}}=K+p={p.K:.2f}+{p.premium:.4f}"
                 rf"={summary['payoff_threshold']:,.2f}")
    reading(
        f"<b>What this means.</b> Protecting {p.shares:,} {p.ticker} {p.holding} for {p.days} days costs "
        f"{money(p.shares * p.premium)}. The loss is then capped at {money(p.shares * summary['max_loss'])} "
        f"({summary['max_loss'] / p.S0:.1%} of the position) instead of "
        f"{'possibly reaching its whole value' if p.is_put else 'having no upper limit'}, "
        f"and the protection only earns back its premium if the price {p.adverse}s {p.beyond} "
        f"{money(summary['payoff_threshold'])}."
    )
