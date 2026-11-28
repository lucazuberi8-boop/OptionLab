"""The sidebar: every input of the tool, turned into a Position."""

from __future__ import annotations

import re

import streamlit as st

from optionlab.config import (
    CUSTOM_VOL,
    DEFAULT_RATE_PCT,
    HIST_VOL,
    MANUAL_PREMIUM,
    MAX_DAYS,
    MODEL_PREMIUM,
    PERIODS,
)
from optionlab.market_data import Market, clear_caches, fetch_risk_free
from optionlab.position import Position
from optionlab.pricing import black_scholes, calculate_greeks

TICKER_PATTERN = r"[A-Z0-9.^=\-]{1,24}"
OPTION_TYPES = ["Put", "Call"]


def current_option_type() -> str:
    """The protection chosen in the sidebar: "Put" (shares held) or "Call" (shares sold short)."""
    return st.session_state.get("option_type", "Put")


def choose_share() -> tuple[str, str]:
    """Step 1: which share, and how much history. Stops the page on an invalid ticker."""
    holding = "hold" if current_option_type() == "Put" else "sold short"
    st.sidebar.markdown(f"### ① The share you {holding}")
    ticker = st.sidebar.text_input(
        "Yahoo Finance ticker", "AAPL", max_chars=24,
        help="Examples: AAPL, MSFT, NVDA, MC.PA, NESN.SW.",
    ).strip().upper()
    period = st.sidebar.selectbox("History used for volatility", list(PERIODS), index=1,
                                  format_func=PERIODS.get)
    if st.sidebar.button("↻ Refresh the data", width="stretch"):
        clear_caches()
    if not re.fullmatch(TICKER_PATTERN, ticker):
        st.warning("Enter a valid Yahoo ticker: letters, digits, dot or hyphen "
                   "(examples: AAPL, MC.PA).")
        st.stop()
    return ticker, period


def choose_position(m: Market) -> Position:
    """Steps 2 and 3: the shares held, the put considered and the model assumptions."""
    S0 = m.last_close
    strike_step = _strike_step(S0)
    risk_free = fetch_risk_free()
    option_type = current_option_type()
    is_put = option_type == "Put"
    opt = option_type.lower()
    _set_defaults(m, S0, strike_step, risk_free, option_type)

    shares = int(st.sidebar.number_input(f"Number of shares {'held' if is_put else 'sold short'}",
                                         min_value=1, max_value=1_000_000, step=100, key="shares"))

    st.sidebar.markdown(f"### ② The {opt} you are considering")
    st.sidebar.radio("Type of protection", OPTION_TYPES, horizontal=True, key="option_type",
                     help="Put: you own the shares and fear a fall. "
                          "Call: you sold the shares short and fear a rise.")
    st.sidebar.caption("Put: you own the shares; it protects against a fall in the price." if is_put else
                       "Call: you sold the shares short; it protects against a rise in the price.")
    K = float(st.sidebar.number_input(
        "Strike K (share's currency)", min_value=0.01, step=float(strike_step), key="strike",
        help=f"Guaranteed {'selling' if is_put else 'buying'} price. Last close: {S0:,.2f}. "
             f"A protective {opt} usually has a strike a little {'below' if is_put else 'above'} the price."))
    days = int(st.sidebar.number_input("Expiry (calendar days)", min_value=1, max_value=MAX_DAYS,
                                       step=1, key="days",
                                       help="How long the protection lasts. 182 days ≈ 6 months."))
    premium_box = st.sidebar.container()  # filled below, once the model price is known

    st.sidebar.markdown("### ③ Model assumptions")
    sigma, sigma_is_hist = _volatility_input(m)
    r = st.sidebar.number_input("Risk-free rate r (% per year)", min_value=-5.0, max_value=30.0,
                                step=0.25, key="r_pct") / 100.0
    if risk_free:
        st.sidebar.caption(f"Default: 13-week US Treasury bill (^IRX), "
                           f"{risk_free[0]:.2f}% on {risk_free[1]}.")
    else:
        st.sidebar.caption(f"Default: {DEFAULT_RATE_PCT:.2f}% (Yahoo ^IRX rate unavailable).")
    q = st.sidebar.number_input("Dividend yield q (% per year)", min_value=0.0, max_value=25.0, step=0.25,
                                key="q_pct", help="Annual dividend yield. 0 if unknown.") / 100.0

    T = days / 365.0
    model_price = black_scholes(S0, K, T, r, sigma, option_type, q).price
    greeks = calculate_greeks(S0, K, T, r, sigma, option_type, q)
    with premium_box:
        premium, premium_is_model = _premium_input(model_price, option_type)

    with st.sidebar.expander("About"):
        st.write("Black–Scholes–Merton model for European options. Data: "
                 "[Yahoo Finance](https://finance.yahoo.com/) via yfinance, daily closes, "
                 "not real time. Academic project.")

    return Position(ticker=m.ticker, shares=shares, S0=S0, K=K, days=days, r=r, q=q, sigma=sigma,
                    model_price=model_price, premium=premium, premium_is_model=premium_is_model,
                    sigma_is_hist=sigma_is_hist, greeks=greeks, option_type=option_type)


def _strike_step(S0: float) -> float:
    """Step of the strike field, in line with usual strike spacing for that price level."""
    if S0 < 5:
        return 0.05
    if S0 < 25:
        return 0.5
    if S0 < 100:
        return 1.0
    return 5.0


def _set_defaults(m: Market, S0: float, strike_step: float, risk_free: tuple[float, str] | None,
                  option_type: str) -> None:
    """Initial values of the inputs.

    The option is reset whenever the share, its data or the type of protection change.
    The default strike is 5% out of the money: below the price for a put, above it for a call.
    """
    st.session_state.setdefault("option_type", option_type)
    context = (m.ticker, m.period, m.is_fallback, option_type)
    if st.session_state.get("_context") != context or "strike" not in st.session_state:
        moneyness = 0.95 if option_type == "Put" else 1.05
        st.session_state["_context"] = context
        st.session_state["strike"] = float(max(0.01, round(moneyness * S0 / strike_step) * strike_step))
        st.session_state["premium_mode"] = MODEL_PREMIUM
        st.session_state["sigma_mode"] = HIST_VOL
    st.session_state.setdefault("shares", 100)
    st.session_state.setdefault("days", 182)
    st.session_state.setdefault("r_pct", risk_free[0] if risk_free else DEFAULT_RATE_PCT)
    st.session_state.setdefault("q_pct", 0.0)


def _volatility_input(m: Market) -> tuple[float, bool]:
    """Volatility as a decimal, and whether it is the historical estimate."""
    mode = st.sidebar.radio("Volatility", [HIST_VOL, CUSTOM_VOL], horizontal=True, key="sigma_mode")
    if mode == HIST_VOL:
        st.sidebar.caption(f"σ = {m.hist_sigma:.2%} per year, calculated from "
                           f"{len(m.returns)} observed returns.")
        return m.hist_sigma, True
    st.session_state.setdefault("sigma_pct", float(min(300.0, max(1.0, round(m.hist_sigma * 100, 2)))))
    sigma_pct = st.sidebar.number_input("Annual volatility σ (%)", min_value=1.0, max_value=300.0,
                                        step=0.5, key="sigma_pct")
    return sigma_pct / 100.0, False


def _premium_input(model_price: float, option_type: str) -> tuple[float, bool]:
    """Premium paid per share, and whether it is the model price."""
    mode = st.radio(f"{option_type} premium", [MODEL_PREMIUM, MANUAL_PREMIUM], horizontal=True, key="premium_mode",
                    help="The Black–Scholes model price, or the premium actually quoted.")
    if mode == MODEL_PREMIUM:
        st.caption(f"Black–Scholes: {model_price:,.4f} per share.")
        return model_price, True
    st.session_state.setdefault("premium_manual", float(max(0.01, round(model_price, 2))))
    premium = float(st.number_input("Premium paid per share", min_value=0.01, step=0.05,
                                    key="premium_manual"))
    st.caption(f"Model price for comparison: {model_price:,.4f}.")
    return premium, False
