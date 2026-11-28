"""OptionLab — should I protect my shares with a put?

A decision tool for a retail investor who owns shares and wonders whether to
buy a protective put, and at which strike.

Data:  Yahoo Finance daily prices via yfinance (saved CSV as explicit fallback).
Maths: Black–Scholes–Merton price, Greeks, and a Taylor (Delta–Gamma)
       approximation compared with full repricing. See pricing.py.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
import streamlit as st
import yfinance as yf

from pricing import (
    TRADING_DAYS,
    binomial_price,
    black_scholes,
    calculate_greeks,
    consistency_checks,
    hedge_summary,
    historical_volatility,
    pnl_at_expiry,
    taylor_terms,
    tolerance_range,
)

st.set_page_config(
    page_title="OptionLab | Protecting shares with a put",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
TEAL = "#2DD4BF"
PURPLE = "#A78BFA"
AMBER = "#FBBF24"
RED = "#FB7185"
MUTED = "#94A3B8"
PLOT_BG = "rgba(0,0,0,0)"

PERIODS = {"6mo": "6 months", "1y": "1 year", "2y": "2 years", "5y": "5 years", "10y": "10 years"}
LOCAL_FILE = Path(__file__).resolve().parent / "optionlab_data.csv"
LOCAL_COLS = {"AAPL": "AAPL_Adj_Close", "MSFT": "MSFT_Adj_Close", "NVDA": "NVDA_Adj_Close"}
LOCAL_RETRIEVED = "18 Nov 2026 at the latest (date the file was added to the repository)"

MODEL_PREMIUM = "Model price"
MANUAL_PREMIUM = "Entered premium"
HIST_VOL = "Historical"
CUSTOM_VOL = "Custom"
MAX_DAYS = 1095
DEFAULT_RATE_PCT = 3.0
DATE = "%d %b %Y"


@dataclass(frozen=True)
class Position:
    """Everything the tabs need: the shares held, the put, and the assumptions."""
    ticker: str
    shares: int
    S0: float            # last close (observed)
    K: float             # strike of the put (user choice)
    days: int            # calendar days to expiry (user choice)
    r: float             # risk-free rate, decimal (assumption)
    q: float             # dividend yield, decimal (assumption)
    sigma: float         # volatility, decimal (calculated or assumption)
    model_price: float   # Black–Scholes put value per share (calculated)
    premium: float       # premium actually paid per share
    premium_is_model: bool
    greeks: dict

    @property
    def T(self) -> float:
        return self.days / 365.0

    @property
    def value(self) -> float:
        return self.shares * self.S0


def money(x: float) -> str:
    return f"{x:,.2f}"


def signed(x: float) -> str:
    return f"{x:+,.2f}"


# -----------------------------------------------------------------------------
# Data: Yahoo Finance, with an explicit saved-CSV fallback
# -----------------------------------------------------------------------------
def clean_yahoo_history(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Standardise Yahoo daily data and report every row that was dropped."""
    if history is None or history.empty or "Close" not in history:
        raise ValueError("No usable daily price history on Yahoo Finance.")
    adjusted = "Adj Close" if "Adj Close" in history.columns else "Close"
    data = pd.DataFrame({
        "Close": pd.to_numeric(history["Close"], errors="coerce"),
        "Adjusted_Close": pd.to_numeric(history[adjusted], errors="coerce"),
    }).replace([np.inf, -np.inf], np.nan)
    received = len(data)
    data = data.dropna()
    after_missing = len(data)
    data = data[(data.Close > 0) & (data.Adjusted_Close > 0)]
    after_positive = len(data)
    data = data.loc[~data.index.duplicated(keep="last")].sort_index()
    report = {
        "Rows received": received,
        "Dropped: missing or infinite value": received - after_missing,
        "Dropped: price ≤ 0": after_missing - after_positive,
        "Dropped: duplicate date": after_positive - len(data),
        "Rows kept": len(data),
    }
    dates = pd.to_datetime(data.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    data.index = dates
    data.index.name = "Date"
    if len(data) < 30:
        raise ValueError("At least 30 valid closing prices are needed.")
    return data, report


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_yahoo(ticker: str, period: str) -> tuple[pd.DataFrame, dict[str, int], str]:
    history = yf.Ticker(ticker).history(
        period=period, interval="1d", auto_adjust=False, actions=False, timeout=15
    )
    data, report = clean_yahoo_history(history)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return data, report, fetched_at


def fallback_csv(ticker: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Saved download for three stocks, used only when Yahoo is unreachable."""
    if ticker not in LOCAL_COLS or not LOCAL_FILE.exists():
        raise ValueError("No saved file for this ticker.")
    raw = pd.read_csv(LOCAL_FILE, parse_dates=["Date"])
    col = LOCAL_COLS[ticker]
    if col not in raw:
        raise ValueError(f"Column {col} is missing from the saved file.")
    data = raw[["Date", col]].set_index("Date")
    # The saved file only holds adjusted closes: it is used for both columns.
    return clean_yahoo_history(pd.DataFrame({"Close": data[col], "Adj Close": data[col]}))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_risk_free() -> tuple[float, str] | None:
    """Latest 13-week US Treasury bill yield (^IRX), in percent."""
    try:
        close = yf.Ticker("^IRX").history(period="5d", interval="1d", timeout=10)["Close"].dropna()
        value = float(close.iloc[-1])
        if not -5.0 < value < 30.0:
            return None
        return round(value, 2), f"{close.index[-1]:{DATE}}"
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_expiries(ticker: str) -> tuple[str, ...]:
    return tuple(yf.Ticker(ticker).options)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_puts(ticker: str, expiry: str) -> pd.DataFrame:
    table = yf.Ticker(ticker).option_chain(expiry).puts
    if table is None or table.empty:
        raise ValueError("No quoted put for this expiry.")
    return table.copy()


# -----------------------------------------------------------------------------
# Presentation helpers
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# Tab 1 — the decision
# -----------------------------------------------------------------------------
def tab_decision(p: Position) -> None:
    summary = hedge_summary(p.S0, p.K, p.premium, p.T)
    N = p.shares
    source = "Black–Scholes model price" if p.premium_is_model else "entered premium"

    st.markdown(f"### Buy a put on {p.ticker} with strike {money(p.K)}, expiring in {p.days} days?")
    st.caption(
        f"Position: {N:,} shares × {money(p.S0)} = {money(p.value)}. "
        f"Premium used: {p.premium:,.4f} per share ({source}). "
        "Without the put = baseline scenario; with the put = alternative scenario."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Cost of protection", money(N * p.premium))
        st.caption(f"{summary['cost_pct']:.2%} of the position, paid today "
                   f"(≈ {summary['cost_pct_annual']:.2%} per year).")
    with c2:
        st.metric("Maximum loss with put", money(N * summary["max_loss"]))
        st.caption(f"{summary['max_loss'] / p.S0:.2%} of the position, however far the price falls.")
    with c3:
        st.metric("Put pays off below", money(summary["payoff_threshold"]))
        st.caption(f"A fall of more than {1 - summary['payoff_threshold'] / p.S0:.1%} "
                   "at expiry (strike − premium).")
    with c4:
        st.metric("Hedged position profits above", money(summary["breakeven"]))
        st.caption(f"A rise of {summary['breakeven'] / p.S0 - 1:.1%} "
                   "(current price + premium).")

    intrinsic = max(p.K - p.S0, 0.0)
    if p.premium < intrinsic:
        st.warning(f"The entered premium ({p.premium:,.4f}) is below the put's intrinsic value "
                   f"({intrinsic:,.4f}). No market would quote such a premium: check the input.")
    if p.model_price < 0.005:
        st.info("This strike is so far from the price that the model makes the put almost free: "
                "it only protects against an extreme fall. Try a strike closer to the price.")
    if N % 100:
        st.info(f"A standard option contract covers 100 shares, so {N:,} shares cannot be covered "
                "exactly. The calculations assume one put per share.")

    # --- Profit at expiry: baseline vs alternative
    low = 0.5 * min(p.S0, p.K)
    high = 1.5 * max(p.S0, p.K)
    prices = np.linspace(low, high, 201)
    unhedged, hedged = pnl_at_expiry(p.S0, p.K, p.premium, prices)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices, y=unhedged * N, name="Without put (baseline)",
                             line=dict(color=PURPLE, width=2.4, dash="dot")))
    fig.add_trace(go.Scatter(x=prices, y=hedged * N, name="With put (alternative)",
                             line=dict(color=TEAL, width=3)))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    strike_side, spot_side = ("top left", "top right") if p.K <= p.S0 else ("top right", "top left")
    fig.add_vline(x=p.S0, line_color=MUTED, line_dash="dot",
                  annotation_text="Current price", annotation_position=spot_side)
    fig.add_vline(x=p.K, line_color=AMBER, line_dash="dot",
                  annotation_text="Strike", annotation_position=strike_side)
    fig.update_xaxes(title="Share price at expiry (assumption)")
    fig.update_yaxes(title="Profit or loss on the position")
    show_chart(beautify(fig, "Profit or loss at expiry, without and with the put", 420))

    crash = 0.30
    crash_unhedged, crash_hedged = pnl_at_expiry(p.S0, p.K, p.premium, p.S0 * (1 - crash))
    if math.isclose(-float(crash_hedged), summary["max_loss"]):
        capped = "and no fall, however large, can cost more"
    else:
        capped = f"and the loss can never exceed {money(N * summary['max_loss'])}"
    reading(
        f"<b>In plain words.</b> Without the put, a {crash:.0%} fall costs "
        f"<b>{money(-float(crash_unhedged) * N)}</b>. With this put, the same fall costs "
        f"<b>{money(-float(crash_hedged) * N)}</b>, {capped}. "
        f"In exchange, {money(N * p.premium)} is paid today: "
        f"if the share ends above {money(summary['payoff_threshold'])}, the protection will have cost more "
        "than it paid back. The tool quantifies this trade-off; it does not say whether to buy."
    )

    # --- Which strike? Cost against protection
    st.markdown("#### Which strike? Cost against protection")
    levels = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05]
    rows = []
    others = {round(p.S0 * lvl, 2) for lvl in levels if abs(p.S0 * lvl - p.K) > 0.01 * p.S0}
    for strike in sorted(others | {round(p.K, 2)}):
        premium = black_scholes(p.S0, strike, p.T, p.r, p.sigma, "Put", p.q).price
        s = hedge_summary(p.S0, strike, premium, p.T)
        rows.append({
            "Strike": strike,
            "Strike / price": strike / p.S0,
            "Model premium / share": premium,
            "Cost (% of position)": s["cost_pct"],
            "Max loss (% of position)": s["max_loss"] / p.S0,
            "Pays off below": s["payoff_threshold"],
            "Chosen": "◀" if math.isclose(strike, round(p.K, 2)) else "",
        })
    table = pd.DataFrame(rows)
    show_table(table.style.format({
        "Strike": "{:,.2f}", "Strike / price": "{:.0%}", "Model premium / share": "{:,.4f}",
        "Cost (% of position)": "{:.2%}", "Max loss (% of position)": "{:.2%}", "Pays off below": "{:,.2f}",
    }))
    st.caption("Every row uses the model price, so strikes are compared under the same assumptions. "
               "A higher strike protects more and costs more.")
    grid = np.linspace(0.70, 1.10, 81) * p.S0
    premiums = np.array([black_scholes(p.S0, float(k), p.T, p.r, p.sigma, "Put", p.q).price for k in grid])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=(p.S0 - grid + premiums) / p.S0 * 100, y=premiums / p.S0 * 100,
                             name="Strikes from 70% to 110% of the price",
                             line=dict(color=TEAL, width=3),
                             customdata=grid, hovertemplate="Strike %{customdata:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[(p.S0 - p.K + p.model_price) / p.S0 * 100],
                             y=[p.model_price / p.S0 * 100], mode="markers", name="Chosen strike",
                             marker=dict(size=13, color=AMBER, line=dict(color="#101B31", width=2))))
    fig.update_xaxes(title="Maximum loss (% of position)")
    fig.update_yaxes(title="Cost of protection (% of position)")
    show_chart(beautify(fig, "A smaller possible loss costs more", 340))

    quoted_puts(p)


def use_contract(strike: float, days: int, premium: float) -> None:
    """Button callback: copy a quoted contract into the sidebar inputs."""
    st.session_state["strike"] = float(strike)
    st.session_state["days"] = int(min(MAX_DAYS, max(1, days)))
    st.session_state["premium_mode"] = MANUAL_PREMIUM
    st.session_state["premium_manual"] = float(max(0.01, round(premium, 4)))


def quoted_puts(p: Position) -> None:
    """Optional: real quoted put premiums, compared with the model price."""
    with st.expander("Premiums actually quoted on the market (Yahoo Finance) — optional"):
        st.caption("Quotes can be delayed, missing outside trading hours, or unavailable. "
                   "Options on US shares are American-style: a gap with the European model "
                   "is expected and is not an anomaly.")
        flag = f"chain_loaded_{p.ticker}"
        if st.button("Load quoted puts", key=f"chain_button_{p.ticker}"):
            st.session_state[flag] = True
        if not st.session_state.get(flag, False):
            return
        try:
            today = datetime.now(timezone.utc).date()
            days_to = {e: (date.fromisoformat(e) - today).days for e in fetch_expiries(p.ticker)}
            expiries = [e for e, d in days_to.items() if 1 <= d <= MAX_DAYS]
            if not expiries:
                st.info("No usable quoted expiry for this share.")
                return
            closest = int(np.argmin([abs(days_to[e] - p.days) for e in expiries]))
            expiry = st.selectbox("Quoted expiry", expiries, index=closest,
                                  format_func=lambda e: f"{e} (in {days_to[e]} days)",
                                  key=f"expiry_{p.ticker}")
            days_q = days_to[expiry]
            raw = fetch_puts(p.ticker, expiry)
            if "strike" not in raw:
                raise ValueError("The option chain holds no usable strikes.")
            raw = raw[(raw.strike >= 0.70 * p.S0) & (raw.strike <= 1.10 * p.S0)].sort_values("strike")
            if raw.empty:
                st.info("No quoted strike between 70% and 110% of the price for this expiry.")
                return

            def column(name: str) -> pd.Series:
                if name not in raw:
                    return pd.Series(np.nan, index=raw.index)
                return pd.to_numeric(raw[name], errors="coerce")

            bid, ask, last = column("bid"), column("ask"), column("lastPrice")
            has_mid = (bid > 0) & (ask > 0)
            quote = ((bid + ask) / 2).where(has_mid, last)
            model = raw.strike.map(
                lambda k: black_scholes(p.S0, float(k), days_q / 365.0, p.r, p.sigma, "Put", p.q).price
            )
            table = pd.DataFrame({
                "Strike": raw.strike.astype(float),
                "Bid": bid, "Ask": ask,
                "Quoted premium": quote,
                "Source": np.where(has_mid, "bid/ask midpoint", "last price"),
                "BS model": model,
                "Quoted − model": quote - model,
                "Yahoo implied vol.": column("impliedVolatility"),
            }).reset_index(drop=True)
            show_table(table.style.format({
                "Strike": "{:,.2f}", "Bid": "{:,.2f}", "Ask": "{:,.2f}", "Quoted premium": "{:,.4f}",
                "BS model": "{:,.4f}", "Quoted − model": "{:+,.4f}", "Yahoo implied vol.": "{:.1%}",
            }, na_rep="—"))
            st.caption(f"Model computed with the tool's volatility ({p.sigma:.2%}) and the quoted expiry "
                       f"({days_q} days). A quoted premium above the model means the market expects "
                       "more volatility than the history shows.")

            usable = table[table["Quoted premium"] > 0]
            if usable.empty:
                st.info("No usable quoted premium for this expiry.")
                return
            strikes = usable["Strike"].tolist()
            chosen = st.selectbox("Contract to use in the tool", strikes,
                                  index=int(np.argmin(np.abs(np.asarray(strikes) - p.K))),
                                  format_func=lambda k: f"Strike {k:,.2f}",
                                  key=f"quoted_strike_{p.ticker}_{expiry}")
            row = usable[usable["Strike"] == chosen].iloc[0]
            st.button(
                f"Use this contract: strike {chosen:,.2f}, premium {row['Quoted premium']:,.4f}",
                on_click=use_contract, args=(chosen, days_q, float(row["Quoted premium"])),
                key=f"use_contract_{p.ticker}",
            )
        except Exception as exc:
            st.warning(f"Quoted puts unavailable: {exc}")


# -----------------------------------------------------------------------------
# Tab 2 — a market shock before expiry
# -----------------------------------------------------------------------------
def tab_scenario(p: Position) -> dict:
    N = p.shares
    st.markdown("### What if the market moves before expiry?")
    st.write("The chart in the Decision tab is only true at expiry. Before that, the put is worth more "
             "than its immediate payoff: its value depends on the price, the volatility and the time "
             "left. Choose a shock and compare the position without and with the put.")
    a, b, c = st.columns(3)
    with a:
        spot_pct = st.slider("Change in share price (%)", -50, 50, -20, 1, key="shock_spot")
    with b:
        vol_pp = st.slider("Change in volatility (percentage points)", -20, 40, 10, 1, key="shock_vol",
                           help="In a crash, volatility usually rises.")
    with c:
        elapsed = st.slider("Days elapsed", 0, p.days, min(30, p.days), 1, key=f"shock_days_{p.days}")

    S1 = p.S0 * (1 + spot_pct / 100.0)
    sigma1 = max(1e-4, p.sigma + vol_pp / 100.0)
    T1 = (p.days - elapsed) / 365.0
    if p.sigma + vol_pp / 100.0 <= 0:
        st.warning("This shock would give a zero or negative volatility, which is meaningless: "
                   "it is set to 0.01% instead.")
    put1 = black_scholes(S1, p.K, T1, p.r, sigma1, "Put", p.q).price
    unhedged = N * (S1 - p.S0)
    hedged = N * (S1 - p.S0 + put1 - p.premium)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Without put (baseline)", signed(unhedged))
    m2.metric("With put (alternative)", signed(hedged))
    m3.metric("Gain from the protection", signed(hedged - unhedged))
    m4.metric("Put value / share", f"{put1:,.4f}", delta=f"{put1 - p.premium:+,.4f} vs premium paid")

    left, right = st.columns([0.8, 1.2])
    with left:
        fig = go.Figure(go.Bar(
            x=["Without put", "With put"], y=[unhedged, hedged],
            marker_color=[PURPLE, TEAL], text=[signed(unhedged), signed(hedged)], textposition="outside",
        ))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_yaxes(title="Profit or loss on the position")
        show_chart(beautify(fig, "Chosen scenario", 400))
    with right:
        shocks = np.linspace(-50, 50, 101)
        spots = p.S0 * (1 + shocks / 100.0)
        before = np.array([
            black_scholes(float(s), p.K, T1, p.r, sigma1, "Put", p.q).price for s in spots
        ])
        at_expiry = pnl_at_expiry(p.S0, p.K, p.premium, spots)[1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=N * (spots - p.S0), name="Without put",
                                 line=dict(color=PURPLE, width=2.2, dash="dot")))
        fig.add_trace(go.Scatter(x=shocks, y=N * (spots - p.S0 + before - p.premium),
                                 name=f"With put, after {elapsed} days", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=shocks, y=N * at_expiry, name="With put, at expiry",
                                 line=dict(color=AMBER, width=1.8, dash="dash")))
        fig.add_trace(go.Scatter(x=[spot_pct], y=[hedged], mode="markers", name="Chosen scenario",
                                 marker=dict(size=13, color="#F8FAFC", line=dict(color="#101B31", width=2))))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_xaxes(title="Change in share price (%)")
        fig.update_yaxes(title="Profit or loss on the position")
        show_chart(beautify(fig, "Every price shock, at the scenario's volatility and date", 400))

    if hedged > unhedged:
        verdict = (f"In this scenario the put improves the result by <b>{money(hedged - unhedged)}</b>: "
                   f"{signed(hedged)} instead of {signed(unhedged)}.")
    else:
        verdict = (f"In this scenario the put costs <b>{money(unhedged - hedged)}</b> more than it pays back: "
                   f"{signed(hedged)} instead of {signed(unhedged)}. That is the price of insurance when "
                   "the accident does not happen.")
    reading(f"<b>In plain words.</b> {verdict} All these figures recompute the put with the full formula "
            "(“repricing”), using the new price, the new volatility and the time left.")
    if T1 == 0:
        st.info("All days have elapsed: the put is worth exactly its payoff at expiry.")
    return {"spot_pct": spot_pct, "vol_pp": (sigma1 - p.sigma) * 100.0, "elapsed": elapsed,
            "S1": S1, "sigma1": sigma1, "T1": T1, "put1": put1}


# -----------------------------------------------------------------------------
# Tab 3 — the mathematics: Taylor approximation against full repricing
# -----------------------------------------------------------------------------
def tab_taylor(p: Position, scenario: dict) -> None:
    N = p.shares
    g = p.greeks
    st.markdown("### Can the sensitivities shortcut be trusted?")
    st.write("Brokers display a put's Delta and Gamma. They let you estimate, without recomputing "
             "anything, how the put reacts to a move in the share price: this is a Taylor expansion "
             "of the put's value around the current price.")
    st.latex(r"P(S_0+\Delta S)-P(S_0)\;\approx\;\underbrace{\Delta\cdot\Delta S}_{\text{1st order}}"
             r"\;+\;\underbrace{\tfrac12\,\Gamma\cdot(\Delta S)^2}_{\text{2nd order}}"
             r"\qquad \Delta=\frac{\partial P}{\partial S},\quad \Gamma=\frac{\partial^2 P}{\partial S^2}")

    k1, k2, k3 = st.columns(3)
    k1.metric("Put Delta", f"{g['Delta']:+.4f}", help="Change in the put for +1 in the share price.")
    k2.metric("Put Gamma", f"{g['Gamma']:.5f}", help="Change in Delta for +1 in the share price.")
    with k3:
        tolerance_pct = st.number_input(
            "Tolerated error (% of the position's value)", min_value=0.01, max_value=10.0,
            value=0.50, step=0.05, key="tolerance",
            help="Beyond this error the approximation is no longer considered acceptable.")
    tolerance = tolerance_pct / 100.0 * p.value

    shocks = np.arange(-50.0, 50.5, 0.5)
    dS = p.S0 * shocks / 100.0
    exact = np.array([
        black_scholes(p.S0 + float(d), p.K, p.T, p.r, p.sigma, "Put", p.q).price for d in dS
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
        fig.update_yaxes(title="Change in put value / share")
        show_chart(beautify(fig, "Change in the put: three ways to compute it", 400))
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
        "Delta alone assumes the put always protects in the same proportion. In reality, the further the "
        "price falls, the more the put protects (its Delta moves towards −1): the linear approximation "
        "<b>underestimates the protection in a crash</b>, exactly when it matters. For small day-to-day "
        "moves the shortcut is enough; to decide on a hedge against a large fall, full repricing is "
        "needed (Scenario tab)."
    )

    st.markdown("#### Breakdown of the chosen scenario")
    dS_s = scenario["S1"] - p.S0
    terms = taylor_terms(g, dS_s, scenario["vol_pp"], scenario["elapsed"])
    exact_s = scenario["put1"] - p.model_price
    total = sum(terms.values())
    rows = [
        ("Delta · ΔS", f"{g['Delta']:+.4f} × {dS_s:+,.2f}", terms["Delta"]),
        ("½ · Gamma · ΔS²", f"0.5 × {g['Gamma']:.5f} × {dS_s:,.2f}²", terms["Gamma"]),
        ("Vega · Δσ", f"{g['Vega']:.4f} × {scenario['vol_pp']:+.1f} pt", terms["Vega"]),
        ("Theta · days", f"{g['Theta']:+.4f} × {scenario['elapsed']} d", terms["Theta"]),
        ("Sum of the terms (Taylor)", "", total),
        ("Full repricing", "P(scenario) − P(today)", exact_s),
        ("Approximation error", "", total - exact_s),
    ]
    table = pd.DataFrame(rows, columns=["Term", "Calculation", "Per share"])
    table["For the position"] = table["Per share"] * N
    show_table(table.style.format({"Per share": "{:+,.4f}", "For the position": "{:+,.2f}"}))
    st.caption(f"Scenario from the previous tab: price {scenario['spot_pct']:+d}%, volatility "
               f"{scenario['vol_pp']:+.1f} pt, {scenario['elapsed']} days elapsed. Vega and Theta add "
               "the effects of volatility and time. Cross terms are ignored, hence the error.")


# -----------------------------------------------------------------------------
# Tab 4 — one complete numerical example, from source data to decision
# -----------------------------------------------------------------------------
def tab_example(p: Position, data: pd.DataFrame, returns: pd.Series,
                hist_sigma: float, sigma_is_hist: bool) -> None:
    st.markdown("### One complete example, from the data to the result")
    st.markdown(TAGS, unsafe_allow_html=True)

    st.markdown("#### 1. The variables")
    sigma_nature = "Calculated (step 2)" if sigma_is_hist else "Assumption (entered)"
    variables = pd.DataFrame([
        ("S", "Share price (last close)", "currency / share", f"{p.S0:,.2f}", "Observed"),
        ("K", "Strike of the put", "currency / share", f"{p.K:,.2f}", "Assumption (choice)"),
        ("T", "Time to expiry", "years (days / 365)", f"{p.days} / 365 = {p.T:.4f}", "Assumption (choice)"),
        ("σ", "Annual volatility", "decimal / year", f"{p.sigma:.4f}", sigma_nature),
        ("r", "Risk-free rate", "decimal / year", f"{p.r:.4f}", "Assumption (default: US Treasury bill)"),
        ("q", "Dividend yield", "decimal / year", f"{p.q:.4f}", "Assumption"),
        ("N", "Number of shares held", "shares", f"{p.shares:,}", "Assumption (choice)"),
    ], columns=["Symbol", "Meaning", "Unit", "Value", "Nature"])
    show_table(variables)

    st.markdown("#### 2. From observed closes to volatility")
    tail = pd.DataFrame({
        "Date": data.index[-6:].strftime(DATE),
        "Adjusted close (observed)": data["Adjusted_Close"].iloc[-6:].to_numpy(),
        "Log return (calculated)": returns.reindex(data.index[-6:]).to_numpy(),
    })
    show_table(tail.style.format({"Adjusted close (observed)": "{:,.4f}",
                                  "Log return (calculated)": "{:+.6f}"}, na_rep="—"))
    p_t, p_prev = float(data["Adjusted_Close"].iloc[-1]), float(data["Adjusted_Close"].iloc[-2])
    daily = float(returns.std(ddof=1))
    st.latex(rf"r_t=\ln\!\left(\frac{{P_t}}{{P_{{t-1}}}}\right)"
             rf"=\ln\!\left(\frac{{{p_t:.4f}}}{{{p_prev:.4f}}}\right)={math.log(p_t / p_prev):+.6f}")
    st.latex(rf"\hat\sigma=s\cdot\sqrt{{{TRADING_DAYS}}}={daily:.6f}\times{math.sqrt(TRADING_DAYS):.4f}"
             rf"={hist_sigma:.4f}\quad(\text{{standard deviation of }}{len(returns)}\text{{ returns}})")
    if not sigma_is_hist:
        st.caption(f"Historical volatility is {hist_sigma:.2%}, but a custom volatility "
                   f"of {p.sigma:.2%} is used below.")

    st.markdown("#### 3. The price of the put (Black–Scholes–Merton)")
    log_moneyness = math.log(p.S0 / p.K)
    drift = (p.r - p.q + 0.5 * p.sigma**2) * p.T
    vol_root = p.sigma * math.sqrt(p.T)
    d1, d2 = black_scholes(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q)[1:]
    disc_k = p.K * math.exp(-p.r * p.T)
    disc_s = p.S0 * math.exp(-p.q * p.T)
    st.latex(rf"d_1=\frac{{\ln(S/K)+(r-q+\sigma^2/2)\,T}}{{\sigma\sqrt{{T}}}}"
             rf"=\frac{{{log_moneyness:+.5f}{drift:+.5f}}}{{{vol_root:.5f}}}={d1:+.5f}")
    st.latex(rf"d_2=d_1-\sigma\sqrt{{T}}={d1:+.5f}-{vol_root:.5f}={d2:+.5f}")
    st.latex(rf"N(-d_1)={norm.cdf(-d1):.5f}\qquad N(-d_2)={norm.cdf(-d2):.5f}")
    st.latex(rf"P=Ke^{{-rT}}N(-d_2)-Se^{{-qT}}N(-d_1)"
             rf"={disc_k:.4f}\times{norm.cdf(-d2):.5f}-{disc_s:.4f}\times{norm.cdf(-d1):.5f}"
             rf"={p.model_price:.4f}")
    st.caption("N is the cumulative distribution function of the standard normal distribution. "
               "N(−d₂) is the probability, within the model (the “risk-neutral” one), that the put "
               "ends up exercised.")

    st.markdown("#### 4. From the price to the decision")
    summary = hedge_summary(p.S0, p.K, p.premium, p.T)
    if not p.premium_is_model:
        st.caption(f"The entered premium ({p.premium:,.4f}) replaces the model price ({p.model_price:,.4f}).")
    st.latex(rf"\text{{Cost}}=N\cdot p={p.shares}\times{p.premium:.4f}={p.shares * p.premium:,.2f}")
    st.latex(rf"\text{{Maximum loss}}=N\,(S-K+p)={p.shares}\times({p.S0:.2f}-{p.K:.2f}+{p.premium:.4f})"
             rf"={p.shares * summary['max_loss']:,.2f}")
    st.latex(rf"\text{{Put pays off below}}=K-p={p.K:.2f}-{p.premium:.4f}"
             rf"={summary['payoff_threshold']:,.2f}")
    reading(
        f"<b>What this means.</b> Protecting {p.shares:,} {p.ticker} shares for {p.days} days costs "
        f"{money(p.shares * p.premium)}. The loss is then capped at {money(p.shares * summary['max_loss'])} "
        f"({summary['max_loss'] / p.S0:.1%} of the position) instead of possibly reaching its whole value, "
        f"and the protection only earns back its premium if the price falls below "
        f"{money(summary['payoff_threshold'])}."
    )


# -----------------------------------------------------------------------------
# Tab 5 — the data and where it comes from
# -----------------------------------------------------------------------------
def tab_data(p: Position, period: str, data: pd.DataFrame, returns: pd.Series, report: dict[str, int],
             provenance: str, fetched_at: str, is_fallback: bool) -> None:
    st.markdown("### Data used and traceability")
    st.markdown(TAGS, unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Source")
        show_table(pd.DataFrame([
            ("Provider", provenance),
            ("Link", f"https://finance.yahoo.com/quote/{p.ticker}/history"),
            ("Observation period", f"{data.index[0]:{DATE}} → {data.index[-1]:{DATE}}"),
            ("Retrieval date", fetched_at),
            ("Frequency", "daily (trading days)"),
            ("Fields used", "Close (current price), Adj Close (returns)"),
            ("Unit", "the share's quote currency, per share"),
        ], columns=["Item", "Value"]))
    with right:
        st.markdown("#### Cleaning")
        show_table(pd.DataFrame(list(report.items()), columns=["Step", "Rows"]))
        st.caption("Returns are computed on the adjusted close (dividends and stock splits corrected "
                   "by Yahoo); otherwise a dividend payment would look like a fall in price. "
                   "The first day has no return.")
    if is_fallback:
        st.warning("Saved file: only adjusted closes are available, and they also serve as the "
                   "current price. The figures are not up to date.")

    fig = go.Figure(go.Scatter(x=data.index, y=data["Adjusted_Close"], name="Adjusted close",
                               line=dict(color=TEAL, width=2.4), fill="tozeroy",
                               fillcolor="rgba(45,212,191,0.06)"))
    fig.update_yaxes(title="Adjusted close (currency / share)")
    show_chart(beautify(fig, f"{p.ticker} · observed adjusted closes", 360))

    rolling = returns.rolling(30).std(ddof=1) * math.sqrt(TRADING_DAYS) * 100
    fig = go.Figure(go.Scatter(x=rolling.index, y=rolling, name="30-day volatility",
                               line=dict(color=AMBER, width=2.4)))
    fig.add_hline(y=p.sigma * 100, line=dict(color=TEAL, dash="dot"),
                  annotation_text="Volatility used by the tool")
    fig.update_yaxes(title="Annualised volatility (%)")
    show_chart(beautify(fig, "Rolling 30-day volatility (calculated)", 320))
    st.caption("Volatility is not constant over time, whereas the model assumes it is: "
               "this is its main limit (Validation & limits tab).")

    export = data.copy()
    export["Log_Return"] = returns.reindex(export.index)
    export.insert(0, "Ticker", p.ticker)
    export.insert(1, "Source", provenance)
    export.insert(2, "Retrieved", fetched_at)
    st.download_button("↓ Download the data and returns (CSV)",
                       export.reset_index().to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"optionlab_{p.ticker}_{data.index[-1]:%Y%m%d}.csv", mime="text/csv")
    st.caption(f"Chosen window: {PERIODS[period]}. This file lets you redo every calculation by hand.")


# -----------------------------------------------------------------------------
# Tab 6 — validation and limits
# -----------------------------------------------------------------------------
def extreme_cases(p: Position) -> pd.DataFrame:
    """Run the pricer on extreme and invalid inputs and compare with theory."""
    forward_gap = p.K * math.exp(-p.r * p.T) - p.S0 * math.exp(-p.q * p.T)
    deep_itm = 5 * p.S0
    cases = [
        ("Normal case: the chosen put, positive and below the discounted strike",
         None, lambda: black_scholes(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q).price),
        ("Expiry today (T = 0): immediate payoff max(K − S, 0)",
         max(p.K - p.S0, 0.0), lambda: black_scholes(p.S0, p.K, 0.0, p.r, p.sigma, "Put", p.q).price),
        ("Strike at 20% of the price: worthless put",
         0.0, lambda: black_scholes(p.S0, 0.2 * p.S0, p.T, p.r, p.sigma, "Put", p.q).price),
        ("Strike at 5 times the price: K·e^(−rT) − S·e^(−qT)",
         deep_itm * math.exp(-p.r * p.T) - p.S0 * math.exp(-p.q * p.T),
         lambda: black_scholes(p.S0, deep_itm, p.T, p.r, p.sigma, "Put", p.q).price),
        ("Volatility of 0.01%: max(K·e^(−rT) − S·e^(−qT), 0)",
         max(forward_gap, 0.0), lambda: black_scholes(p.S0, p.K, p.T, p.r, 1e-4, "Put", p.q).price),
        ("Invalid input: volatility = 0", "reject",
         lambda: black_scholes(p.S0, p.K, p.T, p.r, 0.0, "Put", p.q).price),
        ("Invalid input: negative strike", "reject",
         lambda: black_scholes(p.S0, -10.0, p.T, p.r, p.sigma, "Put", p.q).price),
    ]
    rows = []
    for name, expected, run in cases:
        try:
            got = run()
            if expected == "reject":
                rows.append((name, "Error message", f"{got:,.4f}", "Check"))
            elif expected is None:
                ok = 0 < got < p.K * math.exp(-p.r * p.T)
                rows.append((name, f"between 0 and {p.K * math.exp(-p.r * p.T):,.4f}", f"{got:,.4f}",
                             "OK" if ok else "Check"))
            else:
                ok = abs(got - expected) <= 1e-3 * max(1.0, abs(expected))
                rows.append((name, f"{expected:,.4f}", f"{got:,.4f}", "OK" if ok else "Check"))
        except ValueError as exc:
            rows.append((name, "Error message" if expected == "reject" else str(expected),
                         f"Rejected: {exc}", "OK" if expected == "reject" else "Check"))
    return pd.DataFrame(rows, columns=["Test", "Expected", "Obtained", "Verdict"])


def tab_validation(p: Position, hist_sigma: float, provenance: str, fetched_at: str,
                   data: pd.DataFrame, returns: pd.Series) -> None:
    st.markdown("### Are the results right, and how far can they be trusted?")

    st.markdown("#### 1. Published reference value")
    hull_call = black_scholes(42, 40, 0.5, 0.10, 0.20, "Call").price
    hull_put = black_scholes(42, 40, 0.5, 0.10, 0.20, "Put").price
    show_table(pd.DataFrame([
        ("European call", 4.76, hull_call, abs(hull_call - 4.76)),
        ("European put", 0.81, hull_put, abs(hull_put - 0.81)),
    ], columns=["Option", "Published value", "OptionLab value", "Gap"]).style.format(
        {"Published value": "{:.2f}", "OptionLab value": "{:.4f}", "Gap": "{:.4f}"}))
    st.caption("Example from J. Hull, “Options, Futures, and Other Derivatives”, Black–Scholes–Merton "
               "chapter: S = 42, K = 40, r = 10%, σ = 20%, T = 0.5 year. "
               "The gaps come from the textbook rounding to two decimals.")

    st.markdown("#### 2. A second, independent method on the chosen put")
    try:
        tree_eu = binomial_price(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q, steps=500)
        tree_am = binomial_price(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q, steps=500, american=True)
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
    for name, (formula, reference) in consistency_checks(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q).items():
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
        costs = [black_scholes(p.S0, p.K, p.T, p.r, float(v), "Put", p.q).price * p.shares for v in vols]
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
                   f"(Vega). The history gives {hist_sigma:.2%}; the market may expect a different one.")
    with right:
        st.markdown("**The model is European; options on shares are often American.**")
        if tree_eu is not None:
            e1, e2 = st.columns(2)
            e1.metric("American put (tree)", f"{tree_am:,.4f}")
            e2.metric("Extra value of early exercise", f"{tree_am - tree_eu:+.4f}")
            st.caption("An American put can be exercised before expiry, so it is worth at least as "
                       "much as the European put. The tool therefore underestimates the premium of "
                       "a quoted put by about this amount per share.")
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
        "app": "OptionLab", "decision": "protective put", "ticker": p.ticker,
        "data_source": provenance, "retrieved": fetched_at,
        "date_first": str(data.index[0].date()), "date_last": str(data.index[-1].date()),
        "n_prices": len(data), "n_log_returns": len(returns), "historical_sigma_annual": hist_sigma,
        "inputs": {"shares": p.shares, "S": p.S0, "K": p.K, "days": p.days, "T_years": p.T,
                   "r_decimal": p.r, "q_decimal": p.q, "sigma_decimal": p.sigma},
        "put_model_price_per_share": p.model_price, "premium_used_per_share": p.premium,
        "greeks_per_share": p.greeks, "hedge_summary_per_share": hedge_summary(p.S0, p.K, p.premium, p.T),
        "binomial_500_steps": {"european": tree_eu, "american": tree_am},
        "hull_reference": {"call": hull_call, "put": hull_put},
    }
    st.download_button("↓ Export the inputs and results (JSON)",
                       json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                       file_name=f"optionlab_{p.ticker}.json", mime="application/json")


# -----------------------------------------------------------------------------
# Page
# -----------------------------------------------------------------------------
def main() -> None:
    style_app()
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">◈ OPTIONLAB · DECISION TOOL</div>
        <div class="hero-title">Should I protect my shares with a <span style="color:#5EEAD4">put</span>?</div>
        <p class="hero-sub">For a retail investor who owns shares and fears a fall in the price:
        what the protection costs, what maximum loss it guarantees, and how far the price must fall
        before it pays off. A teaching tool, not investment advice.</p>
    </div>
    """, unsafe_allow_html=True)

    # --- 1. Which share?
    st.sidebar.markdown("### ① The share you hold")
    ticker = st.sidebar.text_input(
        "Yahoo Finance ticker", "AAPL", max_chars=24,
        help="Examples: AAPL, MSFT, NVDA, MC.PA, NESN.SW.",
    ).strip().upper()
    period = st.sidebar.selectbox("History used for volatility", list(PERIODS), index=1,
                                  format_func=PERIODS.get)
    if st.sidebar.button("↻ Refresh the data", width="stretch"):
        fetch_yahoo.clear()
        fetch_risk_free.clear()
        fetch_expiries.clear()
        fetch_puts.clear()
    if not re.fullmatch(r"[A-Z0-9.^=\-]{1,24}", ticker):
        st.warning("Enter a valid Yahoo ticker: letters, digits, dot or hyphen "
                   "(examples: AAPL, MC.PA).")
        st.stop()

    try:
        with st.spinner(f"Fetching {ticker} from Yahoo Finance…"):
            data, report, fetched_at = fetch_yahoo(ticker, period)
        provenance, is_fallback = "Yahoo Finance via yfinance", False
    except Exception as exc:
        try:
            data, report = fallback_csv(ticker)
        except Exception:
            st.error(f"Could not fetch {ticker} from Yahoo Finance: {exc}")
            st.info("Check the ticker or try again in a few minutes: Yahoo sometimes limits "
                    "requests. AAPL, MSFT and NVDA have a saved local file.")
            st.stop()
        provenance, is_fallback = "Yahoo Finance, saved file optionlab_data.csv", True
        fetched_at = LOCAL_RETRIEVED
        st.warning(f"Yahoo Finance is unavailable ({exc}). Using the saved file for {ticker}: "
                   f"prices stop on {data.index[-1]:{DATE}} and are not current.")

    try:
        hist_sigma, returns = historical_volatility(data["Adjusted_Close"])
    except ValueError as exc:
        st.error(f"Could not estimate the volatility of {ticker}: {exc}")
        st.stop()
    S0 = float(data["Close"].iloc[-1])

    # --- Defaults, reset whenever the share or its data change
    strike_step = 0.05 if S0 < 5 else (0.5 if S0 < 25 else (1.0 if S0 < 100 else 5.0))
    context = (ticker, period, is_fallback)
    if st.session_state.get("_context") != context or "strike" not in st.session_state:
        st.session_state["_context"] = context
        st.session_state["strike"] = float(max(0.01, round(0.95 * S0 / strike_step) * strike_step))
        st.session_state["premium_mode"] = MODEL_PREMIUM
        st.session_state["sigma_mode"] = HIST_VOL
    risk_free = fetch_risk_free()
    st.session_state.setdefault("shares", 100)
    st.session_state.setdefault("days", 182)
    st.session_state.setdefault("r_pct", risk_free[0] if risk_free else DEFAULT_RATE_PCT)
    st.session_state.setdefault("q_pct", 0.0)

    shares = int(st.sidebar.number_input("Number of shares held", min_value=1, max_value=1_000_000,
                                         step=100, key="shares"))

    # --- 2. Which put?
    st.sidebar.markdown("### ② The put you are considering")
    K = float(st.sidebar.number_input(
        "Strike K (share's currency)", min_value=0.01, step=float(strike_step), key="strike",
        help=f"Guaranteed selling price. Last close: {S0:,.2f}. "
             "A protective put usually has a strike a little below the price."))
    days = int(st.sidebar.number_input("Expiry (calendar days)", min_value=1, max_value=MAX_DAYS,
                                       step=1, key="days",
                                       help="How long the protection lasts. 182 days ≈ 6 months."))
    premium_box = st.sidebar.container()

    # --- 3. Assumptions
    st.sidebar.markdown("### ③ Model assumptions")
    sigma_mode = st.sidebar.radio("Volatility", [HIST_VOL, CUSTOM_VOL], horizontal=True, key="sigma_mode")
    if sigma_mode == HIST_VOL:
        sigma = hist_sigma
        st.sidebar.caption(f"σ = {hist_sigma:.2%} per year, calculated from {len(returns)} observed returns.")
    else:
        st.session_state.setdefault("sigma_pct", float(min(300.0, max(1.0, round(hist_sigma * 100, 2)))))
        sigma = st.sidebar.number_input("Annual volatility σ (%)", min_value=1.0, max_value=300.0,
                                        step=0.5, key="sigma_pct") / 100.0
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
    model_price = black_scholes(S0, K, T, r, sigma, "Put", q).price
    greeks = calculate_greeks(S0, K, T, r, sigma, "Put", q)

    with premium_box:
        premium_mode = st.radio("Put premium", [MODEL_PREMIUM, MANUAL_PREMIUM], horizontal=True,
                                key="premium_mode",
                                help="The Black–Scholes model price, or the premium actually quoted.")
        if premium_mode == MANUAL_PREMIUM:
            st.session_state.setdefault("premium_manual", float(max(0.01, round(model_price, 2))))
            premium = float(st.number_input("Premium paid per share", min_value=0.01, step=0.05,
                                            key="premium_manual"))
            st.caption(f"Model price for comparison: {model_price:,.4f}.")
        else:
            premium = model_price
            st.caption(f"Black–Scholes: {model_price:,.4f} per share.")

    with st.sidebar.expander("About"):
        st.write("Black–Scholes–Merton model for European options. Data: "
                 "[Yahoo Finance](https://finance.yahoo.com/) via yfinance, daily closes, "
                 "not real time. Academic project.")

    p = Position(ticker=ticker, shares=shares, S0=S0, K=K, days=days, r=r, q=q, sigma=sigma,
                 model_price=model_price, premium=premium,
                 premium_is_model=premium_mode == MODEL_PREMIUM, greeks=greeks)

    # --- Header
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Last close", money(S0),
              help=f"Observed on {data.index[-1]:{DATE}}. Not a real-time price.")
    h2.metric("Position value", money(p.value), help=f"{shares:,} shares × last close.")
    h3.metric("Historical volatility", f"{hist_sigma:.2%}",
              help=f"Calculated from {len(returns)} daily returns, annualised with √252.")
    h4.metric("Put premium / share", f"{premium:,.4f}",
              help="Black–Scholes model price." if p.premium_is_model else "Premium entered by the user.")
    st.caption(f"{provenance} · data from {data.index[0]:{DATE}} to {data.index[-1]:{DATE}} · "
               f"retrieved {fetched_at} · amounts in the share's quote currency.")

    tabs = st.tabs(["🛡️ Decision", "⇄ Scenario", "∂ Taylor vs repricing", "✎ Worked example",
                    "◫ Data", "◎ Validation & limits"])
    with tabs[0]:
        tab_decision(p)
    with tabs[1]:
        scenario = tab_scenario(p)
    with tabs[2]:
        tab_taylor(p, scenario)
    with tabs[3]:
        tab_example(p, data, returns, hist_sigma, sigma_mode == HIST_VOL)
    with tabs[4]:
        tab_data(p, period, data, returns, report, provenance, fetched_at, is_fallback)
    with tabs[5]:
        tab_validation(p, hist_sigma, provenance, fetched_at, data, returns)

    st.divider()
    st.caption("OPTIONLAB · Academic project · Prices are theoretical: neither investment advice nor "
               "an executable quote. Yahoo Finance data via yfinance, subject to availability.")


if __name__ == "__main__":
    main()
