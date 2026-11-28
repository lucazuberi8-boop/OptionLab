"""Optional section of the Decision tab: real quoted premiums against the model price."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from optionlab.config import MANUAL_PREMIUM, MAX_DAYS
from optionlab.market_data import fetch_expiries, fetch_options
from optionlab.position import Position
from optionlab.pricing import black_scholes
from optionlab.ui import show_table

# Quoted strikes shown, as a fraction of the share price.
STRIKE_RANGE = {"Put": (0.70, 1.10), "Call": (0.90, 1.30)}


def use_contract(strike: float, days: int, premium: float) -> None:
    """Button callback: copy a quoted contract into the sidebar inputs."""
    st.session_state["strike"] = float(strike)
    st.session_state["days"] = int(min(MAX_DAYS, max(1, days)))
    st.session_state["premium_mode"] = MANUAL_PREMIUM
    st.session_state["premium_manual"] = float(max(0.01, round(premium, 4)))


def quoted_options(p: Position) -> None:
    """Optional: real quoted put or call premiums, compared with the model price."""
    opt = p.opt
    with st.expander("Premiums actually quoted on the market (Yahoo Finance) — optional"):
        st.caption("Quotes can be delayed, missing outside trading hours, or unavailable. "
                   "Options on US shares are American-style: a gap with the European model "
                   "is expected and is not an anomaly.")
        flag = f"chain_loaded_{p.ticker}"
        if st.button(f"Load quoted {opt}s", key=f"chain_button_{p.ticker}"):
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
            raw = fetch_options(p.ticker, expiry, p.option_type)
            if "strike" not in raw:
                raise ValueError("The option chain holds no usable strikes.")
            lowest, highest = STRIKE_RANGE[p.option_type]
            raw = raw[(raw.strike >= lowest * p.S0) & (raw.strike <= highest * p.S0)].sort_values("strike")
            if raw.empty:
                st.info(f"No quoted strike between {lowest:.0%} and {highest:.0%} of the price "
                        "for this expiry.")
                return

            def column(name: str) -> pd.Series:
                if name not in raw:
                    return pd.Series(np.nan, index=raw.index)
                return pd.to_numeric(raw[name], errors="coerce")

            bid, ask, last = column("bid"), column("ask"), column("lastPrice")
            has_mid = (bid > 0) & (ask > 0)
            quote = ((bid + ask) / 2).where(has_mid, last)
            model = raw.strike.map(
                lambda k: black_scholes(p.S0, float(k), days_q / 365.0, p.r, p.sigma, p.option_type, p.q).price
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
                                  key=f"quoted_strike_{p.ticker}_{expiry}_{opt}")
            row = usable[usable["Strike"] == chosen].iloc[0]
            st.button(
                f"Use this contract: strike {chosen:,.2f}, premium {row['Quoted premium']:,.4f}",
                on_click=use_contract, args=(chosen, days_q, float(row["Quoted premium"])),
                key=f"use_contract_{p.ticker}",
            )
        except Exception as exc:
            st.warning(f"Quoted {opt}s unavailable: {exc}")
