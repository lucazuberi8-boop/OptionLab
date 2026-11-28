"""Market data: Yahoo Finance daily prices, with a saved CSV as an explicit fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from optionlab.config import DATE, LOCAL_COLS, LOCAL_FILE, LOCAL_RETRIEVED
from optionlab.pricing import historical_volatility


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
def fetch_options(ticker: str, expiry: str, option_type: str) -> pd.DataFrame:
    """Quoted puts or calls of one expiry, from the Yahoo Finance option chain."""
    chain = yf.Ticker(ticker).option_chain(expiry)
    table = chain.puts if option_type == "Put" else chain.calls
    if table is None or table.empty:
        raise ValueError(f"No quoted {option_type.lower()} for this expiry.")
    return table.copy()


def clear_caches() -> None:
    """Forget every downloaded value, so the next run fetches fresh data."""
    for cached in (fetch_yahoo, fetch_risk_free, fetch_expiries, fetch_options):
        cached.clear()


class DataUnavailable(Exception):
    """Neither Yahoo Finance nor the saved file could provide prices."""


@dataclass(frozen=True)
class Market:
    """The price history of one share and everything derived from it."""
    ticker: str
    period: str               # Yahoo code of the history window, e.g. "1y"
    data: pd.DataFrame        # Close and Adjusted_Close, indexed by date (observed)
    returns: pd.Series        # daily log returns of the adjusted close (calculated)
    hist_sigma: float         # annualised historical volatility, decimal (calculated)
    report: dict[str, int]    # rows received, dropped and kept by the cleaning
    provenance: str           # where the prices come from
    fetched_at: str           # when they were retrieved
    is_fallback: bool         # True when the saved file replaced Yahoo
    yahoo_error: str = ""     # why Yahoo failed, when it did

    @property
    def last_close(self) -> float:
        return float(self.data["Close"].iloc[-1])


def load_market(ticker: str, period: str) -> Market:
    """Fetch and clean the price history, falling back to the saved file.

    Raises DataUnavailable when no prices can be found, and ValueError when
    the history is too short or too flat to estimate a volatility.
    """
    yahoo_error = ""
    try:
        data, report, fetched_at = fetch_yahoo(ticker, period)
        provenance, is_fallback = "Yahoo Finance via yfinance", False
    except Exception as exc:
        yahoo_error = str(exc)
        try:
            data, report = fallback_csv(ticker)
        except Exception:
            raise DataUnavailable(yahoo_error) from exc
        provenance, is_fallback = "Yahoo Finance, saved file optionlab_data.csv", True
        fetched_at = LOCAL_RETRIEVED
    hist_sigma, returns = historical_volatility(data["Adjusted_Close"])
    return Market(ticker, period, data, returns, hist_sigma, report,
                  provenance, fetched_at, is_fallback, yahoo_error)
