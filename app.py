"""OptionLab Pro — an educational Black–Scholes risk analytics dashboard.

Data: Yahoo Finance via yfinance (with explicitly labelled optional offline CSV fallback).
Model: European options, continuous dividend yield, historical/overridden volatility.
All prices and Greeks are per share of underlying, NOT per standard 100-share contract.
"""

from __future__ import annotations

import io
import json
import math
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="OptionLab Pro | Quant Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Theme and notation
# -----------------------------------------------------------------------------
TEAL = "#2DD4BF"
PURPLE = "#A78BFA"
AMBER = "#FBBF24"
RED = "#FB7185"
BLUE = "#60A5FA"
MUTED = "#94A3B8"
PLOT_BG = "rgba(0,0,0,0)"
PERIODS = ["6mo", "1y", "2y", "5y", "10y"]
LOCAL_FILE = Path(__file__).resolve().parent / "optionlab_data.csv"
LOCAL_COLS = {"AAPL": "AAPL_Adj_Close", "MSFT": "MSFT_Adj_Close", "NVDA": "NVDA_Adj_Close"}


class BSMResult(NamedTuple):
    price: float
    d1: float
    d2: float


def _validate_inputs(S: float, K: float, T: float, sigma: float) -> None:
    inputs = (S, K, T, sigma)
    if not all(math.isfinite(float(v)) for v in inputs):
        raise ValueError("Tous les paramètres doivent être des nombres finis.")
    if min(inputs) <= 0:
        raise ValueError("Le spot, le strike, la maturité et la volatilité doivent être > 0.")


def black_scholes(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "Call", q: float = 0.0,
) -> BSMResult:
    """Black–Scholes–Merton European price with continuous dividend yield q.

    Rates and volatility are decimal fractions: 3% = 0.03, not 3.
    T is measured in calendar years. At expiry, return the intrinsic payoff.
    """
    if not all(math.isfinite(float(x)) for x in (S, K, T, r, sigma, q)):
        raise ValueError("Les paramètres du modèle doivent être finis.")
    if S <= 0 or K <= 0 or T < 0 or sigma <= 0:
        raise ValueError("Spot/strike/volatilité > 0 et maturité >= 0 requis.")
    if option_type not in ("Call", "Put"):
        raise ValueError("Type d'option inconnu.")
    if T == 0:
        payoff = max(S - K, 0.0) if option_type == "Call" else max(K - S, 0.0)
        return BSMResult(float(payoff), float("nan"), float("nan"))

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    discounted_stock = S * math.exp(-q * T)
    discounted_strike = K * math.exp(-r * T)
    if option_type == "Call":
        price = discounted_stock * norm.cdf(d1) - discounted_strike * norm.cdf(d2)
    else:
        price = discounted_strike * norm.cdf(-d2) - discounted_stock * norm.cdf(-d1)
    return BSMResult(max(0.0, float(price)), float(d1), float(d2))


def calculate_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "Call", q: float = 0.0,
) -> dict[str, float]:
    """Analytic Greeks in explicitly scaled, practical units.

    Delta: price / +1 spot unit. Gamma: delta / +1 spot unit.
    Vega: price / +1 percentage POINT volatility. Rho: / +1 percentage POINT r.
    Theta: price / one calendar day passing, holding other inputs constant.
    """
    _validate_inputs(S, K, T, sigma)
    result = black_scholes(S, K, T, r, sigma, option_type, q)
    d1, d2 = result.d1, result.d2
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    root = math.sqrt(T)
    pdf = norm.pdf(d1)

    gamma = disc_q * pdf / (S * sigma * root)
    vega = S * disc_q * pdf * root / 100.0
    if option_type == "Call":
        delta = disc_q * norm.cdf(d1)
        theta_year = (
            -(S * disc_q * pdf * sigma) / (2 * root)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2) / 100.0
    else:
        delta = disc_q * (norm.cdf(d1) - 1)
        theta_year = (
            -(S * disc_q * pdf * sigma) / (2 * root)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2) / 100.0

    return {
        "Delta": float(delta),
        "Gamma": float(gamma),
        "Vega": float(vega),
        "Theta": float(theta_year / 365.0),
        "Rho": float(rho),
    }


def historical_volatility(prices: pd.Series) -> tuple[float, pd.Series]:
    """Sample stdev of adjusted-close daily log returns, annualised with sqrt(252)."""
    clean = pd.to_numeric(prices, errors="coerce")
    clean = clean.where(clean > 0).dropna()
    returns = np.log(clean / clean.shift(1)).dropna()
    if len(returns) < 20:
        raise ValueError("Au moins 21 cours valides sont requis pour estimer la volatilité.")
    volatility = float(returns.std(ddof=1) * math.sqrt(252))
    if not math.isfinite(volatility) or volatility <= 0:
        raise ValueError("Volatilité historique nulle ou indéfinie : utiliser un autre actif/période.")
    return volatility, returns


def model_checks(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str, q: float = 0.0,
) -> dict[str, tuple[float, float]]:
    """Independent numerical checks against analytic properties of the model."""
    call = black_scholes(S, K, T, r, sigma, "Call", q).price
    put = black_scholes(S, K, T, r, sigma, "Put", q).price
    parity_target = S * math.exp(-q * T) - K * math.exp(-r * T)

    hS = S * 0.0001
    v_up = black_scholes(S + hS, K, T, r, sigma, option_type, q).price
    v_down = black_scholes(S - hS, K, T, r, sigma, option_type, q).price
    numeric_delta = (v_up - v_down) / (2 * hS)
    numeric_gamma = (v_up - 2 * black_scholes(S, K, T, r, sigma, option_type, q).price + v_down) / (hS**2)

    hv = min(0.0001, sigma * 0.25)
    v_up_vol = black_scholes(S, K, T, r, sigma + hv, option_type, q).price
    v_down_vol = black_scholes(S, K, T, r, sigma - hv, option_type, q).price
    numeric_vega = (v_up_vol - v_down_vol) / (2 * hv) / 100.0
    greeks = calculate_greeks(S, K, T, r, sigma, option_type, q)
    return {
        "Parité call-put (différence)": (call - put, parity_target),
        "Delta (dérivée numérique)": (greeks["Delta"], numeric_delta),
        "Gamma (dérivée numérique)": (greeks["Gamma"], numeric_gamma),
        "Vega / point de % (dérivée numérique)": (greeks["Vega"], numeric_vega),
    }


def clean_yahoo_history(history: pd.DataFrame) -> pd.DataFrame:
    """Standardise Yahoo daily data, preserving raw vs adjusted closes."""
    if history is None or history.empty or "Close" not in history:
        raise ValueError("Aucun historique journalier exploitable sur Yahoo Finance.")
    adjusted = "Adj Close" if "Adj Close" in history.columns else "Close"
    data = pd.DataFrame({
        "Close": pd.to_numeric(history["Close"], errors="coerce"),
        "Adjusted_Close": pd.to_numeric(history[adjusted], errors="coerce"),
    })
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data.Close > 0) & (data.Adjusted_Close > 0)]
    data = data.loc[~data.index.duplicated(keep="last")].sort_index()
    dates = pd.to_datetime(data.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    data.index = dates
    data.index.name = "Date"
    if len(data) < 30:
        raise ValueError("Au moins 30 clôtures valides sont nécessaires.")
    return data


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_yahoo(ticker: str, period: str) -> tuple[pd.DataFrame, str]:
    history = yf.Ticker(ticker).history(
        period=period, interval="1d", auto_adjust=False, actions=False, timeout=15
    )
    data = clean_yahoo_history(history)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return data, fetched_at


def fallback_csv(ticker: str, period: str) -> pd.DataFrame:
    """Optional explicit fallback for the three legacy stocks, not live Yahoo data."""
    if ticker not in LOCAL_COLS or not LOCAL_FILE.exists():
        raise ValueError("Aucune sauvegarde CSV locale pour ce ticker.")
    raw = pd.read_csv(LOCAL_FILE, parse_dates=["Date"])
    col = LOCAL_COLS[ticker]
    if col not in raw:
        raise ValueError(f"Colonne {col} absente du fichier de secours.")
    data = raw[["Date", col]].dropna().sort_values("Date").drop_duplicates("Date")
    data = data.set_index("Date")
    data["Adjusted_Close"] = pd.to_numeric(data[col], errors="coerce")
    # A CSV with adjusted closes only has NO contemporaneous raw closing quote.
    data["Close"] = data["Adjusted_Close"]
    data = data[["Close", "Adjusted_Close"]].dropna()
    if len(data) < 30:
        raise ValueError("CSV local trop court.")
    return data


@st.cache_data(ttl=900, show_spinner=False)
def fetch_expiries(ticker: str) -> tuple[str, ...]:
    return tuple(yf.Ticker(ticker).options)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_contracts(ticker: str, expiry: str, option_type: str) -> pd.DataFrame:
    chain = yf.Ticker(ticker).option_chain(expiry)
    table = chain.calls if option_type == "Call" else chain.puts
    if table is None or table.empty:
        raise ValueError("Aucun contrat disponible pour cette échéance.")
    return table.copy()


def beautify(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", title=title, height=height,
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#DFE8F4", size=12),
        margin=dict(l=12, r=12, t=55 if title else 25, b=20),
        hovermode="x unified", legend=dict(orientation="h", y=1.02, x=0),
        title_font=dict(size=16, color="#F2F6FD"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.10)", zeroline=False)
    return fig


def style_app() -> None:
    st.markdown("""
    <style>
      .stApp {background: radial-gradient(ellipse at 50% -20%, #15243A 0%, #080F1F 63%, #070D1A 100%);
              color: #E7EDF6;}
      section[data-testid="stSidebar"] {background: #0D1728; border-right: 1px solid #23334A;}
      h1,h2,h3 {letter-spacing: -0.025em;}
      h1 {font-weight: 780 !important;}
      div[data-testid="stMetric"] {background: linear-gradient(145deg,#15253B,#0D182A);
         border:1px solid #2A3B53; border-radius: 14px; padding: 17px 16px;}
      [data-testid="stMetricLabel"] {color:#AABCD4;}
      [data-testid="stMetricValue"] {color:#F6F9FF;}
      .quant-hero {padding: 24px 25px; border: 1px solid #2B4560; border-radius: 20px;
        background: linear-gradient(113deg,#132741 5%, #142338 60%, #261D42 100%);
        margin-bottom: 23px;}
      .quant-eyebrow {font-size: .8rem; font-weight:700; letter-spacing:.21em; color:#5EEAD4;}
      .quant-title {font-weight:800; font-size:clamp(2.0rem,4vw,3.25rem); color:#F8FAFC;
        letter-spacing:-.06em; margin:4px 0 5px 0;}
      .quant-sub {color:#AFC0D7; font-size:1rem; margin-top:0;}
      .info-strip {color:#AEBFD4; font-size:.85rem; border-left:3px solid #2DD4BF;
        padding: 5px 0 5px 12px; margin:9px 0 13px;}
      .stTabs [data-baseweb="tab"] {font-weight:650;}
    </style>""", unsafe_allow_html=True)


def plot_history(ticker: str, data: pd.DataFrame) -> None:
    adjusted = data["Adjusted_Close"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=adjusted, name="Clôture ajustée",
                             line=dict(color=TEAL, width=2.6), fill="tozeroy",
                             fillcolor="rgba(45,212,191,0.06)"))
    if len(data) >= 20:
        fig.add_trace(go.Scatter(x=data.index, y=adjusted.rolling(20).mean(), name="MM 20j",
                                 line=dict(color=PURPLE, width=1.7)))
    if len(data) >= 60:
        fig.add_trace(go.Scatter(x=data.index, y=adjusted.rolling(60).mean(), name="MM 60j",
                                 line=dict(color=AMBER, width=1.7, dash="dot")))
    st.plotly_chart(beautify(fig, f"{ticker} · Clôtures ajustées & moyennes mobiles", 410),
                    use_container_width=True)


def plot_return_statistics(returns: pd.Series) -> None:
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=returns * 100, nbinsx=45, name="Rendements",
                                   marker_color=PURPLE, opacity=0.85))
        fig.add_vline(x=0, line_color=MUTED, line_dash="dot")
        fig.update_xaxes(title="Rendement logarithmique quotidien (%)")
        fig.update_yaxes(title="Nombre de jours")
        st.plotly_chart(beautify(fig, "Distribution des rendements", 330),
                        use_container_width=True)
    with right:
        rolling = returns.rolling(30).std(ddof=1) * math.sqrt(252) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rolling.index, y=rolling, name="30 jours",
                                 line=dict(color=AMBER, width=2.5),
                                 fill="tozeroy", fillcolor="rgba(251,191,36,0.05)"))
        fig.update_yaxes(title="Volatilité annualisée (%)")
        st.plotly_chart(beautify(fig, "Volatilité historique glissante · 30j", 330),
                        use_container_width=True)


def plot_volatility_sensitivity(S, K, T, r, sigma, option_type, q) -> None:
    low = max(0.005, sigma * 0.35)
    high = min(5.0, max(low * 1.15, sigma * 1.75))
    grid = np.linspace(low, high, 65)
    vals = [black_scholes(S, K, T, r, float(v), option_type, q).price for v in grid]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid * 100, y=vals, name="Théorique",
                             line=dict(color=TEAL, width=3)))
    fig.add_trace(go.Scatter(x=[sigma * 100], y=[black_scholes(S, K, T, r, sigma, option_type, q).price],
                             mode="markers", name="Scénario actuel",
                             marker=dict(size=13, color=AMBER, line=dict(color="#101B31", width=2))))
    fig.update_xaxes(title="Volatilité annuelle (%)")
    fig.update_yaxes(title="Valeur théorique / action")
    st.plotly_chart(beautify(fig, "Valeur de l'option vs volatilité", 380), use_container_width=True)


def plot_greek_curves(S, K, T, r, sigma, option_type, q) -> None:
    spots = np.linspace(max(0.01, S * 0.65), S * 1.35, 101)
    points = [calculate_greeks(float(s), K, T, r, sigma, option_type, q) for s in spots]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=spots, y=[g["Delta"] for g in points],
                             name="Delta", line=dict(color=TEAL, width=2.6)), secondary_y=False)
    fig.add_trace(go.Scatter(x=spots, y=[g["Gamma"] for g in points],
                             name="Gamma", line=dict(color=PURPLE, width=2.4)), secondary_y=True)
    fig.add_vline(x=S, line_color=AMBER, line_dash="dot", annotation_text="Spot")
    fig.update_xaxes(title="Cours du sous-jacent")
    fig.update_yaxes(title_text="Delta", secondary_y=False)
    fig.update_yaxes(title_text="Gamma", secondary_y=True)
    st.plotly_chart(beautify(fig, "Courbes Delta & Gamma selon le sous-jacent", 400),
                    use_container_width=True)


def plot_heatmap(S, K, T, r, sigma, option_type, q) -> None:
    spots = np.linspace(max(0.01, S * 0.75), S * 1.25, 31)
    vols = np.linspace(max(0.005, sigma * 0.50), min(5.0, sigma * 1.55), 29)
    values = np.array([
        [black_scholes(float(spot), K, T, r, float(vol), option_type, q).price
         for spot in spots] for vol in vols
    ])
    fig = go.Figure(go.Heatmap(
        x=spots, y=vols * 100, z=values, colorscale="Viridis",
        colorbar=dict(title="Prix"),
        hovertemplate="Spot: %{x:.2f}<br>Volatilité: %{y:.1f}%<br>Option: %{z:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(x=[S], y=[sigma * 100], mode="markers",
                             name="Scénario actuel", marker=dict(symbol="x", size=15,
                                                                  color="#FAF089", line_width=2)))
    fig.update_xaxes(title="Prix du sous-jacent")
    fig.update_yaxes(title="Volatilité annuelle (%)")
    st.plotly_chart(beautify(fig, "Surface de prix · Spot × Volatilité", 470),
                    use_container_width=True)


def plot_payoff(S, K, price, option_type, contracts, multiplier) -> None:
    min_S = max(0.01, min(K, S) * 0.52)
    max_S = max(K, S) * 1.5
    spots = np.linspace(min_S, max_S, 175)
    raw_payoff = np.maximum(spots - K, 0) if option_type == "Call" else np.maximum(K - spots, 0)
    profit = (raw_payoff - price) * contracts * multiplier
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=spots, y=raw_payoff * contracts * multiplier,
                             name="Payoff à l'échéance", line=dict(color=PURPLE, width=2.3)))
    fig.add_trace(go.Scatter(x=spots, y=profit, name="Profit net (prime théorique déduite)",
                             line=dict(color=TEAL, width=3)))
    fig.add_hline(y=0, line=dict(color=MUTED, dash="dot"))
    fig.add_vline(x=K, line_color=AMBER, line_dash="dot")
    fig.update_xaxes(title="Cours à l'échéance")
    fig.update_yaxes(title="Valeur totale · devise du ticker")
    st.plotly_chart(beautify(fig, "Payoff et profit net du portefeuille", 390),
                    use_container_width=True)
    st.caption("Le profit net retranche une prime initiale égale au prix théorique affiché, "
               "sans intérêts, commissions ni frais. Pour un coût réel, utiliser la prime effectivement payée.")


def theoretical_report_csv(ticker, period, data, returns, fetched_at, provenance) -> bytes:
    export = data.copy()
    export["Log_Return"] = returns.reindex(export.index)
    export.insert(0, "Ticker", ticker)
    export.insert(1, "Source", provenance)
    export.insert(2, "Downloaded_UTC", fetched_at)
    export = export.reset_index()
    return export.to_csv(index=False).encode("utf-8-sig")


def main() -> None:
    style_app()
    st.markdown("""
    <div class="quant-hero">
        <div class="quant-eyebrow">◈ OPTIONLAB / QUANT RESEARCH DESK</div>
        <div class="quant-title">OptionLab <span style="color:#5EEAD4">PRO</span></div>
        <p class="quant-sub">Black–Scholes · Greeks · Risk analytics · Yahoo Finance</p>
        <div class="info-strip">Valorisation et gestion des sensibilités d'options européennes — outil pédagogique.</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("### ◈ Marché & données")
    ticker = st.sidebar.text_input(
        "Ticker Yahoo Finance", "AAPL", max_chars=24,
        help="Exemples : AAPL, NVDA, TSLA, NESN.SW, MC.PA, BTC-USD."
    ).strip().upper()
    period = st.sidebar.selectbox("Fenêtre historique", PERIODS, index=1)
    if st.sidebar.button("↻ Actualiser les données", use_container_width=True):
        fetch_yahoo.clear()
        fetch_expiries.clear()
        fetch_contracts.clear()
    if not ticker or not re.fullmatch(r"[A-Z0-9.^=\-]{1,24}", ticker):
        st.warning("Entre un ticker Yahoo valide (exemples : AAPL, TSLA, NESN.SW).")
        st.stop()

    st.sidebar.markdown("---")
    with st.sidebar.expander("📖 À propos du modèle", expanded=False):
        st.write("Calcul européen Black–Scholes–Merton, avec rendement de dividende "
                 "continu q optionnel. Les données de marché ne sont pas temps réel.")
        st.write("Source des données : [Yahoo Finance](https://finance.yahoo.com/) via yfinance.")

    yahoo_error = None
    try:
        with st.spinner(f"Récupération de {ticker} depuis Yahoo Finance…"):
            data, fetched_at = fetch_yahoo(ticker, period)
        provenance = "Yahoo Finance via yfinance"
        is_fallback = False
    except Exception as exc:
        yahoo_error = str(exc)
        try:
            data = fallback_csv(ticker, period)
            fetched_at = "Données locales, date de téléchargement inconnue"
            provenance = "CSV historique local (secours, pas Yahoo en direct)"
            is_fallback = True
        except Exception:
            st.error(f"Impossible de récupérer {ticker} depuis Yahoo Finance : {yahoo_error}")
            st.info("Vérifie le ticker, la connexion réseau ou réessaie. "
                    "Yahoo peut limiter les requêtes automatisées.")
            st.stop()

    try:
        historical_sigma, returns = historical_volatility(data["Adjusted_Close"])
    except ValueError as exc:
        st.error(f"Impossible d'estimer la volatilité de {ticker} : {exc}")
        st.stop()

    latest_close = float(data["Close"].iloc[-1])
    latest_date = data.index[-1]
    source_note = "Clôture ajustée utilisée comme approximation du spot" if is_fallback else "Dernière clôture non ajustée (non temps réel)"
    if is_fallback:
        st.warning(f"Yahoo Finance indisponible ({yahoo_error}). Utilisation d'un ancien CSV "
                   "pour {ticker} seulement. Ce CSV ne fournit pas le spot brut ; "
                   "les prix et volatilités ne sont pas actuels.")
    else:
        st.caption(f"Yahoo Finance via yfinance · données récupérées {fetched_at}")

    st.sidebar.markdown("### ⚙️ Paramètres Black–Scholes")
    option_type = st.sidebar.radio("Type d'option", ["Call", "Put"], horizontal=True)
    input_min = 0.000001
    price_step = 0.01 if latest_close < 5 else (0.5 if latest_close < 20 else 1.0)
    strike_step = 0.01 if latest_close < 5 else (0.5 if latest_close < 20 else 5.0)
    S = st.sidebar.number_input("Spot S (devise du ticker)", min_value=input_min,
                                value=latest_close, step=price_step,
                                key=f"spot_{ticker}_{period}_{is_fallback}")
    K0 = max(input_min, round(latest_close / strike_step) * strike_step)
    K = st.sidebar.number_input("Strike K (même devise)", min_value=input_min,
                                value=float(K0), step=price_step, key=f"strike_{ticker}_{period}")
    T = st.sidebar.number_input("Maturité T (années)", min_value=0.01,
                                max_value=10.0, value=0.5, step=0.05)
    r_pct = st.sidebar.number_input("Taux sans risque r (%)", min_value=-15.0,
                                    max_value=30.0, value=3.0, step=0.25)
    q_pct = st.sidebar.number_input("Dividendes continus q (%)", min_value=0.0,
                                    max_value=25.0, value=0.0, step=0.25,
                                    help="0% = Black–Scholes classique sans dividendes.")
    sigma_mode = st.sidebar.radio("Volatilité", ["Historique", "Personnalisée"], horizontal=True)
    default_vol = historical_sigma * 100 if sigma_mode == "Historique" else 25.0
    sigma_pct = st.sidebar.number_input(
        "Volatilité annuelle σ (%)", min_value=0.01, max_value=500.0,
        value=float(default_vol), step=0.25,
        key=f"sigma_{ticker}_{period}_{sigma_mode}_{is_fallback}",
    )
    premium_input = st.sidebar.number_input("Prime observée (optionnelle)", min_value=0.0,
                                             value=0.0, step=0.10,
                                             help="Prime par action sous-jacente, pas par contrat.")
    multiplier = st.sidebar.number_input("Actions / contrat", min_value=1, max_value=10000,
                                         value=100, step=1,
                                         help="Souvent 100 pour les options actions américaines ; "
                                              "vérifier la taille contractuelle réelle.")
    contracts = st.sidebar.number_input("Nombre de contrats longs", min_value=1,
                                        max_value=100000, value=1, step=1)

    r = r_pct / 100.0
    q = q_pct / 100.0
    sigma = sigma_pct / 100.0
    model = black_scholes(S, K, T, r, sigma, option_type, q)
    greeks = calculate_greeks(S, K, T, r, sigma, option_type, q)
    intrinsic = max(S - K, 0.0) if option_type == "Call" else max(K - S, 0.0)
    time_value = model.price - intrinsic

    st.subheader(f"{ticker}  /  Vue d'ensemble")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dernière clôture", f"{latest_close:,.2f}", help=f"{source_note}, {latest_date:%d/%m/%Y}")
    m2.metric("Volatilité annualisée", f"{historical_sigma * 100:.2f}%",
              help="Calculée sur la période sélectionnée, annualisée avec sqrt(252).")
    m3.metric(f"Valeur théorique · {option_type}", f"{model.price:,.4f}",
              help="Prix par action, dans la devise de cotation du sous-jacent.")
    m4.metric("Delta", f"{greeks['Delta']:+.4f}", help="Variation de la prime pour +1 unité du spot.")
    st.caption(f"Historique {data.index[0]:%d/%m/%Y} → {latest_date:%d/%m/%Y} · "
               f"{len(data)} clôtures · {len(returns)} rendements · {provenance} · "
               "unités : devise de cotation Yahoo (non nécessairement USD).")

    tabs = st.tabs(["◫ Marché", "◈ Valuation & Greeks", "▦ Sensibilités", "⇄ Scénarios", "◎ Validation", "◷ Options cotées"])

    with tabs[0]:
        plot_history(ticker, data)
        plot_return_statistics(returns)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rendement moyen journalier", f"{returns.mean() * 100:+.3f}%")
        c2.metric("Écart-type journalier", f"{returns.std(ddof=1) * 100:.3f}%")
        c3.metric("Variance journalière", f"{returns.var(ddof=1):.7f}")
        c4.metric("Observations rendements", f"{len(returns):,}")
        st.download_button("↓ Télécharger données + rendements (CSV)",
                           data=theoretical_report_csv(ticker, period, data, returns, fetched_at, provenance),
                           file_name=f"optionlab_{ticker}_{data.index[-1]:%Y%m%d}.csv",
                           mime="text/csv")
        st.caption("Le CSV contient la date, les deux types de clôture et les rendements; "
                   "conservez-le pour reproduire les chiffres du projet.")

    with tabs[1]:
        st.markdown("### Moteur de pricing & risque")
        a, b, c = st.columns(3)
        a.metric("Valeur intrinsèque", f"{intrinsic:,.4f}")
        b.metric("Valeur temps", f"{time_value:,.4f}",
                 help="Prix théorique moins valeur intrinsèque actuelle; peut être négative "
                      "pour certaines options européennes avec dividendes ou taux négatifs.")
        c.metric("Valeur totale du portefeuille", f"{model.price * contracts * multiplier:,.2f}",
                 help="Valeur théorique × nombre de contrats × multiplicateur.")
        if premium_input > 0:
            st.metric("Prime de marché − valeur modèle", f"{premium_input - model.price:+.4f}")
        st.markdown("### Les cinq Greeks")
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Δ Delta", f"{greeks['Delta']:+.4f}", help="Par +1 unité de spot.")
        g2.metric("Γ Gamma", f"{greeks['Gamma']:.5f}", help="Variation de Delta par +1 unité de spot.")
        g3.metric("ν Vega", f"{greeks['Vega']:.4f}", help="Par +1 point de pourcentage de volatilité.")
        g4.metric("Θ Theta / jour", f"{greeks['Theta']:+.4f}", help="Par jour calendaire écoulé.")
        g5.metric("ρ Rho", f"{greeks['Rho']:+.4f}", help="Par +1 point de pourcentage de taux.")
        st.caption("Greeks calculés analytiquement par action ; les variations sont locales, "
                   "tous les autres paramètres étant constants.")

        left, right = st.columns([1.15, 0.85])
        with left:
            plot_payoff(S, K, model.price, option_type, contracts, multiplier)
        with right:
            st.markdown("#### Couverture Delta théorique")
            shares_hedge = -greeks["Delta"] * contracts * multiplier
            st.metric("Actions à détenir pour neutraliser Δ", f"{shares_hedge:+,.2f}")
            st.info("Signe + : acheter des actions. Signe − : vendre/shorter des actions. "
                    "Ceci illustre une couverture instantanée et approximative ; "
                    "Gamma, frais et rééquilibrages restent non couverts.")
            st.markdown("#### Paramètres normalisés")
            st.write(f"**d₁ :** {model.d1:+.5f}  ·  **d₂ :** {model.d2:+.5f}")
            st.write(f"**N(d₁) :** {norm.cdf(model.d1):.5f}  ·  "
                     f"**N(d₂) :** {norm.cdf(model.d2):.5f}")

    with tabs[2]:
        st.markdown("### Analyse de sensibilité")
        left, right = st.columns(2)
        with left:
            plot_volatility_sensitivity(S, K, T, r, sigma, option_type, q)
        with right:
            plot_greek_curves(S, K, T, r, sigma, option_type, q)
        plot_heatmap(S, K, T, r, sigma, option_type, q)
        st.caption("Les graphes recalculent la même formule pour chaque paire de paramètres. "
                   "La croix indique le scénario de référence ; les autres variables restent fixes.")

    with tabs[3]:
        st.markdown("### Stress test · Chocs de marché")
        st.write("Modifie simultanément le cours, la volatilité et le temps restant. "
                 "Compare la revalorisation exacte avec une approximation Delta–Gamma–Vega–Theta.")
        aa, bb, cc = st.columns(3)
        with aa:
            spot_shock_pct = st.slider("Variation du cours (%)", -40, 40, 5, 1)
        with bb:
            vol_shock_pp = st.slider("Choc de volatilité (points de %)", -30, 30, 5, 1)
        with cc:
            max_days = max(0, min(365, int(T * 365)))
            days = st.slider("Jours calendaires écoulés", min_value=0, max_value=max_days,
                             value=min(7, max_days), step=1)
        stressed_S = S * (1 + spot_shock_pct / 100.0)
        raw_stressed_sigma = sigma + vol_shock_pp / 100.0
        stressed_sigma = max(0.0001, raw_stressed_sigma)
        stressed_T = max(0.0, T - days / 365.0)
        if raw_stressed_sigma <= 0:
            st.warning("Le choc conduirait à une volatilité ≤ 0. Valeur plafonnée à 0,01% "
                       "pour permettre le calcul; interprétation limitée.")
        stressed_price = black_scholes(stressed_S, K, stressed_T, r, stressed_sigma, option_type, q).price
        exact_change = stressed_price - model.price
        dS = stressed_S - S
        dvol_pp = (stressed_sigma - sigma) * 100
        approx_change = (
            greeks["Delta"] * dS
            + 0.5 * greeks["Gamma"] * dS**2
            + greeks["Vega"] * dvol_pp
            + greeks["Theta"] * days
        )
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Valeur initiale", f"{model.price:.4f}")
        x2.metric("Valeur après choc", f"{stressed_price:.4f}", delta=f"{exact_change:+.4f}")
        x3.metric("Δ approximé par Greeks", f"{approx_change:+.4f}")
        x4.metric("Erreur d'approximation", f"{approx_change - exact_change:+.4f}")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Avant", "Après"], y=[model.price, stressed_price],
                             marker_color=[PURPLE, TEAL], text=[f"{model.price:.3f}", f"{stressed_price:.3f}"],
                             textposition="outside"))
        fig.update_yaxes(title="Valeur de l'option / action")
        st.plotly_chart(beautify(fig, "Repricing : scénario de base vs scénario alternatif", 320),
                        use_container_width=True)
        if days > 0 and stressed_T == 0:
            st.info("L'option arrive à échéance dans ce scénario : sa valeur devient "
                    "le payoff intrinsèque, les Greeks initiaux ne prédisent pas cette discontinuité.")
        st.caption("L'approximation utilise Δ·ΔS + ½Γ·(ΔS)² + Vega·Δσ(pp) + Theta·jours. "
                   "Les termes croisés, les changements de Greeks et le risque de modèle sont exclus. "
                   "Pour les chocs importants, préférer la revalorisation complète.")
        total_change = exact_change * contracts * multiplier
        st.metric("Variation théorique du portefeuille", f"{total_change:+,.2f}",
                  help="Pour la position longue de contrats indiquée dans la barre latérale.")

    with tabs[4]:
        st.markdown("### Validation interne et traçabilité")
        tests = model_checks(S, K, T, r, sigma, option_type, q)
        rows = []
        for name, (analytical, numerical) in tests.items():
            error = abs(analytical - numerical)
            tolerance = 2e-3 if name.startswith("Gamma") else 2e-5
            rows.append({"Test": name, "Résultat analytique": analytical,
                         "Référence indépendante": numerical,
                         "Écart absolu": error, "Verdict": "OK" if error <= tolerance else "À vérifier"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.write("Les Greeks sont comparés à des **différences finies** du prix théorique; "
                 "la parité call-put est une autre identité mathématique indépendante.")
        st.markdown("#### Formules utilisées")
        st.latex(r"d_1=\frac{\ln(S/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt{T}},\qquad d_2=d_1-\sigma\sqrt{T}")
        st.latex(r"C=Se^{-qT}N(d_1)-Ke^{-rT}N(d_2)")
        st.latex(r"P=Ke^{-rT}N(-d_2)-Se^{-qT}N(-d_1)")
        st.latex(r"\Delta=\frac{\partial V}{\partial S},\quad \Gamma=\frac{\partial^2V}{\partial S^2},\quad \nu=\frac{\partial V}{\partial \sigma}")
        st.latex(r"r_t=\ln\!\left(\frac{P_t}{P_{t-1}}\right),\qquad \widehat\sigma=s(r_t)\sqrt{252}")
        st.markdown("#### Hypothèses et limites")
        st.write("- **Options européennes** : exercice à l'échéance, pas avant. Les options actions "
                 "américaines cotées peuvent avoir des prix différents.\n"
                 "- **Volatilité historique ≠ volatilité implicite** : la première est estimée à partir "
                 "des prix passés, la seconde est déduite d'une prime d'option.\n"
                 "- **Dividendes** : q est un taux continu approximatif. Des dividendes discrets "
                 "peuvent nécessiter un autre traitement.\n"
                 "- **Modèle idéalisé** : volatilité/taux constants, lognormalité, "
                 "absence de frais, liquidité parfaite, pas de risque de saut.\n"
                 "- **Données** : le dernier cours de clôture n'est pas un spot intraday; "
                 "la devise de cotation dépend du ticker. Les historiques peuvent être révisés.")
        report = {
            "app": "OptionLab Pro", "ticker": ticker, "historical_window": period,
            "data_source": provenance, "retrieval_timestamp_utc": fetched_at,
            "date_first": str(data.index[0].date()), "date_last": str(latest_date.date()),
            "n_prices": len(data), "n_log_returns": len(returns),
            "historical_sigma_annual": historical_sigma,
            "model": "Black-Scholes-Merton European with continuous dividend yield",
            "assumptions": "rates and volatility constant, European exercise, lognormal model",
            "option_type": option_type,
            "parameters": {"S": S, "K": K, "T_years": T, "r_decimal": r,
                           "q_decimal": q, "sigma_decimal": sigma},
            "value_per_share": model.price, "d1": model.d1, "d2": model.d2,
            "greeks_per_share": greeks, "checks": [dict(row) for row in rows],
        }
        st.download_button("↓ Exporter l'analyse mathématique (JSON)",
                           json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                           file_name=f"optionlab_validation_{ticker}.json",
                           mime="application/json")

    with tabs[5]:
        st.markdown("### Chaîne d'options cotées · Yahoo Finance")
        st.caption("Module optionnel : les contrats peuvent être indisponibles ou différés. "
                   "Yahoo ne garantit pas un accès constant aux chaînes via yfinance.")
        if st.button("Charger les échéances disponibles", key=f"chainbtn_{ticker}"):
            st.session_state[f"chain_loaded_{ticker}"] = True
        if st.session_state.get(f"chain_loaded_{ticker}", False):
            try:
                expiries = fetch_expiries(ticker)
                if not expiries:
                    st.info("Aucune échéance publiée pour cet actif dans Yahoo Finance.")
                else:
                    expiry = st.selectbox("Échéance cotée", expiries, key=f"expiry_{ticker}")
                    table = fetch_contracts(ticker, expiry, option_type)
                    cols = [x for x in ("contractSymbol", "strike", "bid", "ask", "lastPrice",
                                        "impliedVolatility", "volume", "openInterest") if x in table.columns]
                    table = table.loc[:, cols].copy()
                    if "strike" not in table:
                        raise ValueError("La chaîne ne contient pas de strikes exploitables.")
                    table = table.iloc[(table.strike - S).abs().argsort()[:21]]
                    table = table.sort_values("strike").reset_index(drop=True)
                    st.dataframe(table, use_container_width=True, hide_index=True)
                    choices = table["strike"].astype(float).tolist()
                    selected_strike = st.selectbox("Comparer un strike coté", choices,
                                                   index=int(np.argmin(np.abs(np.asarray(choices) - S))))
                    contract_row = table.loc[table.strike == selected_strike].iloc[0]
                    expiry_T = max(0.0, (date.fromisoformat(expiry) - datetime.now(timezone.utc).date()).days / 365.0)
                    if expiry_T <= 0:
                        st.info("Échéance atteinte : la formule Black–Scholes ne fournit "
                                "plus de valeur temps à comparer.")
                    else:
                        benchmark = black_scholes(S, selected_strike, expiry_T, r, sigma, option_type, q).price
                        bids = pd.to_numeric(contract_row.get("bid", np.nan), errors="coerce")
                        asks = pd.to_numeric(contract_row.get("ask", np.nan), errors="coerce")
                        quote_mid = (float(bids) + float(asks)) / 2 if pd.notna(bids) and pd.notna(asks) and asks > 0 and bids >= 0 else np.nan
                        cc1, cc2, cc3 = st.columns(3)
                        cc1.metric("BS avec vol. historique/saisie", f"{benchmark:.4f}")
                        cc2.metric("Midpoint bid/ask", f"{quote_mid:.4f}" if math.isfinite(quote_mid) else "Indisponible")
                        cc3.metric("Écart Midpoint − BS", f"{quote_mid - benchmark:+.4f}" if math.isfinite(quote_mid) else "Indisponible")
                        st.warning("La prime de marché peut être différée; le dernier close, le taux, "
                                   "le dividende et l'échéance ne sont pas nécessairement synchronisés. "
                                   "De nombreuses options actions sont américaines : ce n'est pas "
                                   "une preuve de mauvaise valorisation ni une opportunité d'arbitrage.")
            except Exception as exc:
                st.warning(f"Chaîne d'options indisponible : {exc}")

    st.divider()
    st.caption("OPTIONLAB PRO · Projet académique · Les prix sont théoriques et ne constituent ni "
               "un conseil d'investissement ni une cotation exécutable. "
               "Données Yahoo Finance via yfinance, sous réserve de disponibilité.")


if __name__ == "__main__":
    main()
