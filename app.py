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
    page_title="OptionLab | Protéger ses actions avec un put",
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

PERIODS = {"6mo": "6 mois", "1y": "1 an", "2y": "2 ans", "5y": "5 ans", "10y": "10 ans"}
LOCAL_FILE = Path(__file__).resolve().parent / "optionlab_data.csv"
LOCAL_COLS = {"AAPL": "AAPL_Adj_Close", "MSFT": "MSFT_Adj_Close", "NVDA": "NVDA_Adj_Close"}
LOCAL_RETRIEVED = "18/11/2026 au plus tard (date d'ajout du fichier au dépôt)"

MODEL_PREMIUM = "Prix du modèle"
MANUAL_PREMIUM = "Prime saisie"
HIST_VOL = "Historique"
CUSTOM_VOL = "Personnalisée"
MAX_DAYS = 1095
DEFAULT_RATE_PCT = 3.0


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
        raise ValueError("Aucun historique journalier exploitable sur Yahoo Finance.")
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
        "Lignes reçues": received,
        "Supprimées : valeur manquante ou infinie": received - after_missing,
        "Supprimées : cours ≤ 0": after_missing - after_positive,
        "Supprimées : date en double": after_positive - len(data),
        "Lignes conservées": len(data),
    }
    dates = pd.to_datetime(data.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    data.index = dates
    data.index.name = "Date"
    if len(data) < 30:
        raise ValueError("Au moins 30 clôtures valides sont nécessaires.")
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
        raise ValueError("Aucune sauvegarde locale pour ce ticker.")
    raw = pd.read_csv(LOCAL_FILE, parse_dates=["Date"])
    col = LOCAL_COLS[ticker]
    if col not in raw:
        raise ValueError(f"Colonne {col} absente du fichier de secours.")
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
        return round(value, 2), f"{close.index[-1]:%d/%m/%Y}"
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_expiries(ticker: str) -> tuple[str, ...]:
    return tuple(yf.Ticker(ticker).options)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_puts(ticker: str, expiry: str) -> pd.DataFrame:
    table = yf.Ticker(ticker).option_chain(expiry).puts
    if table is None or table.empty:
        raise ValueError("Aucun put coté pour cette échéance.")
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
    if fig.layout.meta:
        st.markdown(f"**{fig.layout.meta}**")
    st.plotly_chart(fig, width="stretch")


def show_table(table, **kwargs) -> None:
    st.dataframe(table, width="stretch", hide_index=True, **kwargs)


def reading(text: str) -> None:
    st.markdown(f'<div class="reading">{text}</div>', unsafe_allow_html=True)


TAGS = (
    '<span class="tag tag-obs">OBSERVÉ</span> donnée de marché historique &nbsp; '
    '<span class="tag tag-calc">CALCULÉ</span> résultat d\'une formule &nbsp; '
    '<span class="tag tag-hyp">HYPOTHÈSE</span> valeur choisie par l\'utilisateur'
)


# -----------------------------------------------------------------------------
# Tab 1 — the decision
# -----------------------------------------------------------------------------
def tab_decision(p: Position) -> None:
    summary = hedge_summary(p.S0, p.K, p.premium, p.T)
    N = p.shares
    source = "prix du modèle Black–Scholes" if p.premium_is_model else "prime saisie"

    st.markdown(
        f"### Acheter un put {p.ticker} de strike {money(p.K)}, échéance dans {p.days} jours ?"
    )
    st.caption(
        f"Position : {N:,} actions × {money(p.S0)} = {money(p.value)}. "
        f"Prime retenue : {p.premium:,.4f} par action ({source}). "
        "Sans put = scénario de base ; avec put = scénario alternatif."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Coût de la protection", money(N * p.premium))
        st.caption(f"{summary['cost_pct']:.2%} de la position, payé aujourd'hui "
                   f"(≈ {summary['cost_pct_annual']:.2%} par an).")
    with c2:
        st.metric("Perte maximale avec put", money(N * summary["max_loss"]))
        st.caption(f"{summary['max_loss'] / p.S0:.2%} de la position, quelle que soit la baisse.")
    with c3:
        st.metric("Le put devient rentable sous", money(summary["payoff_threshold"]))
        st.caption(f"Soit une baisse de plus de {1 - summary['payoff_threshold'] / p.S0:.1%} "
                   "à l'échéance (strike − prime).")
    with c4:
        st.metric("Position couverte gagnante dès", money(summary["breakeven"]))
        st.caption(f"Soit une hausse de {summary['breakeven'] / p.S0 - 1:.1%} "
                   "(cours actuel + prime).")

    intrinsic = max(p.K - p.S0, 0.0)
    if p.premium < intrinsic:
        st.warning(f"La prime saisie ({p.premium:,.4f}) est inférieure à la valeur intrinsèque "
                   f"du put ({intrinsic:,.4f}). Une telle prime n'existe pas sur un marché : vérifier la saisie.")
    if p.model_price < 0.005:
        st.info("Ce strike est si loin du cours que le modèle donne un put presque gratuit : "
                "il ne protège que contre une chute extrême. Essayer un strike plus proche du cours.")
    if N % 100:
        st.info(f"Un contrat d'option standard porte sur 100 actions : {N:,} actions ne se couvrent "
                "pas exactement. Les calculs supposent un put par action.")

    # --- Profit at expiry: baseline vs alternative
    low = 0.5 * min(p.S0, p.K)
    high = 1.5 * max(p.S0, p.K)
    prices = np.linspace(low, high, 201)
    unhedged, hedged = pnl_at_expiry(p.S0, p.K, p.premium, prices)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices, y=unhedged * N, name="Sans put (base)",
                             line=dict(color=PURPLE, width=2.4, dash="dot")))
    fig.add_trace(go.Scatter(x=prices, y=hedged * N, name="Avec put (alternative)",
                             line=dict(color=TEAL, width=3)))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    strike_side, spot_side = ("top left", "top right") if p.K <= p.S0 else ("top right", "top left")
    fig.add_vline(x=p.S0, line_color=MUTED, line_dash="dot",
                  annotation_text="Cours actuel", annotation_position=spot_side)
    fig.add_vline(x=p.K, line_color=AMBER, line_dash="dot",
                  annotation_text="Strike", annotation_position=strike_side)
    fig.update_xaxes(title="Cours de l'action à l'échéance (hypothèse)")
    fig.update_yaxes(title="Gain ou perte de la position")
    show_chart(beautify(fig, "Gain ou perte à l'échéance, sans et avec put", 420))

    crash = 0.30
    crash_unhedged, crash_hedged = pnl_at_expiry(p.S0, p.K, p.premium, p.S0 * (1 - crash))
    if math.isclose(-float(crash_hedged), summary["max_loss"]):
        capped = "et aucune baisse, même plus forte, ne peut coûter davantage"
    else:
        capped = f"et la perte ne peut jamais dépasser {money(N * summary['max_loss'])}"
    reading(
        f"<b>Lecture.</b> Sans put, une baisse de {crash:.0%} coûte <b>{money(-float(crash_unhedged) * N)}</b>. "
        f"Avec ce put, la même baisse coûte <b>{money(-float(crash_hedged) * N)}</b>, {capped}. "
        f"En échange, {money(N * p.premium)} sont payés aujourd'hui : "
        f"si le cours termine au-dessus de {money(summary['payoff_threshold'])}, la protection aura coûté plus "
        "qu'elle n'a rapporté. L'outil chiffre cet arbitrage ; il ne dit pas s'il faut acheter."
    )

    # --- Which strike? Cost against protection
    st.markdown("#### Quel strike choisir ? Le coût face à la protection")
    levels = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05]
    rows = []
    others = {round(p.S0 * lvl, 2) for lvl in levels if abs(p.S0 * lvl - p.K) > 0.01 * p.S0}
    for strike in sorted(others | {round(p.K, 2)}):
        premium = black_scholes(p.S0, strike, p.T, p.r, p.sigma, "Put", p.q).price
        s = hedge_summary(p.S0, strike, premium, p.T)
        rows.append({
            "Strike": strike,
            "Strike / cours": strike / p.S0,
            "Prime modèle / action": premium,
            "Coût (% position)": s["cost_pct"],
            "Perte max (% position)": s["max_loss"] / p.S0,
            "Rentable sous": s["payoff_threshold"],
            "Choisi": "◀" if math.isclose(strike, round(p.K, 2)) else "",
        })
    table = pd.DataFrame(rows)
    show_table(table.style.format({
        "Strike": "{:,.2f}", "Strike / cours": "{:.0%}", "Prime modèle / action": "{:,.4f}",
        "Coût (% position)": "{:.2%}", "Perte max (% position)": "{:.2%}", "Rentable sous": "{:,.2f}",
    }))
    st.caption("Toutes les lignes utilisent le prix du modèle, pour comparer à hypothèses égales. "
               "Un strike plus haut protège mieux et coûte plus cher.")
    grid = np.linspace(0.70, 1.10, 81) * p.S0
    premiums = np.array([black_scholes(p.S0, float(k), p.T, p.r, p.sigma, "Put", p.q).price for k in grid])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=(p.S0 - grid + premiums) / p.S0 * 100, y=premiums / p.S0 * 100,
                             name="Strikes de 70 % à 110 % du cours",
                             line=dict(color=TEAL, width=3),
                             customdata=grid, hovertemplate="Strike %{customdata:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[(p.S0 - p.K + p.model_price) / p.S0 * 100],
                             y=[p.model_price / p.S0 * 100], mode="markers", name="Strike choisi",
                             marker=dict(size=13, color=AMBER, line=dict(color="#101B31", width=2))))
    fig.update_xaxes(title="Perte maximale (% de la position)")
    fig.update_yaxes(title="Coût de la protection (% de la position)")
    show_chart(beautify(fig, "Moins de perte possible = plus cher", 340))

    quoted_puts(p)


def use_contract(strike: float, days: int, premium: float) -> None:
    """Button callback: copy a quoted contract into the sidebar inputs."""
    st.session_state["strike"] = float(strike)
    st.session_state["days"] = int(min(MAX_DAYS, max(1, days)))
    st.session_state["premium_mode"] = MANUAL_PREMIUM
    st.session_state["premium_manual"] = float(max(0.01, round(premium, 4)))


def quoted_puts(p: Position) -> None:
    """Optional: real quoted put premiums, compared with the model price."""
    with st.expander("Primes réellement cotées sur le marché (Yahoo Finance) — optionnel"):
        st.caption("Les cotations peuvent être différées, absentes hors séance, ou indisponibles. "
                   "Les options sur actions américaines sont de type américain : un écart avec le "
                   "modèle européen est attendu et n'est pas une anomalie.")
        flag = f"chain_loaded_{p.ticker}"
        if st.button("Charger les puts cotés", key=f"chain_button_{p.ticker}"):
            st.session_state[flag] = True
        if not st.session_state.get(flag, False):
            return
        try:
            today = datetime.now(timezone.utc).date()
            days_to = {e: (date.fromisoformat(e) - today).days for e in fetch_expiries(p.ticker)}
            expiries = [e for e, d in days_to.items() if 1 <= d <= MAX_DAYS]
            if not expiries:
                st.info("Aucune échéance cotée exploitable pour cet actif.")
                return
            closest = int(np.argmin([abs(days_to[e] - p.days) for e in expiries]))
            expiry = st.selectbox("Échéance cotée", expiries, index=closest,
                                  format_func=lambda e: f"{e} (dans {days_to[e]} jours)",
                                  key=f"expiry_{p.ticker}")
            days_q = days_to[expiry]
            raw = fetch_puts(p.ticker, expiry)
            if "strike" not in raw:
                raise ValueError("La chaîne ne contient pas de strikes exploitables.")
            raw = raw[(raw.strike >= 0.70 * p.S0) & (raw.strike <= 1.10 * p.S0)].sort_values("strike")
            if raw.empty:
                st.info("Aucun strike coté entre 70 % et 110 % du cours pour cette échéance.")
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
                "Prime cotée": quote,
                "Source": np.where(has_mid, "milieu bid/ask", "dernier prix"),
                "Modèle BS": model,
                "Cotée − modèle": quote - model,
                "Vol. implicite Yahoo": column("impliedVolatility"),
            }).reset_index(drop=True)
            show_table(table.style.format({
                "Strike": "{:,.2f}", "Bid": "{:,.2f}", "Ask": "{:,.2f}", "Prime cotée": "{:,.4f}",
                "Modèle BS": "{:,.4f}", "Cotée − modèle": "{:+,.4f}", "Vol. implicite Yahoo": "{:.1%}",
            }, na_rep="—"))
            st.caption(f"Modèle calculé avec la volatilité de l'outil ({p.sigma:.2%}) et l'échéance cotée "
                       f"({days_q} jours). Une prime cotée au-dessus du modèle signifie que le marché "
                       "anticipe plus de volatilité que l'historique.")

            usable = table[table["Prime cotée"] > 0]
            if usable.empty:
                st.info("Aucune prime cotée exploitable pour cette échéance.")
                return
            strikes = usable["Strike"].tolist()
            chosen = st.selectbox("Contrat à utiliser dans l'outil", strikes,
                                  index=int(np.argmin(np.abs(np.asarray(strikes) - p.K))),
                                  format_func=lambda k: f"Strike {k:,.2f}",
                                  key=f"quoted_strike_{p.ticker}_{expiry}")
            row = usable[usable["Strike"] == chosen].iloc[0]
            st.button(
                f"Utiliser ce contrat : strike {chosen:,.2f}, prime {row['Prime cotée']:,.4f}",
                on_click=use_contract, args=(chosen, days_q, float(row["Prime cotée"])),
                key=f"use_contract_{p.ticker}",
            )
        except Exception as exc:
            st.warning(f"Puts cotés indisponibles : {exc}")


# -----------------------------------------------------------------------------
# Tab 2 — a market shock before expiry
# -----------------------------------------------------------------------------
def tab_scenario(p: Position) -> dict:
    N = p.shares
    st.markdown("### Et si le marché bouge avant l'échéance ?")
    st.write("Le graphique de l'onglet Décision n'est vrai qu'à l'échéance. Avant, le put vaut plus "
             "que son gain immédiat : sa valeur dépend du cours, de la volatilité et du temps restant. "
             "Choisir un choc et comparer la position sans et avec put.")
    a, b, c = st.columns(3)
    with a:
        spot_pct = st.slider("Variation du cours (%)", -50, 50, -20, 1, key="shock_spot")
    with b:
        vol_pp = st.slider("Variation de la volatilité (points de %)", -20, 40, 10, 1, key="shock_vol",
                           help="En cas de krach, la volatilité monte généralement.")
    with c:
        elapsed = st.slider("Jours écoulés", 0, p.days, min(30, p.days), 1, key=f"shock_days_{p.days}")

    S1 = p.S0 * (1 + spot_pct / 100.0)
    sigma1 = max(1e-4, p.sigma + vol_pp / 100.0)
    T1 = (p.days - elapsed) / 365.0
    if p.sigma + vol_pp / 100.0 <= 0:
        st.warning("Ce choc donnerait une volatilité négative ou nulle, ce qui n'a pas de sens : "
                   "elle est ramenée à 0,01 %.")
    put1 = black_scholes(S1, p.K, T1, p.r, sigma1, "Put", p.q).price
    unhedged = N * (S1 - p.S0)
    hedged = N * (S1 - p.S0 + put1 - p.premium)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sans put (base)", signed(unhedged))
    m2.metric("Avec put (alternative)", signed(hedged))
    m3.metric("Apport de la protection", signed(hedged - unhedged))
    m4.metric("Valeur du put / action", f"{put1:,.4f}", delta=f"{put1 - p.premium:+,.4f} vs prime payée")

    left, right = st.columns([0.8, 1.2])
    with left:
        fig = go.Figure(go.Bar(
            x=["Sans put", "Avec put"], y=[unhedged, hedged],
            marker_color=[PURPLE, TEAL], text=[signed(unhedged), signed(hedged)], textposition="outside",
        ))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_yaxes(title="Gain ou perte de la position")
        show_chart(beautify(fig, "Scénario choisi", 400))
    with right:
        shocks = np.linspace(-50, 50, 101)
        spots = p.S0 * (1 + shocks / 100.0)
        before = np.array([
            black_scholes(float(s), p.K, T1, p.r, sigma1, "Put", p.q).price for s in spots
        ])
        at_expiry = pnl_at_expiry(p.S0, p.K, p.premium, spots)[1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=N * (spots - p.S0), name="Sans put",
                                 line=dict(color=PURPLE, width=2.2, dash="dot")))
        fig.add_trace(go.Scatter(x=shocks, y=N * (spots - p.S0 + before - p.premium),
                                 name=f"Avec put, après {elapsed} jours", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=shocks, y=N * at_expiry, name="Avec put, à l'échéance",
                                 line=dict(color=AMBER, width=1.8, dash="dash")))
        fig.add_trace(go.Scatter(x=[spot_pct], y=[hedged], mode="markers", name="Scénario choisi",
                                 marker=dict(size=13, color="#F8FAFC", line=dict(color="#101B31", width=2))))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_xaxes(title="Variation du cours (%)")
        fig.update_yaxes(title="Gain ou perte de la position")
        show_chart(beautify(fig, "Tous les chocs de cours, à volatilité et date du scénario", 400))

    if hedged > unhedged:
        verdict = (f"Dans ce scénario le put réduit la perte de <b>{money(hedged - unhedged)}</b> : "
                   f"{signed(hedged)} au lieu de {signed(unhedged)}.")
    else:
        verdict = (f"Dans ce scénario le put coûte <b>{money(unhedged - hedged)}</b> de plus qu'il ne rapporte : "
                   f"{signed(hedged)} au lieu de {signed(unhedged)}. C'est le prix de l'assurance quand le "
                   "sinistre n'arrive pas.")
    reading(f"<b>Lecture.</b> {verdict} Tous ces chiffres recalculent le put par la formule complète "
            "(« repricing »), avec le nouveau cours, la nouvelle volatilité et le temps restant.")
    if T1 == 0:
        st.info("Tous les jours sont écoulés : le put vaut exactement son gain à l'échéance.")
    return {"spot_pct": spot_pct, "vol_pp": (sigma1 - p.sigma) * 100.0, "elapsed": elapsed,
            "S1": S1, "sigma1": sigma1, "T1": T1, "put1": put1}


# -----------------------------------------------------------------------------
# Tab 3 — the mathematics: Taylor approximation against full repricing
# -----------------------------------------------------------------------------
def tab_taylor(p: Position, scenario: dict) -> None:
    N = p.shares
    g = p.greeks
    st.markdown("### Peut-on se fier au raccourci des sensibilités ?")
    st.write("Les courtiers affichent le Delta et le Gamma d'un put. Ils permettent d'estimer sans "
             "recalcul comment le put réagit à un mouvement du cours : c'est un développement de Taylor "
             "de la valeur du put autour du cours actuel.")
    st.latex(r"P(S_0+\Delta S)-P(S_0)\;\approx\;\underbrace{\Delta\cdot\Delta S}_{\text{ordre 1}}"
             r"\;+\;\underbrace{\tfrac12\,\Gamma\cdot(\Delta S)^2}_{\text{ordre 2}}"
             r"\qquad \Delta=\frac{\partial P}{\partial S},\quad \Gamma=\frac{\partial^2 P}{\partial S^2}")

    k1, k2, k3 = st.columns(3)
    k1.metric("Delta du put", f"{g['Delta']:+.4f}", help="Variation du put pour +1 de cours.")
    k2.metric("Gamma du put", f"{g['Gamma']:.5f}", help="Variation du Delta pour +1 de cours.")
    with k3:
        tolerance_pct = st.number_input(
            "Erreur tolérée (% de la valeur de la position)", min_value=0.01, max_value=10.0,
            value=0.50, step=0.05, key="tolerance",
            help="Au-delà de cette erreur, l'approximation n'est plus jugée acceptable.")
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
        fig.add_trace(go.Scatter(x=shocks, y=exact, name="Recalcul complet",
                                 line=dict(color="#F8FAFC", width=3)))
        fig.add_trace(go.Scatter(x=shocks, y=order1, name="Delta seul (ordre 1)",
                                 line=dict(color=RED, width=2.2, dash="dot")))
        fig.add_trace(go.Scatter(x=shocks, y=order2, name="Delta + Gamma (ordre 2)",
                                 line=dict(color=TEAL, width=2.2, dash="dash")))
        fig.update_xaxes(title="Variation du cours (%)")
        fig.update_yaxes(title="Variation de la valeur du put / action")
        show_chart(beautify(fig, "Variation du put : trois façons de la calculer", 400))
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=(order1 - exact) * N, name="Erreur Delta seul",
                                 line=dict(color=RED, width=2.4)))
        fig.add_trace(go.Scatter(x=shocks, y=(order2 - exact) * N, name="Erreur Delta + Gamma",
                                 line=dict(color=TEAL, width=2.4)))
        fig.add_hrect(y0=-tolerance, y1=tolerance, fillcolor="rgba(251,191,36,0.10)", line_width=0,
                      annotation_text="Zone tolérée", annotation_position="top left")
        fig.update_xaxes(title="Variation du cours (%)")
        fig.update_yaxes(title="Erreur sur la position (approximation − recalcul)")
        show_chart(beautify(fig, "Erreur d'approximation sur toute la position", 400))

    low1, high1 = tolerance_range(shocks, (order1 - exact) * N, tolerance)
    low2, high2 = tolerance_range(shocks, (order2 - exact) * N, tolerance)
    r1, r2 = st.columns(2)
    r1.metric("Delta seul : fiable entre", f"{low1:+.1f} % et {high1:+.1f} %")
    r2.metric("Delta + Gamma : fiable entre", f"{low2:+.1f} % et {high2:+.1f} %")
    reading(
        f"<b>Lecture.</b> Avec une tolérance de {money(tolerance)}, le Delta seul suffit pour des mouvements "
        f"de {low1:+.1f} % à {high1:+.1f} % ; ajouter le Gamma étend la zone à {low2:+.1f} % … {high2:+.1f} %. "
        "Le Delta seul suppose que le put protège toujours dans la même proportion. En réalité, plus le cours "
        "baisse, plus le put protège (son Delta se rapproche de −1) : l'approximation linéaire "
        "<b>sous-estime la protection dans un krach</b>, exactement quand elle compte. Pour les petits "
        "mouvements quotidiens le raccourci suffit ; pour décider d'une couverture contre une forte baisse, "
        "il faut le recalcul complet (onglet Scénario)."
    )

    st.markdown("#### Décomposition du scénario choisi")
    dS_s = scenario["S1"] - p.S0
    terms = taylor_terms(g, dS_s, scenario["vol_pp"], scenario["elapsed"])
    exact_s = scenario["put1"] - p.model_price
    total = sum(terms.values())
    rows = [
        ("Delta · ΔS", f"{g['Delta']:+.4f} × {dS_s:+,.2f}", terms["Delta"]),
        ("½ · Gamma · ΔS²", f"0.5 × {g['Gamma']:.5f} × {dS_s:,.2f}²", terms["Gamma"]),
        ("Vega · Δσ", f"{g['Vega']:.4f} × {scenario['vol_pp']:+.1f} pt", terms["Vega"]),
        ("Theta · jours", f"{g['Theta']:+.4f} × {scenario['elapsed']} j", terms["Theta"]),
        ("Somme des termes (Taylor)", "", total),
        ("Recalcul complet", "P(scénario) − P(aujourd'hui)", exact_s),
        ("Erreur de l'approximation", "", total - exact_s),
    ]
    table = pd.DataFrame(rows, columns=["Terme", "Calcul", "Par action"])
    table["Pour la position"] = table["Par action"] * N
    show_table(table.style.format({"Par action": "{:+,.4f}", "Pour la position": "{:+,.2f}"}))
    st.caption(f"Scénario de l'onglet précédent : cours {scenario['spot_pct']:+d} %, volatilité "
               f"{scenario['vol_pp']:+.1f} pt, {scenario['elapsed']} jours écoulés. Vega et Theta ajoutent "
               "les effets de la volatilité et du temps. Les termes croisés sont ignorés, d'où l'erreur.")


# -----------------------------------------------------------------------------
# Tab 4 — one complete numerical example, from source data to decision
# -----------------------------------------------------------------------------
def tab_example(p: Position, data: pd.DataFrame, returns: pd.Series,
                hist_sigma: float, sigma_is_hist: bool) -> None:
    st.markdown("### Un exemple complet, des données au résultat")
    st.markdown(TAGS, unsafe_allow_html=True)

    st.markdown("#### 1. Les variables")
    sigma_nature = "Calculé (étape 2)" if sigma_is_hist else "Hypothèse (saisie)"
    variables = pd.DataFrame([
        ("S", "Cours de l'action (dernière clôture)", "devise / action", f"{p.S0:,.2f}", "Observé"),
        ("K", "Strike du put", "devise / action", f"{p.K:,.2f}", "Hypothèse (choix)"),
        ("T", "Durée jusqu'à l'échéance", "années (jours / 365)", f"{p.days} / 365 = {p.T:.4f}", "Hypothèse (choix)"),
        ("σ", "Volatilité annuelle", "décimal / an", f"{p.sigma:.4f}", sigma_nature),
        ("r", "Taux sans risque", "décimal / an", f"{p.r:.4f}", "Hypothèse (défaut : bon du Trésor US)"),
        ("q", "Rendement du dividende", "décimal / an", f"{p.q:.4f}", "Hypothèse"),
        ("N", "Nombre d'actions détenues", "actions", f"{p.shares:,}", "Hypothèse (choix)"),
    ], columns=["Symbole", "Signification", "Unité", "Valeur", "Nature"])
    show_table(variables)

    st.markdown("#### 2. Des clôtures observées à la volatilité")
    tail = pd.DataFrame({
        "Date": data.index[-6:].strftime("%d/%m/%Y"),
        "Clôture ajustée (observée)": data["Adjusted_Close"].iloc[-6:].to_numpy(),
        "Rendement log (calculé)": returns.reindex(data.index[-6:]).to_numpy(),
    })
    show_table(tail.style.format({"Clôture ajustée (observée)": "{:,.4f}",
                                  "Rendement log (calculé)": "{:+.6f}"}, na_rep="—"))
    p_t, p_prev = float(data["Adjusted_Close"].iloc[-1]), float(data["Adjusted_Close"].iloc[-2])
    daily = float(returns.std(ddof=1))
    st.latex(rf"r_t=\ln\!\left(\frac{{P_t}}{{P_{{t-1}}}}\right)"
             rf"=\ln\!\left(\frac{{{p_t:.4f}}}{{{p_prev:.4f}}}\right)={math.log(p_t / p_prev):+.6f}")
    st.latex(rf"\hat\sigma=s\cdot\sqrt{{{TRADING_DAYS}}}={daily:.6f}\times{math.sqrt(TRADING_DAYS):.4f}"
             rf"={hist_sigma:.4f}\quad(\text{{écart-type de }}{len(returns)}\text{{ rendements}})")
    if not sigma_is_hist:
        st.caption(f"La volatilité historique vaut {hist_sigma:.2%}, mais une volatilité personnalisée "
                   f"de {p.sigma:.2%} est utilisée dans la suite.")

    st.markdown("#### 3. Le prix du put (Black–Scholes–Merton)")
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
    st.caption("N est la fonction de répartition de la loi normale centrée réduite. "
               "N(−d₂) est la probabilité, dans le modèle (dite risque-neutre), que le put finisse exercé.")

    st.markdown("#### 4. Du prix à la décision")
    summary = hedge_summary(p.S0, p.K, p.premium, p.T)
    if not p.premium_is_model:
        st.caption(f"La prime saisie ({p.premium:,.4f}) remplace le prix du modèle ({p.model_price:,.4f}).")
    st.latex(rf"\text{{Coût}}=N\cdot p={p.shares}\times{p.premium:.4f}={p.shares * p.premium:,.2f}")
    st.latex(rf"\text{{Perte maximale}}=N\,(S-K+p)={p.shares}\times({p.S0:.2f}-{p.K:.2f}+{p.premium:.4f})"
             rf"={p.shares * summary['max_loss']:,.2f}")
    st.latex(rf"\text{{Seuil de rentabilité du put}}=K-p={p.K:.2f}-{p.premium:.4f}"
             rf"={summary['payoff_threshold']:,.2f}")
    reading(
        f"<b>Ce que cela veut dire.</b> Protéger {p.shares:,} actions {p.ticker} pendant {p.days} jours coûte "
        f"{money(p.shares * p.premium)}. La perte est alors plafonnée à {money(p.shares * summary['max_loss'])} "
        f"({summary['max_loss'] / p.S0:.1%} de la position) au lieu de pouvoir atteindre toute sa valeur, et la protection ne "
        f"« rembourse » sa prime que si le cours passe sous {money(summary['payoff_threshold'])}."
    )


# -----------------------------------------------------------------------------
# Tab 5 — the data and where it comes from
# -----------------------------------------------------------------------------
def tab_data(p: Position, period: str, data: pd.DataFrame, returns: pd.Series, report: dict[str, int],
             provenance: str, fetched_at: str, is_fallback: bool) -> None:
    st.markdown("### Données utilisées et traçabilité")
    st.markdown(TAGS, unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Source")
        show_table(pd.DataFrame([
            ("Fournisseur", provenance),
            ("Lien", f"https://finance.yahoo.com/quote/{p.ticker}/history"),
            ("Période observée", f"{data.index[0]:%d/%m/%Y} → {data.index[-1]:%d/%m/%Y}"),
            ("Date de récupération", fetched_at),
            ("Fréquence", "journalière (jours de bourse)"),
            ("Champs utilisés", "Close (cours actuel), Adj Close (rendements)"),
            ("Unité", "devise de cotation du titre, par action"),
        ], columns=["Élément", "Valeur"]))
    with right:
        st.markdown("#### Nettoyage")
        show_table(pd.DataFrame(list(report.items()), columns=["Étape", "Lignes"]))
        st.caption("Les rendements sont calculés sur la clôture ajustée (dividendes et divisions "
                   "d'actions corrigés par Yahoo), sinon un détachement de dividende ressemblerait "
                   "à une baisse. Le premier jour n'a pas de rendement.")
    if is_fallback:
        st.warning("Fichier de secours : seules les clôtures ajustées sont disponibles, et elles "
                   "servent aussi de cours actuel. Les chiffres ne sont pas à jour.")

    fig = go.Figure(go.Scatter(x=data.index, y=data["Adjusted_Close"], name="Clôture ajustée",
                               line=dict(color=TEAL, width=2.4), fill="tozeroy",
                               fillcolor="rgba(45,212,191,0.06)"))
    fig.update_yaxes(title="Clôture ajustée (devise / action)")
    show_chart(beautify(fig, f"{p.ticker} · clôtures ajustées observées", 360))

    rolling = returns.rolling(30).std(ddof=1) * math.sqrt(TRADING_DAYS) * 100
    fig = go.Figure(go.Scatter(x=rolling.index, y=rolling, name="Volatilité sur 30 jours",
                               line=dict(color=AMBER, width=2.4)))
    fig.add_hline(y=p.sigma * 100, line=dict(color=TEAL, dash="dot"),
                  annotation_text="Volatilité utilisée par l'outil")
    fig.update_yaxes(title="Volatilité annualisée (%)")
    show_chart(beautify(fig, "Volatilité glissante sur 30 jours (calculée)", 320))
    st.caption("La volatilité n'est pas constante dans le temps, alors que le modèle la suppose "
               "constante : c'est sa principale limite (onglet Validation & limites).")

    export = data.copy()
    export["Log_Return"] = returns.reindex(export.index)
    export.insert(0, "Ticker", p.ticker)
    export.insert(1, "Source", provenance)
    export.insert(2, "Retrieved", fetched_at)
    st.download_button("↓ Télécharger les données et les rendements (CSV)",
                       export.reset_index().to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"optionlab_{p.ticker}_{data.index[-1]:%Y%m%d}.csv", mime="text/csv")
    st.caption(f"Fenêtre choisie : {PERIODS[period]}. Ce fichier permet de refaire tous les calculs à la main.")


# -----------------------------------------------------------------------------
# Tab 6 — validation and limits
# -----------------------------------------------------------------------------
def extreme_cases(p: Position) -> pd.DataFrame:
    """Run the pricer on extreme and invalid inputs and compare with theory."""
    forward_gap = p.K * math.exp(-p.r * p.T) - p.S0 * math.exp(-p.q * p.T)
    deep_itm = 5 * p.S0
    cases = [
        ("Cas normal : le put choisi, positif et inférieur au strike actualisé",
         None, lambda: black_scholes(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q).price),
        ("Échéance aujourd'hui (T = 0) : gain immédiat max(K − S, 0)",
         max(p.K - p.S0, 0.0), lambda: black_scholes(p.S0, p.K, 0.0, p.r, p.sigma, "Put", p.q).price),
        ("Strike à 20 % du cours : put sans valeur",
         0.0, lambda: black_scholes(p.S0, 0.2 * p.S0, p.T, p.r, p.sigma, "Put", p.q).price),
        ("Strike à 5 fois le cours : K·e^(−rT) − S·e^(−qT)",
         deep_itm * math.exp(-p.r * p.T) - p.S0 * math.exp(-p.q * p.T),
         lambda: black_scholes(p.S0, deep_itm, p.T, p.r, p.sigma, "Put", p.q).price),
        ("Volatilité de 0,01 % : max(K·e^(−rT) − S·e^(−qT), 0)",
         max(forward_gap, 0.0), lambda: black_scholes(p.S0, p.K, p.T, p.r, 1e-4, "Put", p.q).price),
        ("Entrée invalide : volatilité = 0", "refus",
         lambda: black_scholes(p.S0, p.K, p.T, p.r, 0.0, "Put", p.q).price),
        ("Entrée invalide : strike négatif", "refus",
         lambda: black_scholes(p.S0, -10.0, p.T, p.r, p.sigma, "Put", p.q).price),
    ]
    rows = []
    for name, expected, run in cases:
        try:
            got = run()
            if expected == "refus":
                rows.append((name, "Message d'erreur", f"{got:,.4f}", "À vérifier"))
            elif expected is None:
                ok = 0 < got < p.K * math.exp(-p.r * p.T)
                rows.append((name, f"entre 0 et {p.K * math.exp(-p.r * p.T):,.4f}", f"{got:,.4f}",
                             "OK" if ok else "À vérifier"))
            else:
                ok = abs(got - expected) <= 1e-3 * max(1.0, abs(expected))
                rows.append((name, f"{expected:,.4f}", f"{got:,.4f}", "OK" if ok else "À vérifier"))
        except ValueError as exc:
            rows.append((name, "Message d'erreur" if expected == "refus" else str(expected),
                         f"Refusé : {exc}", "OK" if expected == "refus" else "À vérifier"))
    return pd.DataFrame(rows, columns=["Test", "Attendu", "Obtenu", "Verdict"])


def tab_validation(p: Position, hist_sigma: float, provenance: str, fetched_at: str,
                   data: pd.DataFrame, returns: pd.Series) -> None:
    st.markdown("### Les résultats sont-ils justes, et jusqu'où s'y fier ?")

    st.markdown("#### 1. Valeur de référence publiée")
    hull_call = black_scholes(42, 40, 0.5, 0.10, 0.20, "Call").price
    hull_put = black_scholes(42, 40, 0.5, 0.10, 0.20, "Put").price
    show_table(pd.DataFrame([
        ("Call européen", 4.76, hull_call, abs(hull_call - 4.76)),
        ("Put européen", 0.81, hull_put, abs(hull_put - 0.81)),
    ], columns=["Option", "Valeur publiée", "Valeur OptionLab", "Écart"]).style.format(
        {"Valeur publiée": "{:.2f}", "Valeur OptionLab": "{:.4f}", "Écart": "{:.4f}"}))
    st.caption("Exemple de J. Hull, « Options, Futures, and Other Derivatives », chapitre "
               "Black–Scholes–Merton : S = 42, K = 40, r = 10 %, σ = 20 %, T = 0,5 an. "
               "Les écarts viennent de l'arrondi à deux décimales du manuel.")

    st.markdown("#### 2. Seconde méthode indépendante sur le put choisi")
    try:
        tree_eu = binomial_price(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q, steps=500)
        tree_am = binomial_price(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q, steps=500, american=True)
    except ValueError as exc:
        tree_eu = tree_am = None
        st.info(f"Arbre binomial indisponible pour ces paramètres : {exc}")
    if tree_eu is not None:
        b1, b2, b3 = st.columns(3)
        b1.metric("Formule Black–Scholes", f"{p.model_price:,.4f}")
        b2.metric("Arbre binomial, 500 pas", f"{tree_eu:,.4f}")
        b3.metric("Écart", f"{tree_eu - p.model_price:+.4f}")
        st.caption("L'arbre de Cox–Ross–Rubinstein n'utilise ni la loi normale ni la formule fermée : "
                   "il découpe la durée en 500 pas où le cours monte ou descend. Deux méthodes "
                   "différentes qui donnent le même prix se confirment l'une l'autre.")

    st.markdown("#### 3. Cohérence interne des formules")
    rows = []
    for name, (formula, reference) in consistency_checks(p.S0, p.K, p.T, p.r, p.sigma, "Put", p.q).items():
        gap = abs(formula - reference)
        limit = 2e-3 if name.startswith("Gamma") else 2e-5
        rows.append((name, formula, reference, gap, "OK" if gap <= limit else "À vérifier"))
    checks = pd.DataFrame(rows, columns=["Test", "Formule", "Référence", "Écart", "Verdict"])
    show_table(checks.style.format({"Formule": "{:+.6f}", "Référence": "{:+.6f}", "Écart": "{:.2e}"}))
    st.caption("Ces tests montrent que les sensibilités sont bien les dérivées du prix. Ils réutilisent "
               "la formule du prix : ils ne remplacent pas les deux vérifications ci-dessus.")

    st.markdown("#### 4. Cas extrêmes et entrées invalides")
    show_table(extreme_cases(p))
    st.caption("Dans l'interface, les champs sont bornés (strike > 0, échéance de 1 à 1 095 jours, "
               "volatilité de 1 % à 300 %) : une valeur invalide est refusée avant le calcul.")

    st.markdown("#### 5. Ce que les hypothèses changent")
    left, right = st.columns(2)
    with left:
        st.markdown("**La volatilité est estimée, pas connue.**")
        vols = np.linspace(max(0.02, p.sigma * 0.5), p.sigma * 1.8, 60)
        costs = [black_scholes(p.S0, p.K, p.T, p.r, float(v), "Put", p.q).price * p.shares for v in vols]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=vols * 100, y=costs, name="Coût selon le modèle",
                                 line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=[p.sigma * 100], y=[p.model_price * p.shares], mode="markers",
                                 name="Volatilité utilisée",
                                 marker=dict(size=13, color=AMBER, line=dict(color="#101B31", width=2))))
        fig.update_xaxes(title="Volatilité annuelle supposée (%)")
        fig.update_yaxes(title="Coût de la protection")
        show_chart(beautify(fig, "Coût de la protection selon la volatilité", 340))
        st.caption(f"+1 point de volatilité change le coût d'environ {money(p.greeks['Vega'] * p.shares)} "
                   f"(Vega). L'historique donne {hist_sigma:.2%} ; le marché peut en anticiper une autre.")
    with right:
        st.markdown("**Le modèle est européen, les options sur actions sont souvent américaines.**")
        if tree_eu is not None:
            e1, e2 = st.columns(2)
            e1.metric("Put américain (arbre)", f"{tree_am:,.4f}")
            e2.metric("Surcoût de l'exercice anticipé", f"{tree_am - tree_eu:+.4f}")
            st.caption("Un put américain peut être exercé avant l'échéance : il vaut au moins autant "
                       "que le put européen. L'outil sous-estime donc la prime d'un put coté "
                       "d'environ ce montant par action.")
        st.markdown(
            "**Ne pas se fier à l'outil quand :**\n"
            "- une annonce de résultats ou un événement majeur est attendu avant l'échéance "
            "(la volatilité passée ne dit rien du saut à venir) ;\n"
            "- le titre est peu liquide : l'écart entre bid et ask peut dépasser l'écart avec le modèle ;\n"
            "- un dividende important est versé avant l'échéance (q n'est qu'un taux continu approximatif) ;\n"
            "- le cours affiché est une clôture, pas un prix en temps réel ;\n"
            "- les frais de courtage et la fiscalité comptent : ils sont ignorés."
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
    st.download_button("↓ Exporter les entrées et résultats (JSON)",
                       json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                       file_name=f"optionlab_{p.ticker}.json", mime="application/json")


# -----------------------------------------------------------------------------
# Page
# -----------------------------------------------------------------------------
def main() -> None:
    style_app()
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">◈ OPTIONLAB · OUTIL D'AIDE À LA DÉCISION</div>
        <div class="hero-title">Faut-il protéger mes actions avec un <span style="color:#5EEAD4">put</span> ?</div>
        <p class="hero-sub">Pour un investisseur particulier qui détient des actions et craint une baisse :
        combien coûte la protection, quelle perte maximale elle garantit, et à partir de quelle baisse
        elle devient rentable. Outil pédagogique, pas un conseil en investissement.</p>
    </div>
    """, unsafe_allow_html=True)

    # --- 1. Which share?
    st.sidebar.markdown("### ① L'action détenue")
    ticker = st.sidebar.text_input(
        "Ticker Yahoo Finance", "AAPL", max_chars=24,
        help="Exemples : AAPL, MSFT, NVDA, MC.PA, NESN.SW.",
    ).strip().upper()
    period = st.sidebar.selectbox("Historique pour la volatilité", list(PERIODS), index=1,
                                  format_func=PERIODS.get)
    if st.sidebar.button("↻ Actualiser les données", width="stretch"):
        fetch_yahoo.clear()
        fetch_risk_free.clear()
        fetch_expiries.clear()
        fetch_puts.clear()
    if not re.fullmatch(r"[A-Z0-9.^=\-]{1,24}", ticker):
        st.warning("Saisir un ticker Yahoo valide : lettres, chiffres, point ou tiret "
                   "(exemples : AAPL, MC.PA).")
        st.stop()

    try:
        with st.spinner(f"Récupération de {ticker} sur Yahoo Finance…"):
            data, report, fetched_at = fetch_yahoo(ticker, period)
        provenance, is_fallback = "Yahoo Finance via yfinance", False
    except Exception as exc:
        try:
            data, report = fallback_csv(ticker)
        except Exception:
            st.error(f"Impossible de récupérer {ticker} sur Yahoo Finance : {exc}")
            st.info("Vérifier le ticker ou réessayer dans quelques minutes : Yahoo limite parfois "
                    "les requêtes. AAPL, MSFT et NVDA disposent d'une sauvegarde locale.")
            st.stop()
        provenance, is_fallback = "Yahoo Finance, fichier enregistré optionlab_data.csv", True
        fetched_at = LOCAL_RETRIEVED
        st.warning(f"Yahoo Finance est indisponible ({exc}). Utilisation du fichier enregistré pour "
                   f"{ticker} : les cours s'arrêtent au {data.index[-1]:%d/%m/%Y} et ne sont pas actuels.")

    try:
        hist_sigma, returns = historical_volatility(data["Adjusted_Close"])
    except ValueError as exc:
        st.error(f"Impossible d'estimer la volatilité de {ticker} : {exc}")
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

    shares = int(st.sidebar.number_input("Nombre d'actions détenues", min_value=1, max_value=1_000_000,
                                         step=100, key="shares"))

    # --- 2. Which put?
    st.sidebar.markdown("### ② Le put envisagé")
    K = float(st.sidebar.number_input(
        "Strike K (devise du titre)", min_value=0.01, step=float(strike_step), key="strike",
        help=f"Prix de vente garanti. Dernière clôture : {S0:,.2f}. "
             "Un put protecteur a en général un strike un peu sous le cours."))
    days = int(st.sidebar.number_input("Échéance (jours calendaires)", min_value=1, max_value=MAX_DAYS,
                                       step=1, key="days", help="Durée de la protection. 182 jours ≈ 6 mois."))
    premium_box = st.sidebar.container()

    # --- 3. Assumptions
    st.sidebar.markdown("### ③ Hypothèses du modèle")
    sigma_mode = st.sidebar.radio("Volatilité", [HIST_VOL, CUSTOM_VOL], horizontal=True, key="sigma_mode")
    if sigma_mode == HIST_VOL:
        sigma = hist_sigma
        st.sidebar.caption(f"σ = {hist_sigma:.2%} par an, calculée sur {len(returns)} rendements observés.")
    else:
        st.session_state.setdefault("sigma_pct", float(min(300.0, max(1.0, round(hist_sigma * 100, 2)))))
        sigma = st.sidebar.number_input("Volatilité annuelle σ (%)", min_value=1.0, max_value=300.0,
                                        step=0.5, key="sigma_pct") / 100.0
    r = st.sidebar.number_input("Taux sans risque r (% par an)", min_value=-5.0, max_value=30.0,
                                step=0.25, key="r_pct") / 100.0
    if risk_free:
        st.sidebar.caption(f"Par défaut : bon du Trésor US 13 semaines (^IRX), "
                           f"{risk_free[0]:.2f} % au {risk_free[1]}.")
    else:
        st.sidebar.caption(f"Par défaut : {DEFAULT_RATE_PCT:.2f} % (taux Yahoo ^IRX indisponible).")
    q = st.sidebar.number_input("Dividende q (% par an)", min_value=0.0, max_value=25.0, step=0.25,
                                key="q_pct", help="Rendement annuel du dividende. 0 si inconnu.") / 100.0

    T = days / 365.0
    model_price = black_scholes(S0, K, T, r, sigma, "Put", q).price
    greeks = calculate_greeks(S0, K, T, r, sigma, "Put", q)

    with premium_box:
        premium_mode = st.radio("Prime du put", [MODEL_PREMIUM, MANUAL_PREMIUM], horizontal=True,
                                key="premium_mode",
                                help="Prix du modèle Black–Scholes, ou prime réellement cotée.")
        if premium_mode == MANUAL_PREMIUM:
            st.session_state.setdefault("premium_manual", float(max(0.01, round(model_price, 2))))
            premium = float(st.number_input("Prime payée par action", min_value=0.01, step=0.05,
                                            key="premium_manual"))
            st.caption(f"Prix du modèle pour comparaison : {model_price:,.4f}.")
        else:
            premium = model_price
            st.caption(f"Black–Scholes : {model_price:,.4f} par action.")

    with st.sidebar.expander("À propos"):
        st.write("Modèle Black–Scholes–Merton pour options européennes. Données : "
                 "[Yahoo Finance](https://finance.yahoo.com/) via yfinance, clôtures journalières, "
                 "pas de temps réel. Projet académique.")

    p = Position(ticker=ticker, shares=shares, S0=S0, K=K, days=days, r=r, q=q, sigma=sigma,
                 model_price=model_price, premium=premium,
                 premium_is_model=premium_mode == MODEL_PREMIUM, greeks=greeks)

    # --- Header
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Dernière clôture", money(S0), help=f"Observée le {data.index[-1]:%d/%m/%Y}. Pas un prix en temps réel.")
    h2.metric("Valeur de la position", money(p.value), help=f"{shares:,} actions × dernière clôture.")
    h3.metric("Volatilité historique", f"{hist_sigma:.2%}",
              help=f"Calculée sur {len(returns)} rendements journaliers, annualisée par √252.")
    h4.metric("Prime du put / action", f"{premium:,.4f}",
              help="Prix du modèle Black–Scholes." if p.premium_is_model else "Prime saisie par l'utilisateur.")
    st.caption(f"{provenance} · données du {data.index[0]:%d/%m/%Y} au {data.index[-1]:%d/%m/%Y} · "
               f"récupérées le {fetched_at} · montants dans la devise de cotation du titre.")

    tabs = st.tabs(["🛡️ Décision", "⇄ Scénario", "∂ Taylor vs recalcul", "✎ Exemple chiffré",
                    "◫ Données", "◎ Validation & limites"])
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
    st.caption("OPTIONLAB · Projet académique · Les prix sont théoriques : ni conseil en investissement "
               "ni cotation exécutable. Données Yahoo Finance via yfinance, sous réserve de disponibilité.")


if __name__ == "__main__":
    main()
