"""OptionLab — should I protect my shares with a put?

Entry point of the Streamlit app:  streamlit run app.py

A decision tool for a retail investor who owns shares and wonders whether to
buy a protective put, and at which strike. This file only assembles the page;
the code lives in the optionlab package:

    optionlab/pricing.py      the mathematics (no interface)
    optionlab/market_data.py  Yahoo Finance prices and the saved fallback file
    optionlab/sidebar.py      the inputs
    optionlab/tabs/           one module per tab
"""

from __future__ import annotations

import streamlit as st

from optionlab import sidebar
from optionlab.config import DATE
from optionlab.formatting import money
from optionlab.market_data import DataUnavailable, Market, load_market
from optionlab.position import Position
from optionlab.tabs import context, data, decision, example, scenario, taylor, validation
from optionlab.ui import style_app

TAB_LABELS = ["🛡️ Decision", "⇄ Scenario", "∂ Taylor vs repricing", "✎ Worked example",
              "◫ Data", "◎ Validation & limits", "◈ Why this tool"]


def show_hero(option_type: str) -> None:
    """The question the tool answers, for the type of protection chosen in the sidebar."""
    if option_type == "Put":
        question = 'Should I protect my shares with a <span style="color:#5EEAD4">put</span>?'
        who, move = "owns shares and fears a fall in the price", "fall"
    else:
        question = 'Should I protect my short position with a <span style="color:#5EEAD4">call</span>?'
        who, move = "has sold shares short and fears a rise in the price", "rise"
    st.markdown(f"""
    <div class="hero">
        <div class="hero-eyebrow">◈ OPTIONLAB · DECISION TOOL</div>
        <div class="hero-title">{question}</div>
        <p class="hero-sub">For a retail investor who {who}:
        what the protection costs, what maximum loss it guarantees, and how far the price must {move}
        before it pays off. A teaching tool, not investment advice.</p>
    </div>
    """, unsafe_allow_html=True)


def load_market_or_stop(ticker: str, period: str) -> Market:
    """Load the price history, or explain the problem to the user and stop the page."""
    try:
        with st.spinner(f"Fetching {ticker} from Yahoo Finance…"):
            m = load_market(ticker, period)
    except DataUnavailable as exc:
        st.error(f"Could not fetch {ticker} from Yahoo Finance: {exc}")
        st.info("Check the ticker or try again in a few minutes: Yahoo sometimes limits "
                "requests. AAPL, MSFT and NVDA have a saved local file.")
        st.stop()
    except ValueError as exc:
        st.error(f"Could not estimate the volatility of {ticker}: {exc}")
        st.stop()
    if m.is_fallback:
        st.warning(f"Yahoo Finance is unavailable ({m.yahoo_error}). Using the saved file for {ticker}: "
                   f"prices stop on {m.data.index[-1]:{DATE}} and are not current.")
    return m


def show_header(p: Position, m: Market) -> None:
    """The four figures everything else is built on, and where the data comes from."""
    first, last = m.data.index[0], m.data.index[-1]
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Last close", money(p.S0), help=f"Observed on {last:{DATE}}. Not a real-time price.")
    h2.metric("Position value", money(p.value), help=f"{p.shares:,} shares × last close.")
    h3.metric("Historical volatility", f"{m.hist_sigma:.2%}",
              help=f"Calculated from {len(m.returns)} daily returns, annualised with √252.")
    h4.metric(f"{p.option_type} premium / share", f"{p.premium:,.4f}",
              help="Black–Scholes model price." if p.premium_is_model else "Premium entered by the user.")
    st.caption(f"{m.provenance} · data from {first:{DATE}} to {last:{DATE}} · "
               f"retrieved {m.fetched_at} · amounts in the share's quote currency.")


def main() -> None:
    st.set_page_config(page_title="OptionLab | Protecting shares with a put", page_icon="🛡️",
                       layout="wide", initial_sidebar_state="expanded")
    style_app()
    show_hero(sidebar.current_option_type())

    ticker, period = sidebar.choose_share()
    m = load_market_or_stop(ticker, period)
    p = sidebar.choose_position(m)
    show_header(p, m)

    tabs = st.tabs(TAB_LABELS)
    with tabs[0]:
        decision.render(p)
    with tabs[1]:
        shock = scenario.render(p)  # reused by the two tabs that analyse the same scenario
    with tabs[2]:
        taylor.render(p, shock)
    with tabs[3]:
        example.render(p, m)
    with tabs[4]:
        data.render(p, m)
    with tabs[5]:
        validation.render(p, m)
    with tabs[6]:
        context.render(p, m, shock)

    st.divider()
    st.caption("OPTIONLAB · Mathematics for Economics and Finance 2026-2027 · Prices are theoretical: "
               "neither investment advice nor an executable quote. Yahoo Finance data via yfinance, "
               "subject to availability.")


if __name__ == "__main__":
    main()
