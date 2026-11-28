"""Smoke tests of the whole app, run without the network.

Yahoo Finance is made unreachable, so the app must fall back to the saved
dataset. This checks that every tab still renders after a change to the code.
"""

from pathlib import Path
from unittest import mock

import pytest
import yfinance
from streamlit.testing.v1 import AppTest

from optionlab.ai_comparison import ai_prompt, ai_reference
from optionlab.position import Position
from optionlab.pricing import black_scholes, calculate_greeks

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def offline():
    """Make every Yahoo Finance price request fail."""
    with mock.patch.object(yfinance.Ticker, "history", side_effect=ConnectionError("offline")):
        yield


def run_app(ticker: str = "AAPL") -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60).run()
    if ticker != "AAPL":
        app.text_input[0].set_value(ticker).run()
    return app


def test_every_tab_renders_on_the_saved_dataset(offline):
    app = run_app()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "🛡️ Decision", "⇄ Scenario", "∂ Taylor vs repricing", "✎ Worked example",
        "◫ Data", "◎ Validation & limits", "◈ Why this tool",
    ]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Last close"] == "351.91"  # AAPL, last row of optionlab_data.csv
    assert any("saved file" in w.value for w in app.warning)


def test_changing_the_inputs_recalculates(offline):
    app = run_app()
    before = {m.label: m.value for m in app.metric}["Cost of protection"]
    app.number_input(key="strike").set_value(300.0).run()
    after = {m.label: m.value for m in app.metric}["Cost of protection"]
    assert not app.exception
    assert after != before


def test_switching_to_a_call_protects_a_short_position(offline):
    app = run_app()
    app.radio(key="option_type").set_value("Call").run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert "Maximum loss with call" in metrics and "Call pays off above" in metrics
    # The default call strike is above the price (5% out of the money), unlike the put's.
    assert app.session_state["strike"] > 351.91
    # A rise hurts shares sold short: the default scenario is a +20% move and a loss without the call.
    assert app.slider(key="shock_spot_call").value == 20
    assert metrics["Without call (baseline)"].startswith("-")
    assert float(metrics["With call (alternative)"].replace(",", "")) > float(
        metrics["Without call (baseline)"].replace(",", ""))


def test_an_invalid_ticker_is_refused_with_a_message(offline):
    app = run_app("AA PL!")
    assert not app.exception
    assert any("valid Yahoo ticker" in w.value for w in app.warning)


def test_a_share_without_saved_data_gives_a_clear_error(offline):
    app = run_app("TSLA")
    assert not app.exception
    assert any("Could not fetch TSLA" in e.value for e in app.error)


def test_ai_prompt_and_reference_use_the_same_inputs():
    S0, K, days, r, sigma = 100.0, 95.0, 182, 0.03, 0.25
    price = black_scholes(S0, K, days / 365, r, sigma, "Put").price
    p = Position(ticker="XYZ", shares=100, S0=S0, K=K, days=days, r=r, q=0.0, sigma=sigma,
                 model_price=price, premium=price, premium_is_model=True, sigma_is_hist=True,
                 greeks=calculate_greeks(S0, K, days / 365, r, sigma, "Put"))
    shock = {"spot_pct": -20, "vol_pp": 0.0, "elapsed": 0, "S1": 80.0, "sigma1": sigma,
             "T1": days / 365, "option_value": black_scholes(80.0, K, days / 365, r, sigma, "Put").price}

    prompt = ai_prompt(p, shock, n_returns=250)
    assert "100 shares of XYZ" in prompt and "strike 95.00" in prompt and "250 daily log returns" in prompt

    answers = dict(ai_reference(p, shock)[["Quantity", "OptionLab's answer"]].itertuples(index=False))
    assert answers["Theoretical put price per share"] == f"{price:,.4f}"
    assert answers["Profit or loss without the put"] == "-2,000.00"
    # With no change in volatility or date, the scenario's put is the full repricing.
    assert answers["Change in the put, full repricing"] == f"{shock['option_value'] - price:+,.4f}"
