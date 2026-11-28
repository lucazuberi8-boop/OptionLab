"""Checks of the mathematics in optionlab/pricing.py. Run with:  python -m pytest"""

import math

import numpy as np
import pandas as pd
import pytest

from optionlab.pricing import (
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

# A typical protective put: spot 100, strike 95, six months.
S, K, T, R, SIGMA, Q = 100.0, 95.0, 0.5, 0.03, 0.25, 0.01


def test_published_textbook_value():
    """Hull, Options, Futures, and Other Derivatives: c = 4.76, p = 0.81."""
    assert black_scholes(42, 40, 0.5, 0.10, 0.20, "Call").price == pytest.approx(4.76, abs=0.005)
    assert black_scholes(42, 40, 0.5, 0.10, 0.20, "Put").price == pytest.approx(0.81, abs=0.005)


def test_hand_calculation():
    """S = K = 100, T = 1, r = 5%, sigma = 20%: d1 = 0.35, d2 = 0.15 by hand."""
    result = black_scholes(100, 100, 1.0, 0.05, 0.20, "Put")
    assert result.d1 == pytest.approx(0.35)
    assert result.d2 == pytest.approx(0.15)
    # P = 100·e^(−0.05)·N(−0.15) − 100·N(−0.35) with N from a normal table.
    assert result.price == pytest.approx(95.1229 * 0.44038 - 100 * 0.36317, abs=1e-3)


def test_binomial_tree_agrees_with_formula():
    formula = black_scholes(S, K, T, R, SIGMA, "Put", Q).price
    assert binomial_price(S, K, T, R, SIGMA, "Put", Q, steps=500) == pytest.approx(formula, abs=0.01)


def test_american_put_is_worth_at_least_the_european_put():
    european = binomial_price(S, K, T, R, SIGMA, "Put", Q, steps=300)
    american = binomial_price(S, K, T, R, SIGMA, "Put", Q, steps=300, american=True)
    assert american >= european


def test_put_call_parity_and_greeks():
    for name, (formula, reference) in consistency_checks(S, K, T, R, SIGMA, "Put", Q).items():
        assert formula == pytest.approx(reference, abs=2e-3 if name.startswith("Gamma") else 2e-5), name


def test_put_delta_is_between_minus_one_and_zero():
    assert -1.0 < calculate_greeks(S, K, T, R, SIGMA, "Put", Q)["Delta"] < 0.0


def test_at_expiry_the_put_is_worth_its_payoff():
    assert black_scholes(80, 95, 0.0, R, SIGMA, "Put").price == 15.0
    assert black_scholes(120, 95, 0.0, R, SIGMA, "Put").price == 0.0


def test_extreme_strikes():
    assert black_scholes(S, 20.0, T, R, SIGMA, "Put", Q).price == pytest.approx(0.0, abs=1e-6)
    deep = black_scholes(S, 500.0, T, R, SIGMA, "Put", Q).price
    assert deep == pytest.approx(500 * math.exp(-R * T) - S * math.exp(-Q * T), abs=1e-6)


@pytest.mark.parametrize("bad", [
    dict(S=-1.0), dict(K=0.0), dict(sigma=0.0), dict(T=-0.1), dict(S=float("nan")),
])
def test_invalid_inputs_are_refused(bad):
    inputs = dict(S=S, K=K, T=T, r=R, sigma=SIGMA)
    inputs.update(bad)
    with pytest.raises(ValueError):
        black_scholes(**inputs)


def test_taylor_second_order_beats_first_order():
    greeks = calculate_greeks(S, K, T, R, SIGMA, "Put", Q)
    base = black_scholes(S, K, T, R, SIGMA, "Put", Q).price
    for dS in (-20.0, -10.0, 10.0, 20.0):
        exact = black_scholes(S + dS, K, T, R, SIGMA, "Put", Q).price - base
        terms = taylor_terms(greeks, dS)
        first = terms["Delta"]
        second = terms["Delta"] + terms["Gamma"]
        assert abs(second - exact) < abs(first - exact)


def test_taylor_is_exact_for_tiny_moves():
    greeks = calculate_greeks(S, K, T, R, SIGMA, "Put", Q)
    base = black_scholes(S, K, T, R, SIGMA, "Put", Q).price
    exact = black_scholes(S + 0.01, K, T, R, SIGMA, "Put", Q).price - base
    assert sum(taylor_terms(greeks, 0.01).values()) == pytest.approx(exact, abs=1e-7)


def test_tolerance_range():
    shocks = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    errors = np.array([5.0, 0.5, 0.0, 0.2, 0.9, 4.0])
    assert tolerance_range(shocks, errors, 1.0) == (-1.0, 2.0)


def test_protective_put_caps_the_loss():
    premium = 4.0
    unhedged, hedged = pnl_at_expiry(S, K, premium, np.array([0.01, 50.0, 95.0, 100.0, 130.0]))
    summary = hedge_summary(S, K, premium, T)
    assert summary["max_loss"] == 9.0                    # 100 − 95 + 4
    assert hedged.min() == pytest.approx(-summary["max_loss"])
    assert unhedged[0] == pytest.approx(-99.99)          # without the put the loss is not capped
    assert hedged[-1] == pytest.approx(unhedged[-1] - premium)
    assert summary["payoff_threshold"] == 91.0           # below it the put has paid for itself
    near = pnl_at_expiry(S, K, premium, np.array([90.0, 92.0]))[1]
    assert near[0] > 90.0 - S    # at 90 the hedged position does better than the shares alone
    assert near[1] < 92.0 - S    # at 92 the premium has cost more than the put paid


def test_protective_call_caps_the_loss_of_a_short_position():
    strike, premium = 105.0, 4.0
    unhedged, hedged = pnl_at_expiry(S, strike, premium, np.array([50.0, 100.0, 105.0, 150.0, 1000.0]), "Call")
    summary = hedge_summary(S, strike, premium, T, "Call")
    assert summary["max_loss"] == 9.0                    # 105 − 100 + 4
    assert hedged.min() == pytest.approx(-summary["max_loss"])
    assert unhedged[-1] == pytest.approx(-900.0)         # without the call the loss has no limit
    assert hedged[0] == pytest.approx(unhedged[0] - premium)   # a fall is a gain, less the premium
    assert summary["payoff_threshold"] == 109.0          # above it the call has paid for itself
    assert summary["breakeven"] == 96.0                  # below it the hedged short makes money
    near = pnl_at_expiry(S, strike, premium, np.array([110.0, 108.0]), "Call")[1]
    assert near[0] > S - 110.0   # at 110 the hedged position does better than the short alone
    assert near[1] < S - 108.0   # at 108 the premium has cost more than the call paid


def test_put_and_call_protection_are_mirror_images():
    """A put 5 below the price and a call 5 above it, same premium: same maximum loss."""
    put = hedge_summary(S, 95.0, 4.0, T, "Put")
    call = hedge_summary(S, 105.0, 4.0, T, "Call")
    assert put["max_loss"] == call["max_loss"]
    assert put["payoff_threshold"] - S == -(call["payoff_threshold"] - S)
    assert put["breakeven"] - S == -(call["breakeven"] - S)


def test_unknown_option_type_is_refused():
    with pytest.raises(ValueError):
        hedge_summary(S, K, 4.0, T, "Straddle")


def test_historical_volatility_matches_a_manual_calculation():
    rng = np.random.default_rng(0)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))))
    volatility, returns = historical_volatility(prices)
    manual = np.diff(np.log(prices.to_numpy()))
    assert len(returns) == 59
    assert volatility == pytest.approx(manual.std(ddof=1) * math.sqrt(252))


def test_historical_volatility_needs_enough_data():
    with pytest.raises(ValueError):
        historical_volatility(pd.Series([100.0, 101.0, 102.0]))
