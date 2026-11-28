"""OptionLab — the mathematics, with no user interface.

Everything here is a pure function, so it can be tested without Streamlit
(see tests/test_pricing.py).

Conventions
-----------
* S, K, premiums and option values are per share, in the quote currency.
* r, q and sigma are decimal fractions per year (3% = 0.03).
* T is in calendar years (days / 365).
* Vega and Rho are per +1 percentage POINT; Theta is per calendar day.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


class BSMResult(NamedTuple):
    price: float
    d1: float
    d2: float


# -----------------------------------------------------------------------------
# Black–Scholes–Merton price and Greeks
# -----------------------------------------------------------------------------
def black_scholes(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "Put", q: float = 0.0,
) -> BSMResult:
    """European option price with continuous dividend yield q.

    At T = 0 the option is worth its intrinsic payoff.
    """
    if not all(math.isfinite(float(x)) for x in (S, K, T, r, sigma, q)):
        raise ValueError("The model inputs must be finite numbers.")
    if S <= 0 or K <= 0 or sigma <= 0:
        raise ValueError("The share price, the strike and the volatility must be > 0.")
    if T < 0:
        raise ValueError("The time to expiry cannot be negative.")
    if option_type not in ("Call", "Put"):
        raise ValueError("Unknown option type (Call or Put).")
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
    option_type: str = "Put", q: float = 0.0,
) -> dict[str, float]:
    """Analytic partial derivatives of the price, in practical units.

    Delta: per +1 unit of S.          Gamma: change of Delta per +1 unit of S.
    Vega:  per +1 percentage point of volatility.
    Theta: per calendar day passing.  Rho: per +1 percentage point of r.
    """
    if T <= 0:
        raise ValueError("The sensitivities are not defined at expiry (T = 0).")
    d1, d2 = black_scholes(S, K, T, r, sigma, option_type, q)[1:]
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    root = math.sqrt(T)
    pdf = norm.pdf(d1)

    gamma = disc_q * pdf / (S * sigma * root)
    vega = S * disc_q * pdf * root / 100.0
    decay = -(S * disc_q * pdf * sigma) / (2 * root)
    if option_type == "Call":
        delta = disc_q * norm.cdf(d1)
        theta_year = decay - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
        rho = K * T * disc_r * norm.cdf(d2) / 100.0
    else:
        delta = disc_q * (norm.cdf(d1) - 1)
        theta_year = decay + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
        rho = -K * T * disc_r * norm.cdf(-d2) / 100.0

    return {
        "Delta": float(delta),
        "Gamma": float(gamma),
        "Vega": float(vega),
        "Theta": float(theta_year / 365.0),
        "Rho": float(rho),
    }


# -----------------------------------------------------------------------------
# Taylor approximation of a change in option value
# -----------------------------------------------------------------------------
def taylor_terms(
    greeks: dict[str, float], dS: float, dvol_pp: float = 0.0, days: float = 0.0,
) -> dict[str, float]:
    """Each term of the second-order Taylor expansion of the option value.

    dV ≈ Delta·dS + ½·Gamma·dS² + Vega·dσ + Theta·dt
    with dσ in percentage points and dt in calendar days.
    """
    return {
        "Delta": greeks["Delta"] * dS,
        "Gamma": 0.5 * greeks["Gamma"] * dS**2,
        "Vega": greeks["Vega"] * dvol_pp,
        "Theta": greeks["Theta"] * days,
    }


def tolerance_range(shocks: np.ndarray, errors: np.ndarray, tolerance: float) -> tuple[float, float]:
    """Widest interval of shocks around 0 on which |error| stays within tolerance.

    `shocks` must be sorted and contain 0. Returns (lowest, highest) shock.
    """
    shocks = np.asarray(shocks, dtype=float)
    ok = np.abs(np.asarray(errors, dtype=float)) <= tolerance
    centre = int(np.argmin(np.abs(shocks)))
    low = high = centre
    while low > 0 and ok[low - 1]:
        low -= 1
    while high < len(shocks) - 1 and ok[high + 1]:
        high += 1
    return float(shocks[low]), float(shocks[high])


# -----------------------------------------------------------------------------
# Protective option: one option per share
#   Put  protects shares that are held, against a fall in the price.
#   Call protects shares that were sold short, against a rise in the price.
# -----------------------------------------------------------------------------
def position_side(option_type: str) -> float:
    """+1 when the shares are held (protected by a put), −1 when sold short (call)."""
    if option_type not in ("Call", "Put"):
        raise ValueError("Unknown option type (Call or Put).")
    return 1.0 if option_type == "Put" else -1.0


def pnl_at_expiry(S0: float, K: float, premium: float, ST, option_type: str = "Put"):
    """Profit per share at expiry, without and with the protective option.

    Put,  shares held:        unhedged ST − S0;  hedged adds max(K − ST, 0) − premium.
    Call, shares sold short:  unhedged S0 − ST;  hedged adds max(ST − K, 0) − premium.
    Interest on the premium and transaction costs are ignored.
    """
    side = position_side(option_type)
    ST = np.asarray(ST, dtype=float)
    unhedged = side * (ST - S0)
    hedged = unhedged + np.maximum(side * (K - ST), 0.0) - premium
    return unhedged, hedged


def hedge_summary(S0: float, K: float, premium: float, T: float,
                  option_type: str = "Put") -> dict[str, float]:
    """Key decision numbers of a protective put or call, per share."""
    if S0 <= 0 or K <= 0 or premium < 0 or T <= 0:
        raise ValueError("Share price, strike and time to expiry must be > 0; the premium >= 0.")
    side = position_side(option_type)
    return {
        # Worst case: the option is exercised at K and the premium is lost.
        # Put: S0 − K + premium.  Call: K − S0 + premium.
        "max_loss": side * (S0 - K) + premium,
        # Beyond this price at expiry the hedged position beats the unhedged one
        # (below it for a put, above it for a call).
        "payoff_threshold": K - side * premium,
        # Price at expiry from which the hedged position makes money
        # (above it for a put, below it for a call).
        "breakeven": S0 + side * premium,
        "cost_pct": premium / S0,
        "cost_pct_annual": premium / S0 / T,
    }


# -----------------------------------------------------------------------------
# Real data: historical volatility
# -----------------------------------------------------------------------------
def historical_volatility(prices: pd.Series) -> tuple[float, pd.Series]:
    """Sample standard deviation of daily log returns, annualised with √252."""
    clean = pd.to_numeric(prices, errors="coerce")
    clean = clean.where(clean > 0).dropna()
    returns = np.log(clean / clean.shift(1)).dropna()
    if len(returns) < 20:
        raise ValueError("At least 21 valid prices are needed to estimate the volatility.")
    volatility = float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS))
    if not math.isfinite(volatility) or volatility <= 0:
        raise ValueError("Historical volatility is zero or undefined: choose another share or another period.")
    return volatility, returns


# -----------------------------------------------------------------------------
# Independent checks
# -----------------------------------------------------------------------------
def binomial_price(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "Put", q: float = 0.0,
    steps: int = 500, american: bool = False,
) -> float:
    """Cox–Ross–Rubinstein binomial tree.

    A separate implementation: it uses no normal distribution and no closed
    formula, so it can confirm (or contradict) `black_scholes`. With
    `american=True` it also values early exercise, which Black–Scholes cannot.
    """
    if min(S, K, T, sigma) <= 0 or steps < 1:
        raise ValueError("Share price, strike, time to expiry, volatility and number of steps must be > 0.")
    dt = T / steps
    up = math.exp(sigma * math.sqrt(dt))
    down = 1.0 / up
    prob = (math.exp((r - q) * dt) - down) / (up - down)
    if not 0.0 < prob < 1.0:
        raise ValueError("The binomial tree is unstable for these inputs (volatility too low compared with the rate).")
    discount = math.exp(-r * dt)
    sign = 1.0 if option_type == "Call" else -1.0

    j = np.arange(steps + 1)
    values = np.maximum(sign * (S * up**j * down ** (steps - j) - K), 0.0)
    for n in range(steps - 1, -1, -1):
        values = discount * (prob * values[1:] + (1.0 - prob) * values[:-1])
        if american:
            j = np.arange(n + 1)
            values = np.maximum(values, sign * (S * up**j * down ** (n - j) - K))
    return float(values[0])


def consistency_checks(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "Put", q: float = 0.0,
) -> dict[str, tuple[float, float]]:
    """Internal consistency: put–call parity and Greeks vs finite differences.

    Returns {name: (value from the formulas, reference value)}. These checks
    reuse `black_scholes`, so they prove the formulas agree with each other,
    not that the price itself is right — see `binomial_price` for that.
    """
    def value(spot=S, vol=sigma):
        return black_scholes(spot, K, T, r, vol, option_type, q).price

    call = black_scholes(S, K, T, r, sigma, "Call", q).price
    put = black_scholes(S, K, T, r, sigma, "Put", q).price
    parity_target = S * math.exp(-q * T) - K * math.exp(-r * T)

    hS = S * 1e-4
    numeric_delta = (value(S + hS) - value(S - hS)) / (2 * hS)
    numeric_gamma = (value(S + hS) - 2 * value() + value(S - hS)) / hS**2
    hv = min(1e-4, sigma * 0.25)
    numeric_vega = (value(vol=sigma + hv) - value(vol=sigma - hv)) / (2 * hv) / 100.0

    greeks = calculate_greeks(S, K, T, r, sigma, option_type, q)
    return {
        "Put–call parity: C − P = S·e^(−qT) − K·e^(−rT)": (call - put, parity_target),
        "Delta vs finite difference": (greeks["Delta"], numeric_delta),
        "Gamma vs finite difference": (greeks["Gamma"], numeric_gamma),
        "Vega vs finite difference": (greeks["Vega"], numeric_vega),
    }
