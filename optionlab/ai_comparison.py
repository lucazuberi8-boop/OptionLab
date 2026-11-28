"""The tool's problem written as a prompt for an AI assistant, and the tool's own answers."""

from __future__ import annotations

import pandas as pd

from optionlab.formatting import money, signed
from optionlab.position import Position
from optionlab.pricing import black_scholes, hedge_summary, taylor_terms


def ai_prompt(p: Position, scenario: dict, n_returns: int) -> str:
    """The same problem and inputs as the tool, written as a question for an AI assistant."""
    if p.sigma_is_hist:
        vol = (f"{p.sigma:.4%} (estimated from {n_returns} daily log returns of adjusted closing "
               "prices, annualised with the square root of 252)")
    else:
        vol = f"{p.sigma:.4%} (my own assumption)"
    paid = "" if p.premium_is_model else (
        f" The put is quoted on the market at {p.premium:.4f} per share, and that is the premium I would pay.")
    return (
        f"I own {p.shares} shares of {p.ticker}. The last closing price is {p.S0:.2f} per share. "
        f"I am considering buying a European put on these shares, one put per share, with strike {p.K:.2f}, "
        f"expiring in {p.days} calendar days (T = {p.days}/365 years).{paid}\n\n"
        f"Use the Black-Scholes-Merton model with annual volatility {vol}, a continuously compounded "
        f"risk-free rate of {p.r:.4%} per year and a dividend yield of {p.q:.2%} per year.\n\n"
        "1. What is the theoretical price of the put per share, and what does the protection cost in total?\n"
        "2. What is my maximum possible loss with the put, and below which share price at expiry does "
        "the put pay for itself?\n"
        f"3. Suppose that after {scenario['elapsed']} days the share price has changed by "
        f"{scenario['spot_pct']:+d}% and the volatility by {scenario['vol_pp']:+.1f} percentage points. "
        "What is my profit or loss without the put and with the put?\n"
        "4. For that price move alone (same day, same volatility), estimate the change in the put's value "
        "per share using Delta only, then Delta and Gamma, and compare both with a full repricing.\n\n"
        "Show your calculations and give every numerical answer to two decimals."
    )


def ai_reference(p: Position, scenario: dict) -> pd.DataFrame:
    """The tool's own answers to the four questions of the prompt."""
    summary = hedge_summary(p.S0, p.K, p.premium, p.T)
    N = p.shares
    dS = scenario["S1"] - p.S0
    terms = taylor_terms(p.greeks, dS)
    repriced = black_scholes(scenario["S1"], p.K, p.T, p.r, p.sigma, "Put", p.q).price - p.model_price
    rows = [
        ("1", "Theoretical put price per share", f"{p.model_price:,.4f}"),
        ("1", "Total cost of the protection", money(N * p.premium)),
        ("2", "Maximum loss with the put", money(N * summary["max_loss"])),
        ("2", "The put pays for itself below", money(summary["payoff_threshold"])),
        ("3", "Profit or loss without the put", signed(N * dS)),
        ("3", "Profit or loss with the put", signed(N * (dS + scenario["put1"] - p.premium))),
        ("4", "Change in the put, Delta only", f"{terms['Delta']:+,.4f}"),
        ("4", "Change in the put, Delta and Gamma", f"{terms['Delta'] + terms['Gamma']:+,.4f}"),
        ("4", "Change in the put, full repricing", f"{repriced:+,.4f}"),
    ]
    return pd.DataFrame(rows, columns=["Question", "Quantity", "OptionLab's answer"])
