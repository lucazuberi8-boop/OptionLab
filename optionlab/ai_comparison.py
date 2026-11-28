"""The tool's problem written as a prompt for an AI assistant, and the tool's own answers."""

from __future__ import annotations

import pandas as pd

from optionlab.formatting import money, signed
from optionlab.position import Position
from optionlab.pricing import black_scholes, hedge_summary, taylor_terms


def ai_prompt(p: Position, scenario: dict, n_returns: int) -> str:
    """The same problem and inputs as the tool, written as a question for an AI assistant."""
    opt = p.opt
    if p.sigma_is_hist:
        vol = (f"{p.sigma:.4%} (estimated from {n_returns} daily log returns of adjusted closing "
               "prices, annualised with the square root of 252)")
    else:
        vol = f"{p.sigma:.4%} (my own assumption)"
    paid = "" if p.premium_is_model else (
        f" The {opt} is quoted on the market at {p.premium:.4f} per share, and that is the premium I would pay.")
    position = (f"I own {p.shares} shares of {p.ticker}." if p.is_put
                else f"I have sold short {p.shares} shares of {p.ticker}.")
    return (
        f"{position} The last closing price is {p.S0:.2f} per share. "
        f"I am considering buying a European {opt} on these shares, one {opt} per share, with strike {p.K:.2f}, "
        f"expiring in {p.days} calendar days (T = {p.days}/365 years).{paid}\n\n"
        f"Use the Black-Scholes-Merton model with annual volatility {vol}, a continuously compounded "
        f"risk-free rate of {p.r:.4%} per year and a dividend yield of {p.q:.2%} per year.\n\n"
        f"1. What is the theoretical price of the {opt} per share, and what does the protection cost in total?\n"
        f"2. What is my maximum possible loss with the {opt}, and {p.beyond} which share price at expiry does "
        f"the {opt} pay for itself?\n"
        f"3. Suppose that after {scenario['elapsed']} days the share price has changed by "
        f"{scenario['spot_pct']:+d}% and the volatility by {scenario['vol_pp']:+.1f} percentage points. "
        f"What is my profit or loss without the {opt} and with the {opt}?\n"
        f"4. For that price move alone (same day, same volatility), estimate the change in the {opt}'s value "
        "per share using Delta only, then Delta and Gamma, and compare both with a full repricing.\n\n"
        "Show your calculations and give every numerical answer to two decimals."
    )


def ai_reference(p: Position, scenario: dict) -> pd.DataFrame:
    """The tool's own answers to the four questions of the prompt."""
    opt = p.opt
    summary = hedge_summary(p.S0, p.K, p.premium, p.T, p.option_type)
    N = p.shares
    dS = scenario["S1"] - p.S0
    terms = taylor_terms(p.greeks, dS)
    repriced = (black_scholes(scenario["S1"], p.K, p.T, p.r, p.sigma, p.option_type, p.q).price
                - p.model_price)
    rows = [
        ("1", f"Theoretical {opt} price per share", f"{p.model_price:,.4f}"),
        ("1", "Total cost of the protection", money(N * p.premium)),
        ("2", f"Maximum loss with the {opt}", money(N * summary["max_loss"])),
        ("2", f"The {opt} pays for itself {p.beyond}", money(summary["payoff_threshold"])),
        ("3", f"Profit or loss without the {opt}", signed(N * (p.side * dS))),
        ("3", f"Profit or loss with the {opt}",
         signed(N * (p.side * dS + scenario["option_value"] - p.premium))),
        ("4", f"Change in the {opt}, Delta only", f"{terms['Delta']:+,.4f}"),
        ("4", f"Change in the {opt}, Delta and Gamma", f"{terms['Delta'] + terms['Gamma']:+,.4f}"),
        ("4", f"Change in the {opt}, full repricing", f"{repriced:+,.4f}"),
    ]
    return pd.DataFrame(rows, columns=["Question", "Quantity", "OptionLab's answer"])
