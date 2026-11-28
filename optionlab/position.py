"""The investor's position: the shares held, the put considered and the assumptions."""

from __future__ import annotations

from dataclasses import dataclass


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
    sigma_is_hist: bool  # True when sigma is the historical estimate
    greeks: dict

    @property
    def T(self) -> float:
        return self.days / 365.0

    @property
    def value(self) -> float:
        return self.shares * self.S0
