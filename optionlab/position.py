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
    option_type: str = "Put"   # "Put": shares held; "Call": shares sold short

    @property
    def T(self) -> float:
        return self.days / 365.0

    @property
    def value(self) -> float:
        return self.shares * self.S0

    @property
    def is_put(self) -> bool:
        return self.option_type == "Put"

    @property
    def side(self) -> int:
        """+1 when the shares are held (put), −1 when they were sold short (call)."""
        return 1 if self.is_put else -1

    # --- Words that depend on the direction of the protection
    @property
    def opt(self) -> str:
        return self.option_type.lower()

    @property
    def adverse(self) -> str:
        """The price move the option protects against."""
        return "fall" if self.is_put else "rise"

    @property
    def favourable(self) -> str:
        return "rise" if self.is_put else "fall"

    @property
    def beyond(self) -> str:
        """Side of the threshold on which the option pays off."""
        return "below" if self.is_put else "above"

    @property
    def profit_side(self) -> str:
        """Side of the break-even on which the hedged position makes money."""
        return "above" if self.is_put else "below"

    @property
    def holding(self) -> str:
        return "shares" if self.is_put else "shares sold short"
