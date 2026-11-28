"""How amounts are displayed."""


def money(x: float) -> str:
    return f"{x:,.2f}"


def signed(x: float) -> str:
    return f"{x:+,.2f}"
