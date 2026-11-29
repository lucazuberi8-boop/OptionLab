"""The shares offered in the sidebar: Yahoo Finance ticker -> company name.

The list is closed on purpose: every ticker below was checked on Yahoo Finance
(daily price history available), so the user cannot type a symbol that does not exist.
To offer another share, add a line here and check that the app loads it.

Yahoo quotes options for the US tickers only. For the European shares the model
price is still computed; the optional "quoted premiums" section simply has nothing to show.
"""

TICKERS = {
    # United States — shares
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "Nvidia",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet (Google)",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase",
    "BAC": "Bank of America",
    "GS": "Goldman Sachs",
    "V": "Visa",
    "MA": "Mastercard",
    "PYPL": "PayPal",
    "UNH": "UnitedHealth",
    "JNJ": "Johnson & Johnson",
    "PFE": "Pfizer",
    "MRK": "Merck",
    "ABBV": "AbbVie",
    "LLY": "Eli Lilly",
    "PG": "Procter & Gamble",
    "KO": "Coca-Cola",
    "PEP": "PepsiCo",
    "WMT": "Walmart",
    "COST": "Costco",
    "HD": "Home Depot",
    "MCD": "McDonald's",
    "SBUX": "Starbucks",
    "NKE": "Nike",
    "DIS": "Walt Disney",
    "NFLX": "Netflix",
    "XOM": "ExxonMobil",
    "CVX": "Chevron",
    "BA": "Boeing",
    "AMD": "AMD",
    "INTC": "Intel",
    "CRM": "Salesforce",
    "ADBE": "Adobe",
    "ORCL": "Oracle",
    "CSCO": "Cisco",
    "IBM": "IBM",
    "T": "AT&T",
    "VZ": "Verizon",
    "UBER": "Uber",
    # United States — index funds
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq-100 ETF",
    # Europe — shares (no quoted options on Yahoo)
    "MC.PA": "LVMH (Paris)",
    "OR.PA": "L'Oréal (Paris)",
    "TTE.PA": "TotalEnergies (Paris)",
    "AIR.PA": "Airbus (Paris)",
    "SAN.PA": "Sanofi (Paris)",
    "BNP.PA": "BNP Paribas (Paris)",
    "NESN.SW": "Nestlé (Zurich)",
    "NOVN.SW": "Novartis (Zurich)",
    "UBSG.SW": "UBS (Zurich)",
    "ASML.AS": "ASML (Amsterdam)",
    "SAP.DE": "SAP (Frankfurt)",
    "SIE.DE": "Siemens (Frankfurt)",
}


def label(ticker: str) -> str:
    """How a share appears in the list, e.g. "AAPL · Apple". Typing either part finds it."""
    return f"{ticker} · {TICKERS[ticker]}"
