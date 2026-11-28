# OptionLab 
## Should you protect your shares with a put?

Live app: https://optionlab-finance-2026.streamlit.app/

**For** a retail investor who owns shares and fears a fall in the price,
**OptionLab helps decide** whether to buy a protective put and at which strike,
**using** daily Yahoo Finance prices, the Black–Scholes–Merton price of the put and a
Taylor (Delta–Gamma) approximation checked against full repricing.

Semester project, Mathematics for finance.

## What our tool answers

| Question | Tab |
|---|---|
| What does the protection cost, what is my maximum loss, and below which price does the put pay for itself? Which strike gives the best trade-off? | Decision |
| What happens to my position, with and without the put, if the market moves before expiry? | Scenario |
| Can I trust the Delta / Gamma shortcut instead of repricing the put, and up to which size of move? | Taylor vs repricing |
| How is one result obtained, step by step, from the source prices to the decision? | Worked example |
| Where do the data come from and how were they cleaned? | Data |
| Are the numbers right, and when should the tool not be relied on? | Validation & limits |

Baseline scenario: the shares alone. Alternative scenario: the shares plus one put per share.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It needs an internet connection to reach Yahoo
Finance (without one it falls back to our saved file `optionlab_data.csv` for AAPL, MSFT, NVDA, etc...).

Run the checks of the mathematics:

```bash
pip install pytest
python -m pytest
```

## Inputs

| Input | Unit | Nature |
|---|---|---|
| Ticker, history window | — | choice |
| Number of shares held | shares | choice |
| Strike K | quote currency per share | choice |
| Expiry | calendar days (T = days / 365) | choice |
| Put premium | quote currency per share | model price, or a quoted premium typed in or picked from the option chain |
| Volatility σ | % per year | calculated from the price history, or typed in |
| Risk-free rate r | % per year | defaults to the 13-week US Treasury bill yield (Yahoo `^IRX`), editable |
| Dividend yield q | % per year | assumption, default 0 |
| Shock to price, volatility and time | %, percentage points, days | hypothetical scenario |

In the app every figure is labelled as observed, calculated or hypothetical.

## Data

| | |
|---|---|
| Provider | Yahoo Finance, downloaded with the `yfinance` Python package |
| Source link | `https://finance.yahoo.com/quote/<TICKER>/history` |
| Fields used | `Close` (current price), `Adj Close` (returns), daily |
| Units | quote currency of the share, per share |
| Observation period | chosen in the app: 6 months to 10 years up to the last close |
| Retrieval date | shown in the app header and stored in the CSV export |
| Option premiums (optional) | Yahoo Finance option chain: `bid`, `ask`, `lastPrice`, `impliedVolatility` |

Cleaning, in this order: rows with a missing or infinite price are dropped, then rows with a
price ≤ 0, then duplicate dates (the last one is kept). The "Data" tab shows how many rows
each step removed. Returns are daily log returns of the adjusted close,
`r_t = ln(P_t / P_{t-1})`; volatility is their sample standard deviation times √252.

**Saved dataset** — `optionlab_data.csv`: adjusted closes of AAPL, MSFT and NVDA in USD per
share, 251 trading days from 2025-11-18 to 2026-11-17, no missing values. Columns: `Date`,
`AAPL_Adj_Close`, `MSFT_Adj_Close`, `NVDA_Adj_Close`. It was added to this repository on
2026-11-18 and is used only when Yahoo Finance cannot be reached.

To reproduce any figure, use the "Download the data and returns" button in the
"Data" tab: the file holds the exact prices and returns behind the numbers on screen.

## Method

- **Price of the put** — Black–Scholes–Merton, European exercise, continuous dividend yield.
- **Decision numbers**, per share, with S the current price, K the strike and p the premium:
  maximum loss = S − K + p; the put pays for itself below K − p at expiry; cost = p / S.
- **Sensitivity** — second-order Taylor expansion of the put value,
  `ΔP ≈ Delta·ΔS + ½·Gamma·ΔS² + Vega·Δσ + Theta·Δt`, compared with full repricing.
  The simpler approach is Delta alone; the app shows the range of price moves on which each
  approximation stays within a chosen error.

## Validation

- Published value: Hull, *Options, Futures, and Other Derivatives* (S = 42, K = 40, r = 10%,
  σ = 20%, T = 0.5): call 4.76, put 0.81. OptionLab gives 4.7594 and 0.8086.
- A separate implementation, a 500-step Cox–Ross–Rubinstein binomial tree, agrees with the
  formula to about one cent on the user's own put.
- Put–call parity and Greeks against finite differences.
- Extreme and invalid inputs (expiry today, far strikes, near-zero volatility, zero
  volatility, negative strike), shown live in the "Validation & limits" tab.
- `tests/test_pricing.py` repeats these checks automatically.

## Assumptions and Limitations

The model assumes European exercise and constant volatility and rates, and ignores fees, taxes
and discrete dividends. Listed equity options are usually American, so quoted put premiums are
somewhat higher than the model price; the app quantifies this with the binomial tree. Prices are
daily closes, not real-time quotes. This is a teaching tool, not investment advice.

## Files

| File | Content |
|---|---|
| `app.py` | the Streamlit interface |
| `pricing.py` | the mathematics, without any interface |
| `tests/test_pricing.py` | automatic checks of the mathematics |
| `optionlab_data.csv` | saved dataset used as a fallback |
| `.streamlit/config.toml` | dark theme |

## Use of AI

AI was used as a coding assistant to help redact the Read.ME file as well as 
write the tests and refactor our code for cleanliness. The team is responsible for the formulas, sources and claims.
