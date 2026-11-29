# OptionLab 
## Should you protect your shares with a put?

Live app: https://optionlab-interactive.streamlit.app/

**For** a retail investor who owns shares and fears a fall in the price,
**OptionLab helps decide** whether to buy a protective put and at which strike,
**using** daily Yahoo Finance prices, the Black–Scholes–Merton price of the put and a
Taylor (Delta–Gamma) approximation checked against full repricing.
**Compared with** a stop-loss order, a strategy guide or an options profit calculator,
**it contributes** a side-by-side comparison with the unhedged position on the user's own
shares, in which every number can be traced from the source prices through the formula to
the result.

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
| Who needs this, what already exists, and how does an AI assistant do on the same problem? | Why this tool |

Baseline scenario: the shares alone. Alternative scenario: the shares plus one put per share.

**Put or call.** The sidebar offers the mirror case as well. A *put* protects shares you own
against a fall in the price. A *call* protects shares you have sold short against a rise. The
same calculations apply with the direction reversed: the maximum loss becomes
strike − price + premium, and the call pays for itself above strike + premium.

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
| Share | Yahoo Finance ticker | picked from a searchable list of 58 shares, so a ticker that does not exist cannot be entered |
| History window | 6 months to 10 years | choice |
| Number of shares held (put) or sold short (call) | shares | choice |
| Type of protection | put or call | choice |
| Strike K | quote currency per share | choice |
| Expiry | calendar days (T = days / 365) | choice |
| Option premium | quote currency per share | model price, or a quoted premium typed in or picked from the option chain |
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
  For a call on shares sold short: maximum loss = K − S + p; it pays for itself above K + p.
- **Sensitivity** — second-order Taylor expansion of the put value,
  `ΔP ≈ Delta·ΔS + ½·Gamma·ΔS² + Vega·Δσ + Theta·Δt`, compared with full repricing.
  The simpler approach is Delta alone; the app shows the range of price moves on which each
  approximation stays within a chosen error.

## Validation

- Published value: Hull, *Options, Futures, and Other Derivatives*, 9th edition, Chapter 15
  (S = 42, K = 40, r = 10%, σ = 20%, T = 0.5): call 4.76, put 0.81. OptionLab gives 4.7594
  and 0.8086.
- A separate implementation, a 500-step Cox–Ross–Rubinstein binomial tree, agrees with the
  formula to about one cent on the user's own put.
- Put–call parity and Greeks against finite differences.
- Extreme and invalid inputs (expiry today, far strikes, near-zero volatility, zero
  volatility, negative strike), shown live in the "Validation & limits" tab.
- `tests/test_pricing.py` repeats these checks automatically, and `tests/test_app.py` checks
  that every tab still renders.

## Assumptions and Limitations

The model assumes European exercise and constant volatility and rates, and ignores fees, taxes
and discrete dividends. Listed equity options are usually American, so quoted put premiums are
somewhat higher than the model price; the app quantifies this with the binomial tree. Prices are
daily closes, not real-time quotes. This is a teaching tool, not investment advice.

## Evidence of need and existing alternatives

Why the decision matters:

- Retail trading in US options has grown rapidly; retail investors favour cheap weekly options
  with an average bid–ask spread of 12.6% and lose money on average [1]. Costs matter, so the
  cost of a hedge should be seen before buying it.
- A protective put is not free insurance: in the typical case it reduces drawdowns far less
  effectively than simply holding fewer shares [2]. Whether to hedge, and at which strike, is a
  real trade-off between cost and protection.
- The usual free alternative, a stop-loss order, does not guarantee a selling price: the stop
  price is only a trigger [3].

| Alternative | What it already does well | What it leaves to the investor |
|---|---|---|
| Stop-loss order (established practice) [3] | Free, simple, no premium, available at most brokers. | No guaranteed selling price; the position is sold, so a rebound is missed. |
| OIC strategy guide, Protective Put (published method) [4] | Authoritative and free; gives the purpose, the maximum-loss formula and the break-even. | Formulas only: no calculation on the investor's own share, strike and date, and nothing before expiry. |
| OptionStrat profit calculator (existing tool) [5] | Market option quotes (delayed 15 minutes in the free version), cost, maximum loss, break-even, profit table by price and date. Uses an American pricing model, which suits listed share options better than ours. | Its feature list shows results, not the calculation behind them; several analytics are reserved for paying members. |
| OptionLab | Shares alone against shares plus put on the user's own position; every formula shown with its numbers; data source and cleaning visible; error of the Delta / Gamma shortcut measured. | European model on closing prices: it underestimates listed put premiums and is not real time. |

We do not claim that OptionLab is more accurate than these tools. Its contribution is that the
comparison and the calculation can be inspected.

- **Researched facts:** the findings and features above, each from the cited source.
- **Assumptions:** that an investor deciding on a hedge wants to see the calculation, and that
  the protection is held for a few months.
- **Not tested:** no user interview was carried out; the existence of alternatives does not show
  that investors would adopt or pay for this tool; OptionStrat's paid features were not tried.

Sources:

1. Bryzgalova, S., Pavlova, A. & Sikorskaya, T. (2023). Retail Trading in Options and the Rise
   of the Big Three Wholesalers. *The Journal of Finance*, 78(6), 3465–3514.
   https://doi.org/10.1111/jofi.13285
2. Israelov, R. (2019). Pathetic Protection: The Elusive Benefits of Protective Puts.
   *The Journal of Alternative Investments*, Winter 2019.
   https://www.aqr.com/insights/research/white-papers/pathetic-protection-the-elusive-benefits-of-protective-puts
3. U.S. Securities and Exchange Commission, Office of Investor Education and Assistance.
   Stop, Stop-Limit, and Trailing Stop Orders – Investor Bulletin. 13 July 2017, updated
   18 August 2026.
   https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-15
4. The Options Industry Council (OCC). Protective Put (Married Put). Accessed 28 November 2026.
   https://www.optionseducation.org/strategies/all-strategies/protective-put-married-put
5. OptionStrat. Features and FAQ. Accessed 28 November 2026.
   https://optionstrat.com/features and https://optionstrat.com/faq
6. Hull, J. C. *Options, Futures, and Other Derivatives*, 9th edition, Pearson. Chapter 15,
   The Black–Scholes–Merton Model.

## Comparison with an AI assistant

The "Why this tool" tab writes the problem currently set in the tool as a prompt for a
general-purpose AI assistant, with the same inputs, and lists OptionLab's own answers to check
the response against. The "Download the prompt and OptionLab's answers" button saves both in
one file, ready to receive the assistant's response, the model used and the date.

## Files

```
app.py                     entry point: assembles the page (streamlit run app.py)
optionlab/
    pricing.py             the mathematics, without any interface
    market_data.py         Yahoo Finance prices, cleaning, saved fallback file
    position.py            the investor's position: shares, put, assumptions
    sidebar.py             the inputs
    tickers.py             the shares offered in the sidebar
    ai_comparison.py       the prompt for an AI assistant and the tool's own answers
    config.py              constants: colours, labels, limits
    formatting.py          how amounts are displayed
    ui.py                  page style and chart helpers
    tabs/
        decision.py        tab 1: cost, maximum loss, strike comparison
        quoted_options.py  tab 1, optional section: real quoted premiums
        scenario.py        tab 2: market shock before expiry
        taylor.py          tab 3: Delta / Gamma approximation against repricing
        example.py         tab 4: worked example
        data.py            tab 5: source, cleaning, export
        validation.py      tab 6: validation and limits
        context.py         tab 7: need, alternatives, AI comparison
tests/
    test_pricing.py        checks of the mathematics
    test_app.py            the whole app runs, offline, on the saved dataset
optionlab_data.csv         saved dataset used as a fallback
.streamlit/config.toml     dark theme
```

Each tab module exposes one `render()` function. To change a tab, edit its module; to change a
formula, edit `optionlab/pricing.py` and run the tests.

## Use of AI

AI was used as a coding assistant to help write the Read.ME file as well as 
write the tests and refactor our code for cleanliness. Our team is responsible for the implementation, formulas, sources and claims.
