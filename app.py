import math
import re

import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import norm
import streamlit as st
import yfinance as yf

st.set_page_config(page_title='OptionLab', page_icon='📈', layout='wide')

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock(ticker: str, period: str) -> pd.DataFrame:
    history = yf.Ticker(ticker).history(
        period=period, interval='1d', auto_adjust=False, actions=False, timeout=15
    )
    if history is None or history.empty:
        raise ValueError('Aucune donnée disponible. Vérifie le ticker ou réessaie plus tard.')
    if 'Close' not in history.columns:
        raise ValueError('Yahoo Finance ne fournit pas de prix de clôture pour ce ticker.')
    adj_col = 'Adj Close' if 'Adj Close' in history.columns else 'Close'
    data = history[['Close', adj_col]].copy()
    data.columns = ['Close', 'Adjusted_Close']
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data['Close'] > 0) & (data['Adjusted_Close'] > 0)]
    data = data.loc[~data.index.duplicated(keep='last')].sort_index()
    if len(data) < 30:
        raise ValueError('Au moins 30 observations journalières valides sont nécessaires.')
    data.index = pd.to_datetime(data.index).tz_localize(None)
    return data


def historical_volatility(prices: pd.Series):
    returns = np.log(prices / prices.shift(1)).dropna()
    if len(returns) < 2:
        raise ValueError('Pas assez de rendements pour estimer la volatilité.')
    return float(returns.std(ddof=1) * np.sqrt(252)), returns


def black_scholes(S, K, T, r, sigma, option_type):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError('Spot, strike, maturité et volatilité doivent être strictement positifs.')
    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == 'Call':
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


st.title('📈 OptionLab')
st.caption('Educational European option valuation using Yahoo Finance data and Black–Scholes.')
st.sidebar.header('1. Select underlying stock')
ticker = st.sidebar.text_input(
    'Yahoo Finance ticker', value='AAPL', max_chars=24,
    help='Exemples : AAPL, TSLA, NVDA, NESN.SW, MC.PA, BTC-USD'
).strip().upper()
period = st.sidebar.selectbox('Historical period', ['6mo', '1y', '2y', '5y'], index=1)
if st.sidebar.button('Refresh Yahoo data'):
    fetch_stock.clear()

if not ticker:
    st.info('Entre un ticker Yahoo Finance dans la barre latérale.')
    st.stop()
if not re.fullmatch(r'[A-Z0-9.^=\-]{1,24}', ticker):
    st.error('Format de ticker non valide. Exemples : AAPL, NESN.SW, BTC-USD.')
    st.stop()

try:
    with st.spinner(f'Loading {ticker} from Yahoo Finance…'):
        data = fetch_stock(ticker, period)
        volatility, returns = historical_volatility(data['Adjusted_Close'])
except Exception as exc:
    st.error(f'Unable to load {ticker}: {exc}')
    st.info('Vérifie le symbole sur Yahoo Finance. Le service peut limiter temporairement les appels automatisés.')
    st.stop()

latest_close = float(data['Close'].iloc[-1])
latest_date = data.index[-1]
st.subheader(f'Historical data — {ticker}')
c1, c2, c3 = st.columns(3)
c1.metric('Latest daily close (not live)', f'{latest_close:,.2f}',
          help=f'Last observation: {latest_date:%d %b %Y}; quoted in the ticker’s Yahoo currency')
c2.metric('Annualised historical volatility', f'{volatility:.2%}')
c3.metric('Daily price observations', f'{len(data):,}')
st.caption(
    f'Source: Yahoo Finance via yfinance | {ticker} | '
    f'{data.index[0]:%Y-%m-%d} to {latest_date:%Y-%m-%d} | '
    f'{len(returns)} daily returns | requested window: {period}. '
    'Quote currency depends on the ticker. Price data may be delayed.'
)

with st.expander('How is historical volatility calculated?'):
    st.latex(r'r_t=\ln(P_t/P_{t-1})')
    st.latex(r'\sigma_{annual}=s(r_t)\sqrt{252}')
    st.write('Daily logarithmic returns are calculated from adjusted closes; sample standard '
             'deviation is annualised using 252 trading days. Historical volatility is not implied volatility.')

chart_data = pd.DataFrame({'Date': data.index, 'Adjusted close': data['Adjusted_Close'].values})
st.plotly_chart(px.line(chart_data, x='Date', y='Adjusted close',
                        title=f'{ticker} — adjusted closing prices'), use_container_width=True)
ret_chart = pd.DataFrame({'Date': returns.index, 'Daily log return': returns.values})
st.plotly_chart(px.line(ret_chart, x='Date', y='Daily log return',
                        title=f'{ticker} — daily logarithmic returns'), use_container_width=True)

st.divider()
st.header('2. Black–Scholes option calculator')
st.write('The model prices a European option. You can override the historical volatility and reference spot price.')
left, right = st.columns(2)
with left:
    option_type = st.radio('Option type', ['Call', 'Put'], horizontal=True)
    S = st.number_input('Underlying spot price (Yahoo quote currency)', min_value=0.01,
                        value=float(latest_close), step=1.0, key=f'spot_{ticker}')
    K = st.number_input('Strike price (same currency as spot)', min_value=0.01,
                        value=float(max(0.01, round(latest_close / 5) * 5)), step=1.0,
                        key=f'strike_{ticker}')
    T = st.number_input('Time to maturity (years)', min_value=0.01, max_value=10.0,
                        value=0.5, step=0.1)
with right:
    r_pct = st.number_input('Risk-free interest rate (%)', min_value=-10.0, max_value=30.0,
                            value=3.0, step=0.25)
    use_historical = st.checkbox('Use historical volatility as default', value=True)
    default_vol = float(volatility * 100 if use_historical else 20.0)
    sigma_pct = st.number_input('Volatility (%)', min_value=0.01, max_value=500.0,
                                value=default_vol, step=1.0,
                                key=f'vol_{ticker}_{period}_{use_historical}')
    market_premium = st.number_input('Observed option market premium (optional)',
                                     min_value=0.0, value=0.0, step=0.1)

price = black_scholes(S, K, T, r_pct / 100, sigma_pct / 100, option_type)
intrinsic = max(S - K, 0.0) if option_type == 'Call' else max(K - S, 0.0)
time_value = max(price - intrinsic, 0.0)
a, b, c = st.columns(3)
a.metric(f'Black–Scholes {option_type} value', f'{price:.4f}')
b.metric('Intrinsic value', f'{intrinsic:.4f}')
c.metric('Time value', f'{time_value:.4f}')
if market_premium > 0:
    st.metric('Market premium minus theoretical value', f'{market_premium - price:.4f}')
st.caption('All values are per underlying share in the ticker’s quote currency. '
           'This is a theoretical model, not a trading recommendation.')

st.subheader('Sensitivity to volatility')
vol_grid = np.linspace(max(0.01, sigma_pct * 0.5), min(500.0, sigma_pct * 1.5), 31)
sens_df = pd.DataFrame({
    'Volatility (%)': vol_grid,
    'Theoretical option value': [
        black_scholes(S, K, T, r_pct / 100, v / 100, option_type) for v in vol_grid
    ]
})
st.plotly_chart(px.line(sens_df, x='Volatility (%)', y='Theoretical option value',
                        title='Black–Scholes sensitivity to volatility'), use_container_width=True)

st.subheader('Option payoff at expiration')
terminal_prices = np.linspace(max(0.01, S * 0.5), S * 1.5, 100)
payoffs = np.maximum(terminal_prices - K, 0) if option_type == 'Call' else np.maximum(K - terminal_prices, 0)
payoff_df = pd.DataFrame({'Stock price at expiration': terminal_prices, 'Payoff': payoffs})
st.plotly_chart(px.line(payoff_df, x='Stock price at expiration', y='Payoff',
                        title=f'Expiration payoff — {option_type}'), use_container_width=True)
st.caption('The payoff chart excludes the initial option premium; it does not represent net profit.')

with st.expander('Data source and limitations'):
    st.write('Source: Yahoo Finance via the yfinance Python package. Adjusted daily closes '
             'are used to estimate historical volatility, while the latest ordinary close is '
             'the editable reference input for option valuation.')
    st.write('For reproducibility, record the symbol, requested period, first/last observation dates, '
             'retrieval date, cleaning steps and a frozen CSV snapshot used for the final numerical example.')
    st.write('Black–Scholes assumes a European option, no dividends, constant volatility/rates '
             'and lognormal stock prices. Dividend-paying stocks may require a dividend-aware model. '
             'Some assets have different trading calendars; the 252-day annualisation is a stock-market convention.')
