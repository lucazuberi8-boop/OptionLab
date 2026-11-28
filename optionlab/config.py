"""Constants shared by the whole app: colours, labels, limits and file locations."""

from pathlib import Path

# Colours
TEAL = "#2DD4BF"
PURPLE = "#A78BFA"
AMBER = "#FBBF24"
RED = "#FB7185"
MUTED = "#94A3B8"
PLOT_BG = "rgba(0,0,0,0)"

# History windows offered in the sidebar: Yahoo code -> label
PERIODS = {"6mo": "6 months", "1y": "1 year", "2y": "2 years", "5y": "5 years", "10y": "10 years"}

# Saved dataset, used only when Yahoo Finance cannot be reached
LOCAL_FILE = Path(__file__).resolve().parents[1] / "optionlab_data.csv"
LOCAL_COLS = {"AAPL": "AAPL_Adj_Close", "MSFT": "MSFT_Adj_Close", "NVDA": "NVDA_Adj_Close"}
LOCAL_RETRIEVED = "18 Nov 2026 at the latest (date the file was added to the repository)"

# Sidebar choices
MODEL_PREMIUM = "Model price"
MANUAL_PREMIUM = "Entered premium"
HIST_VOL = "Historical"
CUSTOM_VOL = "Custom"

MAX_DAYS = 1095            # longest expiry accepted, in calendar days
DEFAULT_RATE_PCT = 3.0     # risk-free rate used when the Treasury bill yield is unavailable
DATE = "%d %b %Y"          # how dates are displayed
