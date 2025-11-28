from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Universe and weights
TICKERS = ["SPY", "IEF", "GLD"]
WEIGHTS = {
    "SPY": 0.5,
    "IEF": 0.3,
    "GLD": 0.2,
}

# Data window
START_DATE = "2010-01-01"
END_DATE = None  # latest

# Risk settings
ALPHAS = [0.95, 0.99]
ROLLING_WINDOW = 250  # trading days for rolling VaR
N_MC_SIMS = 100_000   # Monte Carlo simulations
