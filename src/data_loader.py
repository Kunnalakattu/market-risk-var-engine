import numpy as np
import pandas as pd
import yfinance as yf

from .config import DATA_DIR, TICKERS, START_DATE, END_DATE


def download_prices(
    tickers=None,
    start: str = START_DATE,
    end: str | None = END_DATE,
    filename: str = "prices.csv",
) -> pd.DataFrame:
    """
    Download daily adjusted close prices for each ticker from Yahoo Finance,
    and save as a clean DataFrame with columns = tickers.
    """
    if tickers is None:
        tickers = TICKERS

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,
        group_by="ticker",
    )

    data = {}

    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            raise KeyError(
                f"Ticker {t} not found in downloaded data columns: {raw.columns}"
            )

        sub = raw[t]

        # Try common price column names in order of preference
        for candidate in ["Close", "Adj Close", "Price"]:
            if candidate in sub.columns:
                data[t] = sub[candidate]
                break
        else:
            raise KeyError(
                f"No suitable price column found for {t}. "
                f"Available columns: {list(sub.columns)}"
            )

    df = pd.DataFrame(data)
    df = df.dropna(how="any")

    out_path = DATA_DIR / filename
    df.to_csv(out_path)
    return df


def load_prices(filename: str = "prices.csv") -> pd.DataFrame:
    """
    Load prices from CSV created by download_prices().
    """
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run download_data.py first.")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns: r_t = ln(P_t / P_{t-1})
    """
    log_ret = np.log(prices / prices.shift(1))
    return log_ret.dropna(how="any")

