import numpy as np
import pandas as pd
from .portfolio import get_weight_vector


def historical_stress(
    prices: pd.DataFrame,
    start: str,
    end: str,
) -> dict:
    """
    Evaluate portfolio loss and max drawdown over a crisis window.
    Expects price DataFrame; uses equal weights from WEIGHTS config.
    """
    from .data_loader import compute_log_returns
    from .portfolio import compute_portfolio_returns

    window_prices = prices.loc[start:end]
    if window_prices.empty:
        raise ValueError(f"No price data between {start} and {end}")

    returns = compute_log_returns(window_prices)
    weights = get_weight_vector(returns.columns.tolist())
    port_ret = compute_portfolio_returns(returns, weights)

    # cumulative return series
    cum = (1 + port_ret).cumprod()
    # total loss
    total_loss = 1 - cum.iloc[-1]
    # max drawdown
    rolling_max = cum.cummax()
    dd = 1 - cum / rolling_max
    max_dd = dd.max()

    return {
        "total_loss": float(total_loss),
        "max_drawdown": float(max_dd),
        "start": start,
        "end": end,
    }


def hypothetical_shock(
    shocks: dict,
    columns: list[str],
) -> float:
    """
    Apply hypothetical shocks at asset level and return portfolio loss
    (positive number for loss).
    shocks: dict {ticker: return}, e.g. {"SPY": -0.20, "IEF": 0.05, "GLD": 0.10}
    """
    from .portfolio import get_weight_vector

    weights = get_weight_vector(columns)
    shock_vec = np.array([shocks[c] for c in columns], dtype=float)
    port_ret = float(weights @ shock_vec)
    port_loss = -port_ret
    return port_loss
