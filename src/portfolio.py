import numpy as np
import pandas as pd
from .config import WEIGHTS


def get_weight_vector(columns: list[str]) -> np.ndarray:
    """
    Convert dict weights to vector aligned with DataFrame columns.
    """
    w = np.array([WEIGHTS[c] for c in columns], dtype=float)
    w = w / w.sum()
    return w


def compute_portfolio_returns(
    asset_returns: pd.DataFrame,
    weights: np.ndarray | None = None,
) -> pd.Series:
    """
    Compute portfolio returns given asset log-returns and weights.
    """
    if weights is None:
        weights = get_weight_vector(asset_returns.columns.tolist())

    port_ret = asset_returns.values @ weights
    return pd.Series(port_ret, index=asset_returns.index, name="portfolio_ret")
