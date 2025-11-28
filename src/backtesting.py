import numpy as np
import pandas as pd
from .risk_metrics import rolling_hist_var


def var_backtest_exceptions(
    returns: pd.Series,
    window: int = 250,
    alpha: float = 0.99,
) -> pd.DataFrame:
    """
    Compute rolling VaR and count breaches: loss > VaR.
    """
    var_series = rolling_hist_var(returns, window=window, alpha=alpha)
    df = pd.concat([returns, var_series], axis=1).dropna()
    df["loss"] = -df[returns.name]
    df["breach"] = (df["loss"] > df[var_series.name]).astype(int)
    return df


def kupiec_test(df: pd.DataFrame, alpha: float = 0.99) -> dict:
    """
    Simple Kupiec POF (Proportion of Failures) test.
    """
    breaches = int(df["breach"].sum())
    n = len(df)

    # observed failure rate
    pi_hat = breaches / n
    pi_0 = 1 - alpha

    if breaches == 0 or breaches == n:
        # edge case; treat separately
        lr_pof = np.nan
    else:
        log_likelihood_h0 = (
            (n - breaches) * np.log(1 - pi_0) + breaches * np.log(pi_0)
        )
        log_likelihood_h1 = (
            (n - breaches) * np.log(1 - pi_hat) + breaches * np.log(pi_hat)
        )
        lr_pof = -2 * (log_likelihood_h0 - log_likelihood_h1)

    from scipy.stats import chi2

    p_value = 1 - chi2.cdf(lr_pof, df=1) if lr_pof == lr_pof else np.nan

    return {
        "n_obs": n,
        "breaches": breaches,
        "expected_breaches": n * (1 - alpha),
        "observed_rate": pi_hat,
        "expected_rate": pi_0,
        "lr_pof": float(lr_pof) if lr_pof == lr_pof else None,
        "p_value": float(p_value) if p_value == p_value else None,
    }
