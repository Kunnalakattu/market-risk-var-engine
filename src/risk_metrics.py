import numpy as np
import pandas as pd
from scipy.stats import norm


def hist_var_es(
    returns: pd.Series,
    alpha: float = 0.95,
) -> tuple[float, float]:
    """
    Historical VaR and ES for 1-day horizon.
    VaR/ES are returned as positive loss numbers.

    We work with the loss distribution L = -R.
    VaR_alpha = alpha-quantile of L
    ES_alpha  = mean of L conditional on L >= VaR_alpha
    """
    r = returns.dropna().values
    if r.size == 0:
        raise ValueError("No returns provided")

    losses = -r  # positive when return is negative
    losses_sorted = np.sort(losses)  # ascending

    n = len(losses_sorted)

    # index for alpha-quantile (e.g. alpha=0.99 -> 99% quantile)
    idx = int(alpha * n)
    if idx >= n:
        idx = n - 1
    if idx < 0:
        idx = 0

    var = losses_sorted[idx]
    es = losses_sorted[idx:].mean()  # tail beyond VaR

    return float(var), float(es)


def gaussian_var_es(
    returns: pd.Series,
    alpha: float = 0.95,
) -> tuple[float, float]:
    """
    Parametric Gaussian VaR and ES.
    We assume R ~ N(mu_R, sigma_R^2), so L = -R ~ N(mu_L, sigma_L^2)
    where mu_L = -mu_R, sigma_L = sigma_R.
    VaR/ES returned as positive loss values.
    """
    r = returns.dropna()
    mu_r = r.mean()
    sigma_r = r.std(ddof=1)

    if sigma_r <= 0:
        raise ValueError("Zero or negative volatility in returns.")

    mu_L = -mu_r
    sigma_L = sigma_r

    z = norm.ppf(alpha)  # quantile of loss distribution

    var = mu_L + sigma_L * z
    es = mu_L + sigma_L * norm.pdf(z) / (1 - alpha)

    return float(var), float(es)


def mc_var_es(
    asset_returns: pd.DataFrame,
    weights: np.ndarray,
    alpha: float = 0.95,
    n_sims: int = 100_000,
) -> tuple[float, float]:
    """
    Monte Carlo VaR and ES with multivariate normal on RETURN vector,
    then transformed to loss distribution. VaR/ES are positive loss values.
    """
    r = asset_returns.dropna()
    mu_vec = r.mean().values
    cov_mat = r.cov().values

    # Cholesky for correlation
    L = np.linalg.cholesky(cov_mat)
    n_assets = len(weights)

    z = np.random.randn(n_sims, n_assets)
    sims = z @ L.T + mu_vec  # simulated returns per asset
    port_sims = sims @ weights  # simulated portfolio returns

    losses = -port_sims  # loss distribution
    losses_sorted = np.sort(losses)

    idx = int(alpha * n_sims)
    if idx >= n_sims:
        idx = n_sims - 1
    if idx < 0:
        idx = 0

    var = losses_sorted[idx]
    es = losses_sorted[idx:].mean()

    return float(var), float(es)


def rolling_hist_var(
    returns: pd.Series,
    window: int = 250,
    alpha: float = 0.99,
) -> pd.Series:
    """
    Rolling historical VaR over a given window.
    VaR is the alpha-quantile of the loss distribution over each window.
    """
    vals = []
    idxs = []
    r = returns.dropna()

    for i in range(window, len(r)):
        win = r.iloc[i - window : i]
        var, _ = hist_var_es(win, alpha=alpha)
        vals.append(var)
        idxs.append(r.index[i])

    return pd.Series(vals, index=idxs, name=f"VaR_{int(alpha*100)}")
