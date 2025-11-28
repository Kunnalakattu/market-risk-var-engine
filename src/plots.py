from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import REPORTS_DIR


def plot_loss_distribution_with_var_es(
    returns: pd.Series,
    var: float,
    es: float,
    alpha: float,
    filename: str,
) -> Path:
    """
    Plot portfolio loss distribution with VaR/ES vertical lines.
    """
    losses = -returns.dropna()
    fig, ax = plt.subplots()
    ax.hist(losses, bins=50, density=True, alpha=0.7)

    ax.axvline(var, linestyle="--", label=f"VaR {int(alpha*100)}%")
    ax.axvline(es, linestyle="-.", label=f"ES {int(alpha*100)}%")

    ax.set_xlabel("Loss")
    ax.set_ylabel("Density")
    ax.set_title(f"Loss Distribution with VaR/ES (alpha={alpha})")
    ax.legend()

    out_path = REPORTS_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_rolling_var_and_losses(
    bt_df: pd.DataFrame,
    alpha: float,
    filename: str,
) -> Path:
    """
    Plot rolling VaR and realized loss over time.
    bt_df must contain columns: 'loss', f'VaR_{int(alpha*100)}'
    """
    col_var = f"VaR_{int(alpha*100)}"

    fig, ax = plt.subplots()
    ax.plot(bt_df.index, bt_df["loss"], label="Realized Loss")
    ax.plot(bt_df.index, bt_df[col_var], label=f"VaR {int(alpha*100)}%", linestyle="--")

    ax.set_xlabel("Date")
    ax.set_ylabel("Loss")
    ax.set_title(f"Rolling VaR Backtest (alpha={alpha})")
    ax.legend()

    out_path = REPORTS_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
