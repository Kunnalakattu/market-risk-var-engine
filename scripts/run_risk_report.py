from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.config import ALPHAS, N_MC_SIMS, ROLLING_WINDOW  
from src.data_loader import load_prices, compute_log_returns  
from src.portfolio import compute_portfolio_returns, get_weight_vector  
from src.risk_metrics import hist_var_es, gaussian_var_es, mc_var_es 
from src.backtesting import var_backtest_exceptions, kupiec_test  
from src.stress_testing import historical_stress, hypothetical_shock  
from src.plots import plot_loss_distribution_with_var_es, plot_rolling_var_and_losses 


def main():
    # 1. Load data
    prices = load_prices()
    log_ret = compute_log_returns(prices)
    weights = get_weight_vector(log_ret.columns.tolist())
    port_ret = compute_portfolio_returns(log_ret, weights)

    print("Data loaded.")
    print("Portfolio returns sample:")
    print(port_ret.head())

    # 2. Point-in-time VaR/ES
    for alpha in ALPHAS:
        var_h, es_h = hist_var_es(port_ret, alpha=alpha)
        var_g, es_g = gaussian_var_es(port_ret, alpha=alpha)
        var_mc, es_mc = mc_var_es(log_ret, weights, alpha=alpha, n_sims=N_MC_SIMS)

        print(f"\n=== Risk metrics (alpha={alpha}) ===")
        print(f"Historical VaR: {var_h:.4%}, ES: {es_h:.4%}")
        print(f"Gaussian   VaR: {var_g:.4%}, ES: {es_g:.4%}")
        print(f"MC         VaR: {var_mc:.4%}, ES: {es_mc:.4%}")

        # 3. Plots
        plot_loss_distribution_with_var_es(
            returns=port_ret,
            var=var_h,
            es=es_h,
            alpha=alpha,
            filename=f"loss_dist_var_es_hist_alpha_{int(alpha*100)}.png",
        )

    # 4. Backtesting 
    alpha_bt = 0.99
    bt_df = var_backtest_exceptions(port_ret, window=ROLLING_WINDOW, alpha=alpha_bt)
    stats = kupiec_test(bt_df, alpha=alpha_bt)

    print("\n=== VaR Backtest (Kupiec POF) ===")
    for k, v in stats.items():
        print(f"{k}: {v}")

    plot_rolling_var_and_losses(
        bt_df=bt_df,
        alpha=alpha_bt,
        filename=f"rolling_var_backtest_alpha_{int(alpha_bt*100)}.png",
    )

    # 5. Stress tests
    print("\n=== Historical Stress Tests ===")
    covid = historical_stress(prices, start="2020-02-15", end="2020-03-31")
    print("COVID-19:", covid)

    print("\n=== Hypothetical Shock ===")
    shocks = {"SPY": -0.20, "IEF": 0.05, "GLD": 0.10}
    columns = log_ret.columns.tolist()
    hyp_loss = hypothetical_shock(shocks, columns)
    print(f"Scenario {shocks} -> portfolio loss: {hyp_loss:.2%}")


if __name__ == "__main__":
    main()
