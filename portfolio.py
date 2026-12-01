"""
Nifty 50 Portfolio Optimization: Monte Carlo vs. Analytical Markowitz Framework.

Compares 10,000 random Monte Carlo portfolios against:
1. Exact Long-Only Optimal Frontier (SLSQP Quadratic Programming)
2. Analytical Unconstrained GMVP & Efficient Frontier (Lagrange Multipliers + Cholesky)
3. Correlated Return Path Simulation via Cholesky Factorization (Sigma = L @ L.T)
"""

import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from analytical_markowitz import (
    analytical_efficient_frontier,
    analytical_gmvp,
    analytical_tangency_portfolio,
    optimize_long_only,
    portfolio_stats,
    simulate_correlated_returns,
)
from cholesky_solver import cholesky_decomposition

SEED = 42
RISK_FREE_RATE = 0.0525  # 5.25% India risk-free benchmark
TRADING_DAYS = 252
NUM_PORTFOLIOS = 10000

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "ICICIBANK.NS",
    "M&M.NS",
    "SUNPHARMA.NS",
    "LT.NS",
]


def fetch_returns(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download closing prices and compute daily simple returns in exact ticker order."""
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    # Enforce exact column alignment with TICKERS (prevents alphabetical mismatch)
    close = close[tickers].dropna()
    return close.pct_change().dropna()


def run_monte_carlo(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    num_portfolios: int,
    rf: float,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Monte Carlo random portfolio weight simulation."""
    rng = np.random.default_rng(seed)
    n_assets = len(mean_returns)
    results = np.zeros((3, num_portfolios), dtype=np.float64)
    weights_record = np.zeros((num_portfolios, n_assets), dtype=np.float64)

    for i in range(num_portfolios):
        w = rng.random(n_assets)
        w /= np.sum(w)
        weights_record[i] = w
        ret, vol, sharpe = portfolio_stats(w, mean_returns, cov_matrix, rf)
        results[0, i] = ret
        results[1, i] = vol
        results[2, i] = sharpe

    return results, weights_record


def print_portfolio_summary(title: str, tickers: list[str], stats: dict) -> None:
    """Pretty-print portfolio metrics and asset allocations."""
    print(f"\n--- {title} ---")
    print(f"Expected Return : {stats['return']:.2%}")
    print(f"Volatility (Risk): {stats['volatility']:.2%}")
    print(f"Sharpe Ratio    : {stats['sharpe']:.4f}")
    print("Weights:")
    for name, w in zip(tickers, stats["weights"]):
        print(f"  {name:<12s}: {w:7.2%}")


def plot_efficient_frontier(
    mc_results: np.ndarray,
    long_only: dict,
    ana_gmvp: dict,
    ana_frontier: tuple[np.ndarray, np.ndarray],
    show: bool,
) -> None:
    """Plot Monte Carlo cloud overlaid with Long-Only & Analytical Frontiers."""
    mc_max_idx = int(np.argmax(mc_results[2]))

    plt.figure(figsize=(12, 7))
    scatter = plt.scatter(
        mc_results[1],
        mc_results[0],
        c=mc_results[2],
        cmap="viridis",
        alpha=0.45,
        s=10,
        label="Monte Carlo (10,000 random portfolios)",
    )
    plt.colorbar(scatter, label="Sharpe Ratio")

    # Long-only exact frontier & unconstrained Markowitz hyperbola
    plt.plot(
        long_only["frontier_vols"],
        long_only["frontier_rets"],
        color="darkorange",
        linewidth=2.5,
        label="Exact Long-Only Efficient Frontier (SLSQP)",
    )
    plt.plot(
        ana_frontier[0],
        ana_frontier[1],
        color="black",
        linestyle="--",
        linewidth=1.8,
        label="Analytical Unconstrained Frontier (Lagrange + Cholesky)",
    )

    # Optimal markers
    plt.scatter(
        mc_results[1, mc_max_idx],
        mc_results[0, mc_max_idx],
        color="red",
        marker="*",
        s=260,
        zorder=5,
        label="MC Max Sharpe",
    )
    plt.scatter(
        long_only["max_sharpe"]["volatility"],
        long_only["max_sharpe"]["return"],
        color="crimson",
        marker="D",
        s=110,
        edgecolor="black",
        zorder=6,
        label="Exact Long-Only Max Sharpe",
    )
    plt.scatter(
        long_only["min_vol"]["volatility"],
        long_only["min_vol"]["return"],
        color="blue",
        marker="o",
        s=110,
        edgecolor="black",
        zorder=6,
        label="Exact Long-Only Min Volatility",
    )
    plt.scatter(
        ana_gmvp["volatility"],
        ana_gmvp["return"],
        color="cyan",
        marker="^",
        s=130,
        edgecolor="black",
        zorder=6,
        label="Analytical Unconstrained GMVP",
    )

    plt.title("Efficient Frontier: Monte Carlo vs. Analytical Markowitz (Nifty50, 2022-2026)")
    plt.xlabel("Annualized Portfolio Volatility (Risk)")
    plt.ylabel("Annualized Expected Return")
    plt.legend(loc="upper left", fontsize=8.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("efficient_frontier.png", dpi=300)
    if show:
        plt.show()
    plt.close()


def plot_weights_comparison(
    ticker_names: list[str],
    mc_max_w: np.ndarray,
    exact_max_w: np.ndarray,
    exact_min_w: np.ndarray,
    ana_gmvp_w: np.ndarray,
    show: bool,
) -> None:
    """Compare Monte Carlo vs. Exact Long-Only vs. Analytical Unconstrained weights."""
    x = np.arange(len(ticker_names))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.bar(x - width / 2, mc_max_w * 100, width, label="Monte Carlo Best", color="salmon")
    ax1.bar(
        x + width / 2,
        exact_max_w * 100,
        width,
        label="Exact Long-Only (SLSQP)",
        color="crimson",
    )
    ax1.set_title("Maximum Sharpe Ratio Portfolio Weights")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ticker_names, rotation=45, ha="right")
    ax1.set_ylabel("Weight (%)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(
        x - width / 2,
        exact_min_w * 100,
        width,
        label="Exact Long-Only Min Vol",
        color="royalblue",
    )
    ax2.bar(
        x + width / 2,
        ana_gmvp_w * 100,
        width,
        label="Analytical GMVP (Unconstrained)",
        color="teal",
    )
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_title("Minimum Volatility Portfolio Weights")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ticker_names, rotation=45, ha="right")
    ax2.set_ylabel("Weight (%)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)

    plt.suptitle(
        "Optimal Portfolio Allocations: Monte Carlo vs. Analytical Optimization",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("portfolio_weights.png", dpi=300)
    if show:
        plt.show()
    plt.close()


def main(show_plots: bool = True) -> None:
    returns = fetch_returns(TICKERS, start="2022-01-01", end="2026-04-01")
    ticker_names = [t.replace(".NS", "") for t in TICKERS]

    annual_returns = (returns.mean() * TRADING_DAYS).to_numpy(dtype=np.float64)
    cov_matrix = (returns.cov() * TRADING_DAYS).to_numpy(dtype=np.float64)

    print("Annual Expected Returns:")
    for name, r in zip(ticker_names, annual_returns):
        print(f"  {name:<12s}: {r:7.2%}")

    # 1. Verify custom Cholesky factorization against NumPy
    L = cholesky_decomposition(cov_matrix)
    assert np.allclose(L @ L.T, cov_matrix, atol=1e-10)
    assert np.allclose(L, np.linalg.cholesky(cov_matrix), atol=1e-10)
    print("\nCholesky factorization Sigma = L @ L.T verified successfully.")

    # 2. Monte Carlo Simulation
    mc_results, mc_weights = run_monte_carlo(
        annual_returns, cov_matrix, NUM_PORTFOLIOS, RISK_FREE_RATE, SEED
    )
    mc_max_idx = int(np.argmax(mc_results[2]))
    mc_min_idx = int(np.argmin(mc_results[1]))

    mc_max_stats = {
        "weights": mc_weights[mc_max_idx],
        "return": float(mc_results[0, mc_max_idx]),
        "volatility": float(mc_results[1, mc_max_idx]),
        "sharpe": float(mc_results[2, mc_max_idx]),
    }
    mc_min_stats = {
        "weights": mc_weights[mc_min_idx],
        "return": float(mc_results[0, mc_min_idx]),
        "volatility": float(mc_results[1, mc_min_idx]),
        "sharpe": float(mc_results[2, mc_min_idx]),
    }

    # 3. Analytical & Long-Only Optimization
    ana_gmvp_stats = analytical_gmvp(cov_matrix, annual_returns, RISK_FREE_RATE)
    ana_tan_stats = analytical_tangency_portfolio(cov_matrix, annual_returns, RISK_FREE_RATE)
    long_only = optimize_long_only(cov_matrix, annual_returns, RISK_FREE_RATE)

    target_grid = np.linspace(
        min(ana_gmvp_stats["return"] - 0.05, float(np.min(mc_results[0]))),
        max(float(np.max(annual_returns)), float(np.max(mc_results[0]))) + 0.03,
        100,
    )
    ana_frontier = analytical_efficient_frontier(cov_matrix, annual_returns, target_grid)

    # 4. Cholesky Correlated Return Path Validation
    _, cov_rel_err = simulate_correlated_returns(
        annual_returns, cov_matrix, num_days=TRADING_DAYS, num_paths=20000, seed=SEED
    )

    print_portfolio_summary("Monte Carlo Max Sharpe Portfolio", ticker_names, mc_max_stats)
    print_portfolio_summary("Exact Long-Only Max Sharpe Portfolio (SLSQP)", ticker_names, long_only["max_sharpe"])
    print_portfolio_summary("Monte Carlo Min Volatility Portfolio", ticker_names, mc_min_stats)
    print_portfolio_summary("Exact Long-Only Min Volatility Portfolio (SLSQP)", ticker_names, long_only["min_vol"])
    print_portfolio_summary("Analytical Unconstrained GMVP (Lagrange + Cholesky)", ticker_names, ana_gmvp_stats)
    print_portfolio_summary("Analytical Unconstrained Tangency Portfolio", ticker_names, ana_tan_stats)
    print(f"\nCholesky Correlated Path Covariance Relative Frobenius Error (20k paths): {cov_rel_err:.4%}")

    plot_efficient_frontier(mc_results, long_only, ana_gmvp_stats, ana_frontier, show_plots)
    plot_weights_comparison(
        ticker_names,
        mc_max_stats["weights"],
        long_only["max_sharpe"]["weights"],
        long_only["min_vol"]["weights"],
        ana_gmvp_stats["weights"],
        show_plots,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nifty50 Portfolio Optimization")
    parser.add_argument("--no-show", action="store_true", help="Save figures without displaying GUI windows")
    args = parser.parse_args()
    main(show_plots=not args.no_show)
