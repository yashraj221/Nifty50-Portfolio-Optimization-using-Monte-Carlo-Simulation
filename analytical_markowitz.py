"""
Analytical Markowitz Mean-Variance Optimization & Long-Only Frontier.

Derives closed-form solutions via Lagrange multipliers and solves linear
systems using custom Cholesky decomposition (no explicit matrix inversion).
"""

import numpy as np
from scipy.optimize import minimize

from cholesky_solver import cholesky_decomposition, solve_cholesky


def portfolio_stats(
    weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray, rf: float
) -> tuple[float, float, float]:
    """Return annualized (return, volatility, sharpe_ratio) for given weights."""
    ret = float(np.dot(weights, mean_returns))
    vol = float(np.sqrt(weights.T @ cov_matrix @ weights))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def analytical_gmvp(
    cov_matrix: np.ndarray, mean_returns: np.ndarray, rf: float
) -> dict:
    """
    Global Minimum-Variance Portfolio (GMVP) derived via Lagrange multipliers:
        w* = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)
    """
    cov = np.asarray(cov_matrix, dtype=np.float64)
    mu = np.asarray(mean_returns, dtype=np.float64)
    n = cov.shape[0]
    ones = np.ones(n, dtype=np.float64)

    L = cholesky_decomposition(cov)
    z = solve_cholesky(L, ones)  # z = Sigma^{-1} @ 1

    A = float(np.dot(ones, z))
    weights = z / A
    ret, vol, sharpe = portfolio_stats(weights, mu, cov, rf)

    return {
        "weights": weights,
        "return": ret,
        "volatility": vol,
        "sharpe": sharpe,
    }


def analytical_tangency_portfolio(
    cov_matrix: np.ndarray, mean_returns: np.ndarray, rf: float
) -> dict:
    """
    Unconstrained Maximum Sharpe (Tangency) Portfolio:
        w_tan* = Sigma^{-1} (mu - rf * 1) / (1^T Sigma^{-1} (mu - rf * 1))
    """
    cov = np.asarray(cov_matrix, dtype=np.float64)
    mu = np.asarray(mean_returns, dtype=np.float64)
    n = cov.shape[0]
    ones = np.ones(n, dtype=np.float64)
    excess_mu = mu - rf * ones

    L = cholesky_decomposition(cov)
    z = solve_cholesky(L, excess_mu)  # z = Sigma^{-1} @ (mu - rf * 1)

    weights = z / float(np.dot(ones, z))
    ret, vol, sharpe = portfolio_stats(weights, mu, cov, rf)

    return {
        "weights": weights,
        "return": ret,
        "volatility": vol,
        "sharpe": sharpe,
    }


def analytical_efficient_frontier(
    cov_matrix: np.ndarray, mean_returns: np.ndarray, target_returns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact unconstrained Markowitz hyperbola via two-fund separation theorem.
    """
    cov = np.asarray(cov_matrix, dtype=np.float64)
    mu = np.asarray(mean_returns, dtype=np.float64)
    n = cov.shape[0]
    ones = np.ones(n, dtype=np.float64)

    L = cholesky_decomposition(cov)
    inv_sigma_ones = solve_cholesky(L, ones)
    inv_sigma_mu = solve_cholesky(L, mu)

    A = float(ones @ inv_sigma_ones)
    B = float(ones @ inv_sigma_mu)
    C = float(mu @ inv_sigma_mu)
    D = A * C - B ** 2

    vols = []
    for target in target_returns:
        w = ((C - B * target) * inv_sigma_ones + (A * target - B) * inv_sigma_mu) / D
        vols.append(np.sqrt(float(w.T @ cov @ w)))

    return np.asarray(vols), np.asarray(target_returns)


def optimize_long_only(
    cov_matrix: np.ndarray, mean_returns: np.ndarray, rf: float
) -> dict:
    """
    Long-only (w_i >= 0, sum(w) = 1) Maximum Sharpe and Minimum Variance
    portfolios plus the constrained efficient frontier via SLSQP.
    """
    cov = np.asarray(cov_matrix, dtype=np.float64)
    mu = np.asarray(mean_returns, dtype=np.float64)
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    # 1. Long-Only Global Minimum Variance
    min_var_res = minimize(
        lambda w: float(w.T @ cov @ w),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
        options={"ftol": 1e-12},
    )
    w_min = min_var_res.x
    r_min, v_min, s_min = portfolio_stats(w_min, mu, cov, rf)

    # 2. Long-Only Maximum Sharpe Ratio
    max_sharpe_res = minimize(
        lambda w: -portfolio_stats(w, mu, cov, rf)[2],
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
        options={"ftol": 1e-12},
    )
    w_sharpe = max_sharpe_res.x
    r_sharpe, v_sharpe, s_sharpe = portfolio_stats(w_sharpe, mu, cov, rf)

    # 3. Long-Only Efficient Frontier curve
    target_rets = np.linspace(r_min, float(np.max(mu)), 80)
    frontier_vols = []
    frontier_rets = []
    for target in target_rets:
        constraints = [
            sum_constraint,
            {"type": "eq", "fun": lambda w, t=target: float(np.dot(w, mu)) - t},
        ]
        res = minimize(
            lambda w: float(w.T @ cov @ w),
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10},
        )
        if res.success:
            frontier_vols.append(np.sqrt(res.fun))
            frontier_rets.append(target)

    return {
        "min_vol": {
            "weights": w_min,
            "return": r_min,
            "volatility": v_min,
            "sharpe": s_min,
        },
        "max_sharpe": {
            "weights": w_sharpe,
            "return": r_sharpe,
            "volatility": v_sharpe,
            "sharpe": s_sharpe,
        },
        "frontier_vols": np.asarray(frontier_vols),
        "frontier_rets": np.asarray(frontier_rets),
    }


def simulate_correlated_returns(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    num_days: int = 252,
    num_paths: int = 10000,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Simulate correlated asset returns using Cholesky factor L of annual Sigma:
        R_sim = (mu * dt) + Z @ L.T * sqrt(dt)

    Returns simulated daily returns of shape (num_paths, n_assets) and the
    Frobenius relative error between simulated annual covariance and target Sigma.
    """
    rng = np.random.default_rng(seed)
    n = len(mean_returns)
    dt = 1.0 / num_days

    L = cholesky_decomposition(cov_matrix)
    Z = rng.standard_normal(size=(num_paths, n))
    sim_daily_returns = (mean_returns * dt) + (Z @ L.T) * np.sqrt(dt)

    sim_annual_cov = np.cov(sim_daily_returns, rowvar=False) * num_days
    rel_frob_error = float(
        np.linalg.norm(sim_annual_cov - cov_matrix, ord="fro")
        / np.linalg.norm(cov_matrix, ord="fro")
    )
    return sim_daily_returns, rel_frob_error
