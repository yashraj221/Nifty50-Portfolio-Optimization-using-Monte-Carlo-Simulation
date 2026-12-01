# Nifty50 Portfolio Optimization (Monte Carlo & Analytical Markowitz)

## Overview
This project finds optimal portfolio allocations across 10 large-cap Nifty50 stocks from January 2022 to April 2026. Originally built as a 10,000-portfolio Monte Carlo search, it now compares random sampling directly against exact mathematical optimization:

1. **Monte Carlo Simulation**: 10,000 random long-only portfolios evaluated for return, volatility, and Sharpe ratio.
2. **Closed-Form Analytical Frontier (Lagrange Multipliers + Cholesky)**: Exact unconstrained minimum-variance portfolio and two-fund Markowitz hyperbola, solved via a custom Cholesky factorization ($\Sigma = LL^T$) and triangular substitution rather than explicit matrix inversion.
3. **Constrained Long-Only Optimization (SLSQP)**: Exact no-short-selling efficient frontier ($w_i \ge 0$, $\sum w_i = 1$).
4. **Correlated Return Simulation**: Synthetic daily return paths generated using the Cholesky factor $L$ to verify empirical covariance recovery.

## Data Source
- Source: `yfinance` (auto-adjusted daily closing prices)
- Stocks: `RELIANCE`, `TCS`, `INFY`, `HDFCBANK`, `BAJFINANCE`, `MARUTI`, `ICICIBANK`, `M&M`, `SUNPHARMA`, `LT`
- Period: January 1, 2022 to April 1, 2026 (annualized assuming 252 trading days)
- Risk-free rate: 5.25%

## Files in This Repo
- `portfolio.py`: Downloads aligned price series, runs all optimization methods, validates the Cholesky covariance simulation, and saves the plots.
- `cholesky_solver.py`: From-scratch implementation of Cholesky decomposition ($A = LL^T$) and forward/backward substitution to solve $LL^T x = b$.
- `analytical_markowitz.py`: Closed-form GMVP, unconstrained tangency portfolio, two-fund frontier hyperbola, SLSQP long-only solver, and Cholesky path validator.
- `requirements.txt`: Required Python packages.

## Mathematical Notes

**Global Minimum-Variance Portfolio (GMVP)**  
Minimizing portfolio variance $\frac{1}{2}\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}$ subject to $\mathbf{w}^T \mathbf{1} = 1$ via Lagrange multipliers gives:

$$\mathbf{w}^* = \frac{\boldsymbol{\Sigma}^{-1}\mathbf{1}}{\mathbf{1}^T \boldsymbol{\Sigma}^{-1}\mathbf{1}}$$

Instead of calling `np.linalg.inv`, we factor $\boldsymbol{\Sigma} = L L^T$ in `cholesky_solver.py` and solve $L L^T \mathbf{z} = \mathbf{1}$ through forward and backward substitution.

**Analytical Efficient Frontier**  
For any target expected return $\mu_p$, with scalars $A = \mathbf{1}^T\boldsymbol{\Sigma}^{-1}\mathbf{1}$, $B = \mathbf{1}^T\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}$, and $C = \boldsymbol{\mu}^T\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}$, the exact unconstrained weights follow the two-fund separation formula:

$$\mathbf{w}^*(\mu_p) = \frac{(C - B\mu_p)\boldsymbol{\Sigma}^{-1}\mathbf{1} + (A\mu_p - B)\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}}{AC - B^2}$$

## Results (2022–2026)

| Method | Return | Volatility | Sharpe | Top Holdings |
| :--- | :---: | :---: | :---: | :--- |
| Monte Carlo Max Sharpe (10k) | 19.18% | 15.04% | 0.9263 | Sun Pharma (27.68%), M&M (24.34%), ICICI Bank (18.12%), Maruti (14.49%) |
| Exact Long-Only Max Sharpe (SLSQP) | 28.25% | 19.27% | 1.1932 | M&M (52.40%), Sun Pharma (43.29%), L&T (4.31%) |
| Monte Carlo Min Volatility (10k) | 10.75% | 13.29% | 0.4138 | Sun Pharma (26.40%), HDFC Bank (16.99%), TCS (15.06%), ICICI Bank (12.70%) |
| Exact Long-Only Min Vol (SLSQP) | 9.75% | 13.02% | 0.3455 | Sun Pharma (27.55%), TCS (19.66%), ICICI Bank (17.40%), HDFC Bank (13.93%) |
| Analytical GMVP (Unconstrained) | 8.72% | 12.96% | 0.2677 | Sun Pharma (28.25%), TCS (20.01%), ICICI Bank (19.10%), small short weights |

A few observations from the numbers:
- In 10-asset space, 10,000 uniform random portfolios rarely land near the sparse boundary where the true optimum sits. Exact SLSQP optimization raises the maximum long-only Sharpe ratio from 0.9263 to 1.1932.
- M&M (35.40% annualized return) and Sun Pharma (20.56% annualized return) drive the upper end of the efficient frontier, while Sun Pharma, TCS, and ICICI Bank carry most of the minimum-variance allocation due to lower covariance with the rest of the basket.
- Factoring the covariance matrix via Cholesky matches `np.linalg.cholesky` to machine precision, and 20,000 simulated daily return paths recover the empirical covariance matrix within a 1.29% relative Frobenius error.

## Visualizations

### Efficient Frontier
![Efficient Frontier](efficient_frontier.png)
Random Monte Carlo portfolios plotted against the exact long-only frontier (orange) and the analytical unconstrained Markowitz hyperbola (dashed black).

### Optimal Portfolio Weights
![Portfolio Weights](portfolio_weights.png)
Comparison of asset weights between Monte Carlo sampling, exact long-only SLSQP optimization, and the unconstrained analytical GMVP.

## Limitations
- Estimates depend entirely on historical sample means and covariances from 2022–2026, which are sensitive to estimation error (especially expected returns in unconstrained optimization).
- Transaction costs, taxes, slippage, and liquidity constraints are not modeled.

## How to Run
```bash
pip install -r requirements.txt
python portfolio.py
```

To generate and save the plots without opening GUI windows:
```bash
python portfolio.py --no-show
```

---- Yashraj Patil ----
