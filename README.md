# quantfolio — Portfolio Construction with Black-Litterman, Entropy Pooling & Multi-Objective Optimization

A from-scratch portfolio optimization library (no dependency on riskfolio-lib / PyPortfolioOpt /
skfolio at runtime — they are used only in the test suite to verify numerical parity).

> **Status: under active construction.** See `notebooks/` for the original research notebook this
> library grew out of. Full documentation lands with the demo notebook.

## What it covers

- **Estimation**: historical / EWMA / James-Stein means; sample / Ledoit-Wolf / EWMA / RMT-denoised covariances
- **Views engines**: Black-Litterman (asset space), factor Black-Litterman, Meucci Entropy Pooling
- **Factor models**: fitted from factor returns (Ken French loader included) *or* fully user-supplied
  (loadings + factor VCV + idiosyncratic VCV)
- **Risk measures (pluggable)**: variance, MAD, semideviation, worst case, VaR, CVaR, EVaR, max drawdown,
  CDaR — every measure composable with a benchmark to get TEV, CTEV, relative drawdown, …
- **Optimizers**: CVXPY (SOCP/LP/exp-cone) for convex goals incl. max-Sharpe / max-IR via fractional
  programming; pymoo GA/NSGA-II/III for non-convex goals and 3+-objective Pareto fronts
- **Allocation presets**: long-only, long-short, dollar-neutral, market-neutral, smart-beta
- **Constraints**: hard *and* soft (penalty) — bounds, groups, leverage, factor-exposure bands,
  beta-neutrality, turnover, any-risk-measure caps
- **Backtesting**: walk-forward, point-in-time (universe entry as data becomes available), weight drift,
  transaction costs, full metrics incl. Deflated Sharpe Ratio

## Install (dev)

```bash
pip install -e ".[dev]"
pytest
```
