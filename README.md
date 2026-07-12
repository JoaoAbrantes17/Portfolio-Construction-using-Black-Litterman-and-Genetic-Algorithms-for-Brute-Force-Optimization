# quantfolio — Portfolio Construction with Black-Litterman, Entropy Pooling & Multi-Objective Optimization

A **from-scratch** portfolio optimization library. No runtime dependency on riskfolio-lib /
PyPortfolioOpt / skfolio — those libraries appear only in the test suite, where quantfolio's
outputs are verified against them numerically (weights, posteriors and risk values to tight
tolerances), alongside closed-form checks.

**Start here:** [`notebooks/demo.ipynb`](notebooks/demo.ipynb) — an executed end-to-end tour
(data → estimation → views → optimization → frontiers → walk-forward backtest), fully offline
from the CSVs committed in this repo.

## Feature map

| Layer | What's inside |
|---|---|
| **Data** (`quantfolio.data`) | yfinance prices with CSV cache; point-in-time risk-free conversion (`^IRX` percent handled correctly, rate lagged one period); Ken French FF3/FF5/momentum downloader (plain HTTP, cached) |
| **Estimation** (`quantfolio.estimators`) | Means: historical, EWMA, Jorion/James-Stein. Covariances: sample, Ledoit-Wolf (constant-correlation & constant-variance targets), EWMA, Marchenko-Pastur denoised. All probability-weighted |
| **Views engines** | `BlackLitterman` (asset space; market-implied prior, proportional/Idzorek/custom Ω), `FactorBlackLitterman` (views on factors, mapped to assets), `EntropyPooling` (Meucci FFV: mean / vol / quantile / ranking views on scenario probabilities; cvxpy primal + analytic dual) |
| **Factor models** | `FactorModel.fit` (time-series OLS) **or** `FactorModel.from_components(loadings, factor_cov, idio_cov, ...)` — bring your own factor VCV/exposures/idio VCV, nothing re-estimated |
| **Risk measures** (`quantfolio.risk`) | variance, volatility, MAD, semi-deviation, worst realization, VaR, CVaR, EVaR, max drawdown, CDaR — plus `Relative(...)` which turns ANY measure into its benchmark-relative version (volatility→TEV, cvar→**CTEV**) |
| **Constraints** (`quantfolio.constraints`) | bounds, budget, gross leverage, groups, factor-exposure bands, beta exposure/neutrality, turnover, any-measure caps, cardinality — each usable **hard or soft** (`Soft(gamma, "l1"/"l2")` penalty) |
| **Convex engine** (`optimize.ConvexOptimizer`) | CVXPY (SOCP/LP/exp-cone): min-risk, max-return, utility, target-return, target-risk over any convex measure; **exact** max-Sharpe / max-IR / CVaR-ratio via the Charnes-Cooper fractional transform with homogenized constraints |
| **Evolutionary engine** (`optimize.NonConvexOptimizer`) | pymoo GA with an exact budget-repair operator; historical VaR, cardinality, arbitrary callables; same measure/constraint plugins |
| **Pareto** (`optimize.Frontier`) | exact epsilon-constraint frontiers (return vs any convex measure) + NSGA-II/III fronts over any 2..k objectives; knee-point & best-ratio selectors; 2D/3D/parallel-coordinate plots |
| **Presets** (`optimize.presets`) | `long_only`, `long_short` (130/30-style), `dollar_neutral`, `market_neutral`, `smart_beta` (tilt bands + optional TE cap) |
| **Backtesting** (`quantfolio.backtest`) | `WalkForward`: point-in-time universe entry (late listings join when data exists), no look-ahead by construction, weight drift between rebalances, cash at rf, linear costs on turnover. Metrics incl. Sortino, Calmar, IR, **Probabilistic & Deflated Sharpe Ratio** |

## Quickstart

```python
import numpy as np
from quantfolio.context import PortfolioContext
from quantfolio.optimize import ConvexOptimizer, Frontier
from quantfolio.optimize.presets import long_only, market_neutral
from quantfolio.constraints import MeasureBound

ctx = PortfolioContext.from_returns(weekly_returns)          # a pandas DataFrame

# max Sharpe with a CVaR cap (both exact convex programs)
res = ConvexOptimizer(ctx, long_only() + [MeasureBound("cvar", cap=0.03, alpha=0.05)]).max_sharpe()

# exact return-vs-CVaR frontier + a 3-objective NSGA-III front
front = Frontier(ctx, long_only()).efficient("cvar", n_points=30, alpha=0.05)
front3 = Frontier(ctx, long_only()).pareto(["return", "volatility", "cvar"])
w_knee = front3.solution(front3.knee())
```

### Add your own goal or constraint (the plugin contract)

```python
from quantfolio.risk import RiskMeasure, register_measure
import cvxpy as cp, numpy as np

@register_measure
class MeanExcessLoss(RiskMeasure):
    name = "mean_excess_loss"
    def value(self, w, ctx):                                  # numpy: NC engine, reports, backtests
        r = ctx.x_centered @ np.asarray(w, float)
        return float(ctx.p @ np.maximum(-r, 0.0))
    def cvx(self, w, ctx):                                    # epigraph: convex engine
        return ctx.p @ cp.pos(-(ctx.x_centered @ w)), []

ConvexOptimizer(ctx, long_only()).max_ratio("mean_excess_loss")   # ...and it's everywhere
```

Both engines, ratio objectives, `MeasureBound` caps, frontiers and backtests resolve measures by
registry name — one small class is the entire integration surface. Constraints work the same way
(implement `residuals_cvx` / `residuals_np`).

### Views

```python
from quantfolio.estimators import BlackLitterman, EntropyPooling, FactorModel, FactorBlackLitterman

bl  = BlackLitterman(sigma, P, Q, tau=0.05, delta=2.5, w_equilibrium=w_mkt)   # pi = delta.Sigma.w
fm  = FactorModel.from_components(loadings=B, factor_cov=Sf, idio_cov=D)      # bring your own
fbl = FactorBlackLitterman(fm, P_factors, Q_factors)                          # views ON factors
p   = EntropyPooling(returns).view_mean("SPY", 0.002).view_ranking("TLT", "HYG").solve()
ctx = PortfolioContext.from_returns(returns, p=p)   # EP posterior reweights every measure
```

## Install & test

```bash
pip install -e ".[dev]"
python -m pytest          # 100+ tests: parity vs riskfolio-lib/PyPortfolioOpt, closed forms,
                          # no-look-ahead backtest checks, plugin-contract tests
ruff check src tests
```

## Repository layout

```
src/quantfolio/           the library (see feature map above)
tests/                    offline test suite (fixtures from the committed CSVs)
notebooks/demo.ipynb      executed end-to-end walkthrough
PC JOAO ABRANTES CODE.ipynb   the original research notebook this library grew out of
adj_close_yahooo_data.csv / risk_free_yahooo_data.csv   committed data cache
```

The original notebook is kept untouched for reference. Known issues found in its review
(risk-free conversion, `np.corrcoef` on a covariance matrix, unenforced budget in the GA,
in-place covariance mutation, silent sample truncation to the youngest ETF) are all fixed in
the library and covered by tests.
