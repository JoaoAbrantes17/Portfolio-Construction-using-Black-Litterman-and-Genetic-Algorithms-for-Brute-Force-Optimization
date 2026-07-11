"""Backtest performance metrics, including the Deflated Sharpe Ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def annualized_return(returns: pd.Series, periods_per_year: int) -> float:
    total = float((1 + returns).prod())
    years = len(returns) / periods_per_year
    return total ** (1 / years) - 1 if years > 0 else np.nan


def annualized_vol(returns: pd.Series, periods_per_year: int) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, rf: pd.Series | float, periods_per_year: int) -> float:
    ex = returns - (rf if np.isscalar(rf) else rf.reindex(returns.index).fillna(0.0))
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else np.nan


def sortino_ratio(returns: pd.Series, rf: pd.Series | float, periods_per_year: int) -> float:
    ex = returns - (rf if np.isscalar(rf) else rf.reindex(returns.index).fillna(0.0))
    downside = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    return float(ex.mean() / downside * np.sqrt(periods_per_year)) if downside > 0 else np.nan


def max_drawdown(value: pd.Series) -> float:
    peak = value.cummax()
    return float((1.0 - value / peak).max())


def calmar_ratio(returns: pd.Series, value: pd.Series, periods_per_year: int) -> float:
    mdd = max_drawdown(value)
    return annualized_return(returns, periods_per_year) / mdd if mdd > 0 else np.nan


def hist_var(returns: pd.Series, alpha: float = 0.05) -> float:
    return float(-np.quantile(returns, alpha, method="higher"))


def hist_cvar(returns: pd.Series, alpha: float = 0.05) -> float:
    q = np.quantile(returns, alpha, method="higher")
    tail = returns[returns <= q]
    return float(-tail.mean()) if len(tail) else np.nan


def information_ratio(
    returns: pd.Series, benchmark: pd.Series, periods_per_year: int
) -> float:
    active = (returns - benchmark.reindex(returns.index)).dropna()
    te = active.std(ddof=1)
    return float(active.mean() / te * np.sqrt(periods_per_year)) if te > 0 else np.nan


def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """PSR: P(true SR > sr_benchmark) given skew/kurtosis (Bailey & Lopez de Prado)."""
    t = len(returns)
    sr = float(returns.mean() / returns.std(ddof=1))  # per-period SR
    skew = float(returns.skew())
    kurt = float(returns.kurtosis()) + 3.0  # pandas gives excess kurtosis
    denom = np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2, 1e-12))
    z = (sr - sr_benchmark) * np.sqrt(t - 1) / denom
    return float(norm.cdf(z))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int = 1) -> float:
    """DSR: PSR against the expected max Sharpe of ``n_trials`` unskilled tries.

    The haircut for having searched over many strategies/backtests. n_trials=1
    reduces to PSR against 0.
    """
    t = len(returns)
    srs = float(returns.mean() / returns.std(ddof=1))
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(returns, 0.0)
    # variance of SR estimator under H0, per period
    var_sr = (1.0 - float(returns.skew()) * srs + (float(returns.kurtosis()) + 2.0) / 4.0 * srs**2) / (t - 1)
    var_sr = max(var_sr, 1e-16)
    e_max = np.sqrt(var_sr) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))
    )
    return probabilistic_sharpe_ratio(returns, e_max)


def compute_metrics(result, benchmark_returns=None, periods_per_year: int = 52) -> pd.Series:
    r, v = result.returns, result.value
    out = {
        "CAGR": annualized_return(r, periods_per_year),
        "Ann. Vol": annualized_vol(r, periods_per_year),
        "Sharpe": sharpe_ratio(r, result.rf, periods_per_year),
        "Sortino": sortino_ratio(r, result.rf, periods_per_year),
        "Max Drawdown": max_drawdown(v),
        "Calmar": calmar_ratio(r, v, periods_per_year),
        "VaR 95 (per period)": hist_var(r, 0.05),
        "CVaR 95 (per period)": hist_cvar(r, 0.05),
        "Avg Turnover": float(result.turnover.mean()) if len(result.turnover) else 0.0,
        "Total Cost Drag": float(result.costs.sum()),
        "PSR": probabilistic_sharpe_ratio(r),
    }
    if benchmark_returns is not None:
        out["Information Ratio"] = information_ratio(r, benchmark_returns, periods_per_year)
    return pd.Series(out, name=result.name)


def summary(results, benchmark_returns=None, periods_per_year: int = 52) -> pd.DataFrame:
    """Comparison table across BacktestResults (dict name->result or list)."""
    items = results.values() if isinstance(results, dict) else results
    return pd.DataFrame(
        [compute_metrics(r, benchmark_returns, periods_per_year) for r in items]
    )
