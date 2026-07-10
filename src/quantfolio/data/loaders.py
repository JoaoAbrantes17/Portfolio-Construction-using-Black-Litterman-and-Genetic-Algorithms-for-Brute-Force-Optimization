"""Market data loading and return construction.

Design rules:
- Everything is cache-first: a committed/downloaded CSV can always stand in for the
  network, so research and tests are reproducible offline.
- Rates are handled point-in-time: the risk-free rate applied over a period is the
  one *quoted at the start* of the period (no look-ahead).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"D": 252, "W": 52, "M": 12, "ME": 12}


def load_prices_csv(path: str | Path) -> pd.DataFrame:
    """Load a Date-indexed price CSV (as committed at the repo root)."""
    return pd.read_csv(path, index_col=0, parse_dates=True).apply(pd.to_numeric, errors="coerce")


def download_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_path: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Adjusted close prices from Yahoo, cached to ``cache_path``.

    If the cache exists and ``refresh`` is False, no network call is made.
    Handles modern yfinance (auto_adjust default, MultiIndex columns).
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and not refresh:
            return load_prices_csv(cache_path)

    import yfinance as yf  # local import: keep offline paths import-free

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.reindex(columns=tickers)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache_path)
    return prices


def to_returns(prices: pd.DataFrame, frequency: str = "W") -> pd.DataFrame:
    """Compounded periodic returns from daily prices.

    Per-asset inception is preserved: an asset's returns are NaN until it has two
    daily observations, and resample buckets with no data stay NaN instead of
    silently becoming zero. This keeps point-in-time universes honest (no dropping
    of early history just because one asset lists late).
    """
    daily = prices.pct_change()
    if frequency in ("D", None):
        return daily.iloc[1:]
    compounded = (1 + daily).resample(frequency).prod(min_count=1) - 1
    return compounded.iloc[1:] if compounded.iloc[0].isna().all() else compounded


def periodic_risk_free(
    annual_rate_percent: pd.Series,
    frequency: str = "W",
    shift: bool = True,
) -> pd.Series:
    """Convert an annualized percent rate quote (e.g. ^IRX) to a per-period rate.

    The correct conversion is ``(1 + rate/100) ** (1/periods) - 1`` — the percent
    division happens *before* compounding. (The original notebook compounded the raw
    percent quote and divided afterwards, understating the rate ~2.7x at 5% levels.)

    With ``shift=True`` the rate is lagged one period so the rate applied over
    period t is the one quoted at the *start* of t (point-in-time correct).
    """
    periods = PERIODS_PER_YEAR[frequency]
    per_period = (1.0 + annual_rate_percent / 100.0) ** (1.0 / periods) - 1.0
    resampled = per_period.resample(frequency).last() if frequency != "D" else per_period
    return resampled.shift(1) if shift else resampled


def excess_returns(returns: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Subtract the aligned per-period risk-free rate; keeps rows where rf is known."""
    aligned = rf.reindex(returns.index)
    out = returns.subtract(aligned, axis=0)
    return out.loc[aligned.notna()]


def annualize_mean(mean_periodic: pd.Series | np.ndarray, frequency: str = "W"):
    return mean_periodic * PERIODS_PER_YEAR[frequency]


def annualize_cov(cov_periodic, frequency: str = "W"):
    return cov_periodic * PERIODS_PER_YEAR[frequency]
