"""Shared fixtures.

All fixtures are OFFLINE: market data comes from the CSVs committed at the repo
root (downloaded once from Yahoo), synthetic data is seeded. No test hits the network.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    """Daily adjusted closes, 2010-2024, 16 ETFs; NaN before each fund's inception."""
    df = pd.read_csv(REPO_ROOT / "adj_close_yahooo_data.csv", index_col=0, parse_dates=True)
    return df


@pytest.fixture(scope="session")
def rf_percent() -> pd.Series:
    """Daily ^IRX quotes in percent (annualized 13-week T-bill discount yield)."""
    df = pd.read_csv(REPO_ROOT / "risk_free_yahooo_data.csv", index_col=0, parse_dates=True)
    return df["^IRX"]


@pytest.fixture(scope="session")
def weekly_returns(prices) -> pd.DataFrame:
    """Weekly compounded returns on the complete-history sub-universe (no NaNs)."""
    daily = prices.pct_change()
    weekly = (1 + daily).resample("W").prod() - 1
    # keep only assets with full history so covariance fixtures are well-defined
    full = weekly.loc[:, prices.notna().iloc[0]]
    return full.iloc[1:]  # drop the first (empty) resample bucket


@pytest.fixture(scope="session")
def small_returns(weekly_returns) -> pd.DataFrame:
    """Small, fast panel for optimizer tests: 5 assets, ~9 years of weeks."""
    cols = ["SPY", "TLT", "HYG", "IAU", "VNQ"]
    return weekly_returns[cols].iloc[-470:]


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)
