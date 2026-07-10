"""PortfolioContext: the single bundle of inputs every measure/constraint/engine reads.

Rows of ``x`` are scenarios (historical periods), weighted by probabilities ``p``
(uniform by default; an Entropy Pooling posterior otherwise). ``mu``/``sigma``
default to probability-weighted moments of ``x`` but can be overridden with any
estimator output (Ledoit-Wolf, Black-Litterman posterior, factor model, ...).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


@dataclass
class PortfolioContext:
    x: np.ndarray                                # T x N scenario returns
    mu: np.ndarray                               # N expected returns
    sigma: np.ndarray                            # N x N covariance
    p: np.ndarray                                # T scenario probabilities
    rf: float = 0.0                              # per-period risk-free rate
    assets: list[str] = field(default_factory=list)
    benchmark: np.ndarray | None = None          # T benchmark scenario returns
    w_benchmark: np.ndarray | None = None        # N benchmark weights
    w_prev: np.ndarray | None = None             # N current holdings (turnover)
    loadings: np.ndarray | None = None           # N x K factor exposures
    factor_names: list[str] | None = None
    betas: np.ndarray | None = None              # N market betas
    periods_per_year: int = 52

    @classmethod
    def from_returns(
        cls,
        returns: pd.DataFrame,
        mu=None,
        sigma=None,
        p=None,
        **kwargs,
    ) -> "PortfolioContext":
        from .estimators.moments import historical_mean, sample_cov

        x = returns.to_numpy(dtype=float)
        t = len(x)
        probs = np.full(t, 1.0 / t) if p is None else np.asarray(p, float) / np.sum(p)
        mu_arr = np.asarray(
            historical_mean(x, p=probs) if mu is None else mu, dtype=float
        ).ravel()
        sigma_arr = np.asarray(sample_cov(x, p=probs) if sigma is None else sigma, dtype=float)

        for key in ("benchmark", "w_benchmark", "w_prev", "loadings", "betas"):
            if kwargs.get(key) is not None:
                kwargs[key] = np.asarray(kwargs[key], dtype=float)
        if kwargs.get("benchmark") is None and isinstance(kwargs.get("w_benchmark"), np.ndarray):
            kwargs["benchmark"] = x @ kwargs["w_benchmark"]

        return cls(
            x=x,
            mu=mu_arr,
            sigma=sigma_arr,
            p=probs,
            assets=list(returns.columns),
            **kwargs,
        )

    @property
    def n_assets(self) -> int:
        return self.x.shape[1]

    @property
    def n_scenarios(self) -> int:
        return self.x.shape[0]

    @property
    def x_centered(self) -> np.ndarray:
        """Scenarios centered by their probability-weighted mean (linear in w)."""
        return self.x - self.p @ self.x

    def replace(self, **changes) -> "PortfolioContext":
        return replace(self, **changes)

    def series(self, name: str) -> pd.Series:
        i = self.assets.index(name)
        return pd.Series(self.x[:, i], name=name)
