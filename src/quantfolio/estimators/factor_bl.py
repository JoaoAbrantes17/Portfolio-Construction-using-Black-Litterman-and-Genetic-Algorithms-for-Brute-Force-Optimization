"""Black-Litterman with views expressed on FACTORS instead of assets.

The BL machinery runs in factor space — prior = the factor model's premia
(mu_f, Sigma_f), views = (P_f, Q_f) over factors — and the posterior factor
moments are mapped back to assets through the factor model:

    mu_assets    = alpha + B mu_f_post
    sigma_assets = B Sigma_f_post B' + D

This is the natural way to say "value will outperform momentum by 2%" without
inventing asset-level pick matrices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .black_litterman import BlackLitterman
from .factor_model import FactorModel


class FactorBlackLitterman:
    def __init__(
        self,
        factor_model: FactorModel,
        views_p,
        views_q,
        tau: float = 0.05,
        prior_factor_mean=None,
        omega="proportional",
        view_confidence=None,
    ):
        self.factor_model = factor_model
        prior = (
            factor_model.factor_mean.to_numpy()
            if prior_factor_mean is None
            else np.asarray(prior_factor_mean, dtype=float).ravel()
        )
        self.bl = BlackLitterman(
            sigma=factor_model.factor_cov,
            views_p=views_p,
            views_q=views_q,
            tau=tau,
            pi=prior,
            omega=omega,
            view_confidence=view_confidence,
        )
        self.posterior_model = factor_model.with_factor_moments(
            factor_mean=self.bl.mu_bl,
            factor_cov=self.bl.sigma_bl,
        )

    @property
    def posterior_factor_mean(self) -> pd.Series:
        return pd.Series(self.bl.mu_bl, index=self.factor_model.factor_cov.index)

    @property
    def posterior_factor_cov(self) -> pd.DataFrame:
        idx = self.factor_model.factor_cov.index
        return pd.DataFrame(self.bl.sigma_bl, index=idx, columns=idx)

    @property
    def posterior_mean(self) -> pd.Series:
        """Asset-space posterior mean."""
        return self.posterior_model.mu

    @property
    def posterior_cov(self) -> pd.DataFrame:
        """Asset-space posterior covariance."""
        return self.posterior_model.sigma
