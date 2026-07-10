"""Linear factor model: r = alpha + B f + eps.

Two ways in, one interface out:

- :meth:`FactorModel.fit` — estimate loadings/moments from asset and factor returns
  by time-series OLS.
- :meth:`FactorModel.from_components` — plug in a *pre-computed* factor covariance,
  per-asset loadings, and idiosyncratic covariance directly (no estimation forced).

Both expose ``mu = alpha + B mu_f`` and ``sigma = B Sigma_f B' + D``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _labels(obj, fallback_prefix: str, n: int) -> list[str]:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        idx = obj.columns if isinstance(obj, pd.DataFrame) else obj.index
        return list(idx)
    return [f"{fallback_prefix}{i}" for i in range(n)]


@dataclass
class FactorModel:
    loadings: pd.DataFrame          # assets x factors (B)
    factor_cov: pd.DataFrame        # factors x factors (Sigma_f)
    idio_cov: pd.DataFrame          # assets x assets, typically diagonal (D)
    factor_mean: pd.Series          # factors (mu_f)
    alpha: pd.Series                # assets
    residuals: pd.DataFrame | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_components(
        cls,
        loadings,
        factor_cov,
        idio_cov,
        factor_mean=None,
        alpha=None,
    ) -> "FactorModel":
        """Build a factor model from user-supplied components.

        ``idio_cov`` may be a full matrix, a variance vector (interpreted as a
        diagonal), or a scalar. ``factor_mean``/``alpha`` default to zero.
        """
        b = pd.DataFrame(loadings).copy()
        assets = list(b.index)
        factors = list(b.columns)
        n, k = b.shape

        sf = pd.DataFrame(np.asarray(factor_cov, dtype=float), index=factors, columns=factors)

        d = np.asarray(idio_cov, dtype=float)
        if d.ndim == 0:
            d = np.eye(n) * float(d)
        elif d.ndim == 1:
            if len(d) != n:
                raise ValueError("idio variance vector length must equal number of assets")
            d = np.diag(d)
        dd = pd.DataFrame(d, index=assets, columns=assets)

        mu_f = (
            pd.Series(0.0, index=factors)
            if factor_mean is None
            else pd.Series(np.asarray(factor_mean, dtype=float).ravel(), index=factors)
        )
        a = (
            pd.Series(0.0, index=assets)
            if alpha is None
            else pd.Series(np.asarray(alpha, dtype=float).ravel(), index=assets)
        )
        return cls(loadings=b, factor_cov=sf, idio_cov=dd, factor_mean=mu_f, alpha=a)

    @classmethod
    def fit(
        cls,
        asset_returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        fit_intercept: bool = True,
    ) -> "FactorModel":
        """Time-series OLS of each asset on the factors (common sample, aligned)."""
        joined = asset_returns.join(factor_returns, how="inner", lsuffix="", rsuffix="_f")
        y = joined[asset_returns.columns].to_numpy(dtype=float)
        f = joined[factor_returns.columns].to_numpy(dtype=float)
        t, k = f.shape

        x = np.hstack([np.ones((t, 1)), f]) if fit_intercept else f
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        if fit_intercept:
            alpha_v, b = coef[0], coef[1:].T  # b: assets x factors
        else:
            alpha_v, b = np.zeros(y.shape[1]), coef.T

        resid = y - x @ coef
        dof = max(t - x.shape[1], 1)
        idio_var = (resid**2).sum(axis=0) / dof

        assets = list(asset_returns.columns)
        factors = list(factor_returns.columns)
        model = cls.from_components(
            loadings=pd.DataFrame(b, index=assets, columns=factors),
            factor_cov=pd.DataFrame(
                np.cov(f, rowvar=False, ddof=1), index=factors, columns=factors
            ),
            idio_cov=idio_var,
            factor_mean=f.mean(axis=0),
            alpha=alpha_v,
        )
        model.residuals = pd.DataFrame(resid, index=joined.index, columns=assets)
        return model

    # ---------------------------------------------------------------- moments
    @property
    def assets(self) -> list[str]:
        return list(self.loadings.index)

    @property
    def mu(self) -> pd.Series:
        """Implied asset means: alpha + B mu_f."""
        return self.alpha + self.loadings.to_numpy() @ self.factor_mean.to_numpy()

    @property
    def sigma(self) -> pd.DataFrame:
        """Implied asset covariance: B Sigma_f B' + D."""
        b = self.loadings.to_numpy()
        s = b @ self.factor_cov.to_numpy() @ b.T + self.idio_cov.to_numpy()
        return pd.DataFrame(s, index=self.assets, columns=self.assets)

    def with_factor_moments(self, factor_mean=None, factor_cov=None) -> "FactorModel":
        """Return a copy with replaced factor moments (used by factor-space BL)."""
        return FactorModel(
            loadings=self.loadings,
            factor_cov=(
                pd.DataFrame(
                    np.asarray(factor_cov, dtype=float),
                    index=self.factor_cov.index,
                    columns=self.factor_cov.columns,
                )
                if factor_cov is not None
                else self.factor_cov
            ),
            idio_cov=self.idio_cov,
            factor_mean=(
                pd.Series(np.asarray(factor_mean, dtype=float).ravel(), index=self.factor_mean.index)
                if factor_mean is not None
                else self.factor_mean
            ),
            alpha=self.alpha,
            residuals=self.residuals,
        )
