"""Mean and covariance estimators.

Every estimator accepts an optional vector of scenario probabilities ``p`` (rows of
``returns`` are scenarios). With ``p=None`` scenarios are equally weighted; passing an
Entropy Pooling posterior reweights all moments consistently with the views.

DataFrames in -> DataFrames/Series out (labels preserved); ndarrays pass through.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_array(returns) -> tuple[np.ndarray, object | None]:
    if isinstance(returns, pd.DataFrame):
        return returns.to_numpy(dtype=float), returns.columns
    return np.asarray(returns, dtype=float), None


def _probs(p, t: int) -> np.ndarray:
    if p is None:
        return np.full(t, 1.0 / t)
    p = np.asarray(p, dtype=float).ravel()
    if len(p) != t or np.any(p < 0):
        raise ValueError("p must be a nonnegative vector with one entry per scenario")
    return p / p.sum()


def _wrap_mean(mu: np.ndarray, cols):
    return pd.Series(mu, index=cols) if cols is not None else mu


def _wrap_cov(sigma: np.ndarray, cols):
    return pd.DataFrame(sigma, index=cols, columns=cols) if cols is not None else sigma


def historical_mean(returns, p=None):
    x, cols = _as_array(returns)
    return _wrap_mean(_probs(p, len(x)) @ x, cols)


def sample_cov(returns, p=None, ddof_correction: bool = True):
    """Probability-weighted sample covariance (unbiased for uniform p)."""
    x, cols = _as_array(returns)
    w = _probs(p, len(x))
    xc = x - w @ x
    sigma = (xc * w[:, None]).T @ xc
    if ddof_correction:
        sigma /= 1.0 - float(w @ w)  # reduces to T/(T-1) for uniform weights
    return _wrap_cov(sigma, cols)


def ewma_mean(returns, halflife: float = 26):
    x, cols = _as_array(returns)
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(len(x) - 1, -1, -1)
    w /= w.sum()
    return _wrap_mean(w @ x, cols)


def ewma_cov(returns, halflife: float = 26):
    """RiskMetrics-style exponentially weighted covariance."""
    x, cols = _as_array(returns)
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(len(x) - 1, -1, -1)
    w /= w.sum()
    xc = x - w @ x
    return _wrap_cov((xc * w[:, None]).T @ xc / (1.0 - float(w @ w)), cols)


def james_stein_mean(returns, p=None):
    """Jorion (1986) Bayes-Stein shrinkage of the sample mean toward the grand mean.

    mu_js = (1 - w) mu + w mu_bar 1,  with data-driven intensity
    w = (N + 2) / ((N + 2) + T (mu - mu_bar 1)' Sigma^-1 (mu - mu_bar 1)).
    """
    x, cols = _as_array(returns)
    t, n = x.shape
    mu = _probs(p, t) @ x
    sigma = sample_cov(x, p=p)
    grand = float(mu.mean())
    d = mu - grand
    dist = float(d @ np.linalg.solve(sigma, d))
    w = (n + 2.0) / ((n + 2.0) + t * dist) if dist > 0 else 1.0
    return _wrap_mean((1.0 - w) * mu + w * grand, cols)


def ledoit_wolf_cov(returns, target: str = "constant_correlation", p=None):
    """Ledoit-Wolf shrinkage covariance.

    ``target='constant_correlation'``: Ledoit & Wolf (2004), "Honey, I Shrunk the
    Sample Covariance Matrix" — shrinks toward the equal-correlation matrix.
    ``target='constant_variance'``: Ledoit & Wolf (2004 JMVA) — shrinks toward a
    scaled identity (what sklearn's ``LedoitWolf`` computes).

    Unlike the original notebook implementation, the input is never mutated.
    """
    x, cols = _as_array(returns)
    t, n = x.shape
    w = _probs(p, t)
    xc = x - w @ x
    s = (xc * w[:, None]).T @ xc  # MLE covariance (no ddof), as in the LW papers

    if target == "constant_variance":
        mu_tr = np.trace(s) / n
        f = mu_tr * np.eye(n)
        # phi-hat: sum of variances of the entries of S
        phi_mat = (xc**2 * w[:, None]).T @ (xc**2) - s**2
        phi = phi_mat.sum()
        gamma = np.linalg.norm(s - f, "fro") ** 2
        shrink = 0.0 if gamma == 0 else float(np.clip(phi / gamma / t, 0.0, 1.0))
    elif target == "constant_correlation":
        # Ledoit & Wolf (2003) MATLAB convention (as replicated by PyPortfolioOpt):
        # the target/shrinkage use the ddof-corrected S, moment estimators use 1/t.
        t_eff = 1.0 / float(w @ w)  # = t for uniform weights
        s_dd = s / (1.0 - float(w @ w))
        var = np.diag(s_dd).copy()
        std = np.sqrt(var)
        outer_std = np.outer(std, std)
        rbar = ((s_dd / outer_std).sum() - n) / (n * (n - 1))
        f = rbar * outer_std
        np.fill_diagonal(f, var)

        y = xc**2
        pi_mat = (y * w[:, None]).T @ y - 2.0 * s * s_dd + s_dd**2
        pi_hat = pi_mat.sum()

        term1 = ((xc**3) * w[:, None]).T @ xc
        term2 = np.diag(s)[:, None] * s_dd
        term3 = s * var[:, None]
        term4 = var[:, None] * s_dd
        theta_mat = term1 - term2 - term3 + term4
        np.fill_diagonal(theta_mat, 0.0)
        rho = np.diag(pi_mat).sum() + rbar * (np.outer(1.0 / std, std) * theta_mat).sum()

        gamma = np.linalg.norm(s_dd - f, "fro") ** 2
        kappa = (pi_hat - rho) / gamma if gamma > 0 else 0.0
        shrink = float(np.clip(kappa / t_eff, 0.0, 1.0))
        s = s_dd  # shrink around the ddof-corrected sample covariance
    else:
        raise ValueError("target must be 'constant_correlation' or 'constant_variance'")

    sigma = shrink * f + (1.0 - shrink) * s
    return _wrap_cov(sigma, cols)


def denoised_cov(returns, p=None, bandwidth: float = 0.01):
    """Random-matrix (Marchenko-Pastur) denoised covariance, de Prado's method.

    Eigenvalues of the correlation matrix below the MP upper edge
    lambda_+ = sigma^2 (1 + sqrt(N/T))^2 are noise; they are replaced by their
    average (constant residual eigenvalue method), preserving the trace.
    """
    x, cols = _as_array(returns)
    t, n = x.shape
    sigma = np.asarray(sample_cov(x, p=p))
    std = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(std, std)

    evals, evecs = np.linalg.eigh(corr)  # ascending
    q = t / n
    # fit sigma^2 (variance not explained by signal) crudely: assume 1 for correlation mtx
    lambda_plus = (1.0 + np.sqrt(1.0 / q)) ** 2
    noise = evals < lambda_plus
    if noise.any() and not noise.all():
        evals = evals.copy()
        evals[noise] = evals[noise].mean()
    corr_dn = (evecs * evals) @ evecs.T
    d = np.sqrt(np.diag(corr_dn))
    corr_dn = corr_dn / np.outer(d, d)
    return _wrap_cov(corr_dn * np.outer(std, std), cols)


def cov_to_corr(cov):
    sigma, cols = _as_array(cov) if isinstance(cov, pd.DataFrame) else (np.asarray(cov), None)
    std = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(std, std)
    return _wrap_cov(corr, cols)
