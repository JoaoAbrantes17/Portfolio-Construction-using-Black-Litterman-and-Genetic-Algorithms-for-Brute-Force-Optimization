"""Black-Litterman posterior moments (asset space).

Conventions (used consistently across the library):
- investor utility  U(w) = mu'w - (delta/2) w' Sigma w
- equilibrium (implied) returns  pi = delta Sigma w_eq
- posterior mean      mu_bl = pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P pi)
- posterior covariance Sigma_bl = Sigma + M,
  M = tau Sigma - tau Sigma P' (P tau Sigma P' + Omega)^-1 P tau Sigma

All solves use ``np.linalg.solve`` — no explicit matrix inversion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def market_implied_risk_aversion(market_returns: pd.Series, rf: float = 0.0, frequency: int = 52) -> float:
    """delta = (E[r_mkt] - rf) / Var[r_mkt], annualized from periodic returns."""
    mean = market_returns.mean() * frequency
    var = market_returns.var() * frequency
    return float((mean - rf) / var)


def market_implied_prior(sigma, w_eq, delta: float):
    """Equilibrium excess returns pi = delta Sigma w_eq."""
    s = np.asarray(sigma, dtype=float)
    w = np.asarray(w_eq, dtype=float).ravel()
    pi = delta * s @ w
    if isinstance(sigma, pd.DataFrame):
        return pd.Series(pi, index=sigma.index)
    return pi


class BlackLitterman:
    """Posterior moments from an equilibrium prior and investor views.

    Parameters
    ----------
    sigma : (N,N) asset covariance (DataFrame or array).
    views_p : (K,N) pick matrix P.
    views_q : (K,) view returns Q.
    tau : prior uncertainty scale (typically 0.01-0.1).
    delta : risk aversion used to imply the prior (ignored if ``pi`` given).
    w_equilibrium : equilibrium weights (market-cap). Equal weights if omitted and
        ``pi`` not given.
    pi : directly supplied prior mean (overrides delta/w_equilibrium).
    omega : 'proportional' -> diag(tau P Sigma P'); 'idzorek' -> requires
        ``view_confidence`` in (0,1] per view; or a user (K,K) matrix.
    view_confidence : per-view confidence for Idzorek's method.
    """

    def __init__(
        self,
        sigma,
        views_p,
        views_q,
        tau: float = 0.05,
        delta: float = 2.5,
        w_equilibrium=None,
        pi=None,
        omega="proportional",
        view_confidence=None,
    ):
        self._labels = list(sigma.index) if isinstance(sigma, pd.DataFrame) else None
        self.sigma = np.asarray(sigma, dtype=float)
        self.p = np.atleast_2d(np.asarray(views_p, dtype=float))
        self.q = np.asarray(views_q, dtype=float).ravel()
        self.tau = float(tau)
        self.delta = float(delta)
        n = self.sigma.shape[0]
        k = self.p.shape[0]
        if self.p.shape[1] != n or len(self.q) != k:
            raise ValueError("views_p must be (K,N) and views_q length K")

        if pi is not None:
            self.pi = np.asarray(pi, dtype=float).ravel()
            self.w_equilibrium = np.asarray(w_equilibrium, dtype=float).ravel() if w_equilibrium is not None else None
        else:
            w_eq = (
                np.full(n, 1.0 / n)
                if w_equilibrium is None
                else np.asarray(w_equilibrium, dtype=float).ravel()
            )
            self.w_equilibrium = w_eq
            self.pi = self.delta * self.sigma @ w_eq

        self.omega = self._build_omega(omega, view_confidence)
        self.mu_bl, self._m = self._posterior()
        self.sigma_bl = self.sigma + self._m

    # ------------------------------------------------------------------ omega
    def _build_omega(self, omega, view_confidence) -> np.ndarray:
        ts_p = self.tau * self.p @ self.sigma @ self.p.T
        if isinstance(omega, str) and omega == "proportional":
            return np.diag(np.diag(ts_p))
        if isinstance(omega, str) and omega == "idzorek":
            if view_confidence is None:
                raise ValueError("idzorek omega requires view_confidence per view")
            c = np.asarray(view_confidence, dtype=float).ravel()
            if np.any(c <= 0) or np.any(c > 1):
                raise ValueError("view confidences must be in (0, 1]")
            # Idzorek (2005) closed form: omega_k = tau p_k' Sigma p_k (1-c)/c
            return np.diag(np.diag(ts_p) * (1.0 - c) / c)
        return np.atleast_2d(np.asarray(omega, dtype=float))

    # -------------------------------------------------------------- posterior
    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        ts = self.tau * self.sigma
        a = self.p @ ts @ self.p.T + self.omega            # (K,K)
        rhs_mean = self.q - self.p @ self.pi               # (K,)
        gain = np.linalg.solve(a, np.column_stack([rhs_mean, self.p @ ts]))
        mu = self.pi + ts @ self.p.T @ gain[:, 0]
        m = ts - ts @ self.p.T @ gain[:, 1:]
        return mu, 0.5 * (m + m.T)  # symmetrize against numerical drift

    # ------------------------------------------------------------- accessors
    @property
    def posterior_mean(self):
        return pd.Series(self.mu_bl, index=self._labels) if self._labels else self.mu_bl

    @property
    def posterior_cov(self):
        if self._labels:
            return pd.DataFrame(self.sigma_bl, index=self._labels, columns=self._labels)
        return self.sigma_bl

    @property
    def equilibrium_returns(self):
        return pd.Series(self.pi, index=self._labels) if self._labels else self.pi

    def unconstrained_weights(self):
        """w* = (delta Sigma_bl)^-1 mu_bl — the classic BL 'tilt' diagnostic."""
        w = np.linalg.solve(self.delta * self.sigma_bl, self.mu_bl)
        return pd.Series(w, index=self._labels) if self._labels else w
