"""Meucci's Entropy Pooling / Fully Flexible Views.

Views are (in)equality constraints on moments of the POSTERIOR scenario
probabilities p over historical scenarios X. The posterior minimizes relative
entropy to the prior p0:

    min_p  sum_i p_i ln(p_i / p0_i)
    s.t.   A p  = b   (equality views)
           G p <= h   (inequality views)
           p >= 0, sum(p) = 1

Every view compiles to a LINEAR constraint on p, so the problem is convex.
The posterior p feeds the rest of the library: probability-weighted moments
(``historical_mean(X, p)`` / ``sample_cov(X, p)``) and probability-weighted risk
measures — no other component needs to know views exist.

Two solvers:
- ``solver='primal'``: cvxpy exponential-cone (handles everything).
- ``solver='dual'``: Meucci's analytical dual via scipy — posterior has the
  exponential-family form p ∝ p0 exp(A'lam + G'nu), nu <= 0; much faster for
  large T.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class EntropyPooling:
    def __init__(self, scenarios: pd.DataFrame, prior=None):
        self.scenarios = scenarios
        self.x = scenarios.to_numpy(dtype=float)
        t = len(self.x)
        self.p0 = np.full(t, 1.0 / t) if prior is None else np.asarray(prior, float) / np.sum(prior)
        self._rows_eq: list[tuple[np.ndarray, float]] = []
        self._rows_ineq: list[tuple[np.ndarray, float]] = []  # g'p <= h

    # ------------------------------------------------------------------ views
    def _col(self, asset) -> np.ndarray:
        if isinstance(asset, str):
            return self.scenarios[asset].to_numpy(dtype=float)
        arr = np.asarray(asset, dtype=float)
        return self.x @ arr if arr.ndim == 1 and len(arr) == self.x.shape[1] else arr

    def _add(self, row: np.ndarray, value: float, sense: str):
        if sense == "==":
            self._rows_eq.append((row, value))
        elif sense == "<=":
            self._rows_ineq.append((row, value))
        elif sense == ">=":
            self._rows_ineq.append((-row, -value))
        else:
            raise ValueError("sense must be '==', '<=' or '>='")
        return self

    def view_mean(self, asset, value: float, sense: str = "=="):
        """E_p[x] ⋛ value. ``asset``: column name, weight vector, or scenario series."""
        return self._add(self._col(asset), float(value), sense)

    def view_relative_mean(self, asset_long, asset_short, value: float, sense: str = "=="):
        """E_p[x_long - x_short] ⋛ value."""
        return self._add(self._col(asset_long) - self._col(asset_short), float(value), sense)

    def view_vol(self, asset, value: float, mean_hint: float | None = None, sense: str = "=="):
        """Vol view via the second moment: E_p[x^2] = value^2 + m^2.

        ``m`` is the posterior mean if a mean view on the same series exists
        conceptually — pass it as ``mean_hint``; defaults to the prior mean
        (Meucci's standard linearization).
        """
        col = self._col(asset)
        m = float(self.p0 @ col) if mean_hint is None else float(mean_hint)
        return self._add(col**2, float(value) ** 2 + m**2, sense)

    def view_probability(self, asset, threshold: float, prob: float, sense: str = "=="):
        """P_p(x <= threshold) ⋛ prob — quantile/VaR-style view."""
        return self._add((self._col(asset) <= threshold).astype(float), float(prob), sense)

    def view_ranking(self, better, worse, margin: float = 0.0):
        """E_p[x_better] >= E_p[x_worse] + margin."""
        return self._add(self._col(worse) - self._col(better), -float(margin), "<=")

    # ----------------------------------------------------------------- solve
    def solve(self, confidence: float = 1.0, solver: str = "primal") -> np.ndarray:
        """Posterior probabilities; ``confidence`` c blends p_c = (1-c) p0 + c p*."""
        if not self._rows_eq and not self._rows_ineq:
            p_star = self.p0.copy()
        elif solver == "primal":
            p_star = self._solve_primal()
        elif solver == "dual":
            p_star = self._solve_dual()
        else:
            raise ValueError("solver must be 'primal' or 'dual'")
        c = float(confidence)
        if not 0.0 <= c <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        return (1.0 - c) * self.p0 + c * p_star

    def _matrices(self):
        a = np.array([r for r, _ in self._rows_eq]) if self._rows_eq else np.zeros((0, len(self.p0)))
        b = np.array([v for _, v in self._rows_eq])
        g = np.array([r for r, _ in self._rows_ineq]) if self._rows_ineq else np.zeros((0, len(self.p0)))
        h = np.array([v for _, v in self._rows_ineq])
        return a, b, g, h

    def _solve_primal(self) -> np.ndarray:
        import cvxpy as cp

        a, b, g, h = self._matrices()
        p = cp.Variable(len(self.p0), nonneg=True)
        cons = [cp.sum(p) == 1]
        if len(a):
            cons.append(a @ p == b)
        if len(g):
            cons.append(g @ p <= h)
        # sum kl_div(p, p0) = sum p log(p/p0) - p + p0 = relative entropy (sums cancel)
        objective = cp.Minimize(cp.sum(cp.kl_div(p, self.p0)))
        prob = cp.Problem(objective, cons)
        prob.solve(solver=cp.CLARABEL)
        if p.value is None:
            raise RuntimeError(f"Entropy pooling infeasible or solver failed: {prob.status}")
        out = np.maximum(np.asarray(p.value).ravel(), 0.0)
        return out / out.sum()

    def _solve_dual(self) -> np.ndarray:
        from scipy.optimize import minimize

        a, b, g, h = self._matrices()
        # stack: equality multipliers free, inequality multipliers >= 0 (for g'p <= h)
        f = np.vstack([a, g])
        v = np.concatenate([b, h])
        n_eq = len(b)

        def posterior(lam):
            logp = np.log(self.p0) - 1.0 - f.T @ lam
            logp -= logp.max()  # numerical stabilization
            p = np.exp(logp)
            return p / p.sum()

        def dual_obj(lam):
            # Lagrangian dual of min KL s.t. F p ⋛ v, sum p = 1 (normalization absorbed)
            logz = np.log(self.p0) - f.T @ lam
            m = logz.max()
            z = m + np.log(np.exp(logz - m).sum())
            grad = v - f @ posterior(lam)  # analytic gradient
            return z + lam @ v, grad

        bounds = [(None, None)] * n_eq + [(0.0, None)] * len(h)
        res = minimize(
            dual_obj,
            x0=np.zeros(len(v)),
            jac=True,
            bounds=bounds,
            method="L-BFGS-B",
            options={"ftol": 1e-16, "gtol": 1e-12, "maxiter": 1000},
        )
        if not res.success and np.linalg.norm(res.jac) > 1e-6:
            raise RuntimeError(f"Entropy pooling dual failed: {res.message}")
        return posterior(res.x)

    # -------------------------------------------------------------- posterior
    def posterior_moments(self, confidence: float = 1.0, solver: str = "primal"):
        """Convenience: (mu, sigma) under the posterior probabilities."""
        from .moments import historical_mean, sample_cov

        p = self.solve(confidence=confidence, solver=solver)
        return historical_mean(self.scenarios, p=p), sample_cov(self.scenarios, p=p)
