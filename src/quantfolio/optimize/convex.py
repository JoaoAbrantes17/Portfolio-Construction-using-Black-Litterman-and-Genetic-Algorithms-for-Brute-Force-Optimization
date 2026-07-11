"""CVXPY engine: every convex goal over any registered convex risk measure.

Objectives
----------
- ``min_risk(measure)``                       min rho(w)
- ``max_return()``                            max mu'w
- ``max_utility(risk_aversion, measure)``     max mu'w - lambda * rho(w)
  (for measure='variance' the term is (lambda/2) w'Sigma w, matching the
  Black-Litterman convention pi = delta Sigma w)
- ``target_return(target, measure)``          min rho(w)  s.t. mu'w >= target
- ``target_risk(cap, measure)``               max mu'w    s.t. rho(w) <= cap
- ``max_ratio(measure)``                      max (mu'w - rf) / rho(w)
  via the Charnes-Cooper fractional transform — exact, not iterative. Works for
  ANY positively-homogeneous measure: volatility -> Sharpe, tracking error ->
  Information Ratio, cvar -> CVaR-ratio (STARR), Relative(cvar) -> IR on CTEV...

Soft constraints compile into the objective as penalties; hard constraints into
the feasible set. Ratio objectives homogenize constants exactly (scale = k).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..constraints import compile_cvx
from ..context import PortfolioContext
from ..risk import Relative, get_measure

_SOLVER_ORDER = ("CLARABEL", "SCS")


@dataclass
class OptimizationResult:
    weights: pd.Series
    objective: float
    status: str
    expected_return: float
    risk: float
    measure: str

    def __repr__(self):
        w = ", ".join(f"{a}: {v:.4f}" for a, v in self.weights.items())
        return (
            f"OptimizationResult({self.measure}, status={self.status}, "
            f"E[r]={self.expected_return:.4%}, risk={self.risk:.4%}, weights=[{w}])"
        )


class ConvexOptimizer:
    def __init__(self, ctx: PortfolioContext, constraints=()):
        self.ctx = ctx
        self.constraints = list(constraints)

    # ------------------------------------------------------------ internals
    def _solve(self, problem) -> str:
        import cvxpy as cp

        last_err = None
        for solver in _SOLVER_ORDER:
            try:
                problem.solve(solver=getattr(cp, solver))
                if problem.status in ("optimal", "optimal_inaccurate"):
                    return problem.status
            except (cp.SolverError, ValueError) as e:  # try the next solver
                last_err = e
        if last_err is not None and problem.status is None:
            raise RuntimeError(f"All solvers failed: {last_err}")
        return problem.status or "failed"

    def _finish(self, w_value, measure, status) -> OptimizationResult:
        w = np.asarray(w_value, dtype=float).ravel()
        exp_ret = float(self.ctx.mu @ w)
        risk = float(measure.value(w, self.ctx))
        return OptimizationResult(
            weights=pd.Series(w, index=self.ctx.assets or None),
            objective=risk,
            status=status,
            expected_return=exp_ret,
            risk=risk,
            measure=measure.label(),
        )

    def _fail(self, measure, status) -> OptimizationResult:
        nan = np.full(self.ctx.n_assets, np.nan)
        return OptimizationResult(
            weights=pd.Series(nan, index=self.ctx.assets or None),
            objective=np.nan,
            status=status,
            expected_return=np.nan,
            risk=np.nan,
            measure=measure.label(),
        )

    def _standard_problem(self, objective_expr_fn, measure, extra_cons=()):
        """Common path for all non-ratio objectives."""
        import cvxpy as cp

        ctx = self.ctx
        w = cp.Variable(ctx.n_assets)
        risk_expr, aux = measure.cvx(w, ctx) if measure is not None else (None, [])
        hard, penalty = compile_cvx(self.constraints, w, ctx, scale=1.0)
        obj = objective_expr_fn(w, risk_expr) + penalty
        problem = cp.Problem(cp.Minimize(obj), hard + aux + list(extra_cons(w) if callable(extra_cons) else extra_cons))
        status = self._solve(problem)
        if w.value is None:
            return self._fail(measure or get_measure("volatility"), status)
        return self._finish(w.value, measure or get_measure("volatility"), status)

    # ------------------------------------------------------------ objectives
    def min_risk(self, measure="variance", **params) -> OptimizationResult:
        m = get_measure(measure, **params)
        if not m.convex:
            raise ValueError(f"{m.label()} is non-convex; use NonConvexOptimizer")
        return self._standard_problem(lambda w, r: r, m)

    def max_return(self) -> OptimizationResult:
        # nominal-return maximization; risk reported as volatility for context
        m = get_measure("volatility")
        return self._standard_problem(lambda w, r: -(self.ctx.mu @ w), m)

    def max_utility(self, risk_aversion: float = 2.5, measure="variance", **params) -> OptimizationResult:
        m = get_measure(measure, **params)
        lam = float(risk_aversion)
        scale = 0.5 if m.name == "variance" else 1.0  # delta-convention for variance
        return self._standard_problem(lambda w, r: -(self.ctx.mu @ w) + lam * scale * r, m)

    def target_return(self, target: float, measure="variance", **params) -> OptimizationResult:
        m = get_measure(measure, **params)
        return self._standard_problem(
            lambda w, r: r, m, extra_cons=lambda w: [self.ctx.mu @ w >= float(target)]
        )

    def target_risk(self, cap: float, measure="volatility", **params) -> OptimizationResult:
        import cvxpy as cp

        ctx = self.ctx
        m = get_measure(measure, **params)
        w = cp.Variable(ctx.n_assets)
        risk_expr, aux = m.cvx(w, ctx)
        hard, penalty = compile_cvx(self.constraints, w, ctx, scale=1.0)
        problem = cp.Problem(
            cp.Minimize(-(ctx.mu @ w) + penalty), hard + aux + [risk_expr <= float(cap)]
        )
        status = self._solve(problem)
        if w.value is None:
            return self._fail(m, status)
        return self._finish(w.value, m, status)

    # -------------------------------------------------------------- ratios
    def max_ratio(self, measure="volatility", rf: float | None = None, **params) -> OptimizationResult:
        """max (numerator) / rho(w) via Charnes-Cooper: w = y/k, k > 0.

        Absolute measures:  numerator = mu'w - rf          (Sharpe-type)
        Relative measures:  numerator = mu'(w - w_bench)   (Information-Ratio-type)
        """
        import cvxpy as cp

        ctx = self.ctx
        m = get_measure(measure, **params)
        if not m.convex:
            raise ValueError(f"{m.label()} is non-convex; use NonConvexOptimizer")

        relative = isinstance(m, Relative)
        if not relative and not m.homogeneous:
            raise ValueError(
                f"{m.label()} is not positively homogeneous - ratio transform invalid "
                "(use volatility instead of variance)"
            )
        if relative and not m.inner.homogeneous:
            raise ValueError(f"relative inner measure {m.inner.label()} must be homogeneous")

        y = cp.Variable(ctx.n_assets)
        k = cp.Variable(nonneg=True)

        if relative:
            if ctx.w_benchmark is None:
                raise ValueError("relative ratio (IR) needs ctx.w_benchmark")
            w_expr = y + ctx.w_benchmark * k     # y is the scaled ACTIVE portfolio
            numerator = ctx.mu @ y
            risk_expr, aux = m.inner.cvx(y, ctx)
        else:
            w_expr = y
            r0 = ctx.rf if rf is None else float(rf)
            numerator = ctx.mu @ y - r0 * k
            risk_expr, aux = m.cvx(y, ctx)

        hard, penalty = compile_cvx(self.constraints, w_expr, ctx, scale=k)
        if not isinstance(penalty, (int, float)):
            raise ValueError(
                "soft constraints are not supported inside ratio objectives "
                "(the penalty is not scale-invariant); make them hard or use another objective"
            )
        problem = cp.Problem(cp.Minimize(risk_expr), hard + aux + [numerator == 1.0])
        status = self._solve(problem)
        if y.value is None or k.value is None or k.value < 1e-12:
            return self._fail(m, status)
        w = (np.asarray(y.value).ravel() + (ctx.w_benchmark * k.value if relative else 0.0)) / k.value
        return self._finish(w, m, status)

    def max_sharpe(self, rf: float | None = None) -> OptimizationResult:
        return self.max_ratio("volatility", rf=rf)

    def max_information_ratio(self) -> OptimizationResult:
        return self.max_ratio(Relative("volatility"))
