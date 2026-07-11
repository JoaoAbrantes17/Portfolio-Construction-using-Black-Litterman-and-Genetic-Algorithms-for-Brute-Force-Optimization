"""Evolutionary engine (pymoo) for everything the convex engine cannot express:
historical VaR, cardinality limits, user callables, and true multi-objective
search (NSGA-II / NSGA-III) for Pareto fronts.

It consumes the SAME plugins as the CVXPY engine — RiskMeasure.value() and
Constraint.violation() — so any registered measure/constraint works here with
zero changes.

Key differences from the original notebook's GA:
- a REPAIR operator enforces the budget exactly (scaling for sum=b, centering
  for dollar-neutral sum=0) instead of a soft |sum(w)-1| penalty that let
  portfolios stay unnormalized;
- remaining hard constraints go through pymoo's feasibility-first mechanism;
- soft constraints add their penalty to the fitness, matching the convex engine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..constraints import Bounds, Budget, soft_penalty_np
from ..context import PortfolioContext
from ..risk import get_measure
from .convex import OptimizationResult
from .objectives import resolve_objective


def _budget_and_bounds(constraints, n):
    budget = next((c for c in constraints if isinstance(c, Budget)), None)
    bounds = next((c for c in constraints if isinstance(c, Bounds)), None)
    if bounds is not None:
        xl = np.broadcast_to(-1.0 if bounds.lower is None else bounds.lower, (n,)).astype(float)
        xu = np.broadcast_to(1.0 if bounds.upper is None else bounds.upper, (n,)).astype(float)
    elif budget is not None and budget.total == 0.0:
        xl, xu = np.full(n, -1.0), np.full(n, 1.0)
    else:
        xl, xu = np.zeros(n), np.ones(n)
    return budget, xl, xu


def _repair_weights(x: np.ndarray, budget, xl, xu) -> np.ndarray:
    """Project onto bounds, then restore the budget exactly."""
    x = np.clip(x, xl, xu)
    if budget is None:
        return x
    total = budget.total
    s = x.sum(axis=-1, keepdims=True)
    if total != 0.0:
        safe = np.where(np.abs(s) < 1e-12, 1.0, s)
        x = np.where(np.abs(s) < 1e-12, total / x.shape[-1], x * (total / safe))
    else:
        x = x - x.mean(axis=-1, keepdims=True)
    # re-clip and distribute any residual over assets with slack
    x = np.clip(x, xl, xu)
    resid = total - x.sum(axis=-1, keepdims=True)
    for _ in range(4):
        room = np.where(resid > 0, xu - x, x - xl)
        total_room = room.sum(axis=-1, keepdims=True)
        share = np.where(total_room > 1e-12, room / np.maximum(total_room, 1e-12), 0.0)
        x = np.clip(x + resid * share, xl, xu)
        resid = total - x.sum(axis=-1, keepdims=True)
        if np.all(np.abs(resid) < 1e-10):
            break
    return x


class NonConvexOptimizer:
    def __init__(
        self,
        ctx: PortfolioContext,
        constraints=(),
        pop_size: int = 150,
        n_gen: int = 200,
        seed: int = 42,
    ):
        self.ctx = ctx
        self.constraints = list(constraints)
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.seed = seed

    # --------------------------------------------------------------- pymoo glue
    def _make_problem(self, objective_fns):
        from pymoo.core.problem import Problem

        ctx = self.ctx
        constraints = self.constraints
        budget, xl, xu = _budget_and_bounds(constraints, ctx.n_assets)
        # everything except budget/bounds (handled by repair/box) is a pymoo constraint
        others = [
            c for c in constraints
            if not isinstance(c, (Budget, Bounds)) and c.mode == "hard"
        ]

        class _PortfolioProblem(Problem):
            def __init__(self):
                super().__init__(
                    n_var=ctx.n_assets,
                    n_obj=len(objective_fns),
                    n_ieq_constr=1 if others else 0,
                    xl=xl,
                    xu=xu,
                )

            def _evaluate(self, x, out, *args, **kwargs):
                x = _repair_weights(x, budget, xl, xu)
                f = np.empty((len(x), len(objective_fns)))
                for i, w in enumerate(x):
                    penalty = soft_penalty_np(constraints, w, ctx)
                    for j, fn in enumerate(objective_fns):
                        f[i, j] = fn(w, ctx) + penalty
                out["F"] = f
                if others:
                    out["G"] = np.array(
                        [[sum(c.violation(w, ctx) for c in others)] for w in x]
                    )

        return _PortfolioProblem(), budget, xl, xu

    def _run(self, algorithm, objective_fns):
        from pymoo.optimize import minimize as pymoo_minimize

        problem, budget, xl, xu = self._make_problem(objective_fns)
        res = pymoo_minimize(
            problem, algorithm, ("n_gen", self.n_gen), seed=self.seed, verbose=False
        )
        return res, budget, xl, xu

    # ---------------------------------------------------------- single objective
    def minimize(self, objective, **params) -> OptimizationResult:
        from pymoo.algorithms.soo.nonconvex.ga import GA

        label, fn = resolve_objective(objective, **params)
        res, budget, xl, xu = self._run(
            GA(pop_size=self.pop_size, eliminate_duplicates=True), [fn]
        )
        if res.X is None:
            nan = np.full(self.ctx.n_assets, np.nan)
            return OptimizationResult(
                weights=pd.Series(nan, index=self.ctx.assets or None),
                objective=np.nan, status="infeasible",
                expected_return=np.nan, risk=np.nan, measure=label,
            )
        w = _repair_weights(np.atleast_2d(res.X)[0], budget, xl, xu)
        risk = fn(w, self.ctx)
        return OptimizationResult(
            weights=pd.Series(w, index=self.ctx.assets or None),
            objective=float(np.atleast_1d(res.F)[0]),
            status="optimal(ga)",
            expected_return=float(self.ctx.mu @ w),
            risk=float(risk),
            measure=label,
        )

    def min_risk(self, measure, **params) -> OptimizationResult:
        return self.minimize(get_measure(measure, **params))

    def max_return(self) -> OptimizationResult:
        return self.minimize("return")

    def max_ratio(self, measure, rf: float | None = None, **params) -> OptimizationResult:
        """max (mu'w - rf)/rho(w) — direct fitness, for NON-homogeneous or
        non-convex measures where the exact fractional transform is unavailable."""
        m = get_measure(measure, **params)
        r0 = self.ctx.rf if rf is None else float(rf)

        def neg_ratio(w, ctx):
            risk = m.value(w, ctx)
            if risk <= 1e-12:
                return np.inf
            return -(float(ctx.mu @ w) - r0) / risk

        return self.minimize((f"ratio[{m.label()}]", neg_ratio))
