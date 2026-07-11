"""Pareto frontier analysis.

Two complementary machines:

- ``Frontier.efficient(measure)`` — the exact 2-objective frontier
  (expected return vs any convex risk measure) via an epsilon-constraint sweep of
  CVXPY solves. Deterministic and exact.
- ``Frontier.pareto(objectives=[...])`` — NSGA-II (2 objectives) / NSGA-III (3+)
  non-dominated search over ANY objective specs (return, registered measures,
  callables) including non-convex ones. Approximate but fully general — this is
  where trade-offs like return vs CVaR vs turnover live.

Both return a ``ParetoFront`` with the points, the weights behind each point,
knee-point and best-ratio selectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..context import PortfolioContext
from .convex import ConvexOptimizer
from .nonconvex import NonConvexOptimizer
from .objectives import resolve_objective


def _non_dominated_mask(points: np.ndarray) -> np.ndarray:
    """Boolean mask of Pareto-efficient rows (all objectives minimized)."""
    n = len(points)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominates_i = (
            (points <= points[i]).all(axis=1) & (points < points[i]).any(axis=1)
        )
        if dominates_i.any():
            keep[i] = False
    return keep


@dataclass
class ParetoFront:
    points: pd.DataFrame          # one row per solution, columns = objective labels
    weights: pd.DataFrame         # aligned rows; columns = assets
    minimized: list[bool]         # per objective: True if smaller-is-better

    def __len__(self):
        return len(self.points)

    def _normalized(self) -> np.ndarray:
        pts = self.points.to_numpy(dtype=float).copy()
        for j, mini in enumerate(self.minimized):
            if not mini:
                pts[:, j] = -pts[:, j]  # convert to minimization space
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.where(hi - lo > 1e-16, hi - lo, 1.0)
        return (pts - lo) / span

    def knee(self) -> int:
        """Index of the knee point: closest (L2) to the utopia point."""
        z = self._normalized()
        return int(np.argmin(np.linalg.norm(z, axis=1)))

    def best_ratio(self, numerator: str, denominator: str, rf: float = 0.0) -> int:
        """Index maximizing (numerator - rf)/denominator, e.g. Sharpe on the front."""
        num = self.points[numerator].to_numpy(dtype=float) - rf
        den = self.points[denominator].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(den > 1e-16, num / den, -np.inf)
        return int(np.argmax(ratio))

    def solution(self, i: int) -> pd.Series:
        return self.weights.iloc[i]


class Frontier:
    def __init__(self, ctx: PortfolioContext, constraints=()):
        self.ctx = ctx
        self.constraints = list(constraints)

    # ------------------------------------------------------- exact (convex)
    def efficient(self, measure="volatility", n_points: int = 25, **params) -> ParetoFront:
        """Exact return-vs-risk frontier via epsilon-constraint CVXPY solves."""
        from ..risk import get_measure

        m = get_measure(measure, **params)
        opt = ConvexOptimizer(self.ctx, self.constraints)

        lo_res = opt.min_risk(m)
        hi_res = opt.max_return()
        if np.isnan(lo_res.expected_return) or np.isnan(hi_res.expected_return):
            raise RuntimeError("frontier endpoints infeasible under the given constraints")

        targets = np.linspace(lo_res.expected_return, hi_res.expected_return, n_points)
        rows, weights = [], []
        for t in targets:
            res = opt.target_return(float(t), m)
            if np.isnan(res.risk):
                continue
            rows.append({"return": res.expected_return, m.label(): res.risk})
            weights.append(res.weights)

        points = pd.DataFrame(rows)
        wdf = pd.DataFrame(weights).reset_index(drop=True)
        # drop any dominated duplicates from solver jitter
        mask = _non_dominated_mask(
            np.column_stack([-points["return"].to_numpy(), points[m.label()].to_numpy()])
        )
        return ParetoFront(
            points=points.loc[mask].reset_index(drop=True),
            weights=wdf.loc[mask].reset_index(drop=True),
            minimized=[False, True],
        )

    # -------------------------------------------------- general (evolutionary)
    def pareto(
        self,
        objectives,
        algo: str = "auto",
        pop_size: int = 150,
        n_gen: int = 200,
        seed: int = 42,
        n_partitions: int = 12,
    ) -> ParetoFront:
        """NSGA-II/III non-dominated front over arbitrary objective specs."""
        resolved = [resolve_objective(o) for o in objectives]
        labels = [lab for lab, _ in resolved]
        fns = [fn for _, fn in resolved]
        if len(fns) < 2:
            raise ValueError("pareto needs at least 2 objectives")

        if algo == "auto":
            algo = "nsga2" if len(fns) == 2 else "nsga3"

        nc = NonConvexOptimizer(
            self.ctx, self.constraints, pop_size=pop_size, n_gen=n_gen, seed=seed
        )

        if algo == "nsga2":
            from pymoo.algorithms.moo.nsga2 import NSGA2

            algorithm = NSGA2(pop_size=pop_size, eliminate_duplicates=True)
        elif algo == "nsga3":
            from pymoo.algorithms.moo.nsga3 import NSGA3
            from pymoo.util.ref_dirs import get_reference_directions

            ref_dirs = get_reference_directions("das-dennis", len(fns), n_partitions=n_partitions)
            algorithm = NSGA3(ref_dirs=ref_dirs, pop_size=max(pop_size, len(ref_dirs)))
        else:
            raise ValueError("algo must be 'auto', 'nsga2' or 'nsga3'")

        res, budget, xl, xu = nc._run(algorithm, fns)
        if res.X is None:
            raise RuntimeError("evolutionary search found no feasible solutions")

        from .nonconvex import _repair_weights

        x = _repair_weights(np.atleast_2d(res.X), budget, xl, xu)
        f = np.atleast_2d(res.F)
        mask = _non_dominated_mask(f)
        x, f = x[mask], f[mask]

        # report objectives in natural sign (return as +return)
        disp = f.copy()
        minimized = []
        for j, lab in enumerate(labels):
            if lab == "return":
                disp[:, j] = -disp[:, j]
                minimized.append(False)
            else:
                minimized.append(True)

        order = np.argsort(disp[:, 0])
        return ParetoFront(
            points=pd.DataFrame(disp[order], columns=labels),
            weights=pd.DataFrame(x[order], columns=self.ctx.assets or None),
            minimized=minimized,
        )
