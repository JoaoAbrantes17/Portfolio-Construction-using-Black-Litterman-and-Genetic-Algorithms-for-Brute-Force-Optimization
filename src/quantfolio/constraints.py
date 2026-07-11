"""Pluggable constraints with hard AND soft modes.

A constraint expresses itself as residuals:

- ``residuals_cvx(w, ctx, scale)`` -> (eq_exprs, ineq_exprs, aux_constraints)
  where feasibility means eq == 0 and ineq <= 0. ``scale`` multiplies every
  CONSTANT term (1.0 normally; the homogenization variable k inside ratio
  objectives like max-Sharpe, so constraints stay valid under w = y/k).
- ``residuals_np(w, ctx)`` -> (eq_array, ineq_array) for the evolutionary engine
  and reporting.

Modes:
- ``mode="hard"``   -> compiled into cvxpy constraints / feasibility rules
- ``mode=Soft(gamma, norm)`` -> compiled into a penalty  gamma * ||violation||
  added to the objective (l1 or l2), identical object either way.

New constraint = subclass with the two residual methods. ``LinearConstraint``
covers most practical cases as pure data (A w ⋛ b).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .context import PortfolioContext
from .risk import RiskMeasure, get_measure


@dataclass
class Soft:
    gamma: float
    norm: str = "l1"  # "l1" or "l2"


class Constraint(ABC):
    convex: bool = True
    supports_ratio: bool = True  # exact under the Charnes-Cooper homogenization

    def __init__(self, mode="hard"):
        if not (mode == "hard" or isinstance(mode, Soft)):
            raise ValueError("mode must be 'hard' or Soft(gamma, norm)")
        self.mode = mode

    @abstractmethod
    def residuals_cvx(self, w, ctx: PortfolioContext, scale=1.0):
        """Return (eq_exprs, ineq_exprs, aux_constraints)."""

    @abstractmethod
    def residuals_np(self, w, ctx: PortfolioContext):
        """Return (eq_array, ineq_array) of residuals at numpy weights."""

    def violation(self, w, ctx: PortfolioContext) -> float:
        eq, ineq = self.residuals_np(np.asarray(w, dtype=float), ctx)
        return float(np.abs(eq).sum() + np.clip(ineq, 0.0, None).sum())


# ------------------------------------------------------------------- compile


def compile_cvx(constraints, w, ctx: PortfolioContext, scale=1.0):
    """Compile a constraint list -> (hard cvxpy constraints, soft penalty expr)."""
    import cvxpy as cp

    hard, penalty = [], 0
    for c in constraints:
        if not c.convex:
            raise ValueError(
                f"{type(c).__name__} is non-convex - use the NonConvexOptimizer for it"
            )
        if scale is not None and not np.isscalar(scale) and not c.supports_ratio:
            raise ValueError(f"{type(c).__name__} cannot be used inside ratio objectives")
        eq, ineq, aux = c.residuals_cvx(w, ctx, scale)
        hard += list(aux)
        if c.mode == "hard":
            hard += [e == 0 for e in eq] + [i <= 0 for i in ineq]
        else:
            terms = [cp.abs(e) for e in eq] + [cp.pos(i) for i in ineq]
            if c.mode.norm == "l1":
                penalty = penalty + c.mode.gamma * sum(cp.sum(t) for t in terms)
            else:
                penalty = penalty + c.mode.gamma * sum(cp.sum_squares(t) for t in terms)
    return hard, penalty


def total_violation(constraints, w, ctx: PortfolioContext, hard_only: bool = True) -> float:
    return sum(c.violation(w, ctx) for c in constraints if hard_only and c.mode == "hard")


def soft_penalty_np(constraints, w, ctx: PortfolioContext) -> float:
    out = 0.0
    for c in constraints:
        if isinstance(c.mode, Soft):
            eq, ineq = c.residuals_np(np.asarray(w, dtype=float), ctx)
            v = np.concatenate([np.abs(eq), np.clip(ineq, 0.0, None)])
            out += c.mode.gamma * (v.sum() if c.mode.norm == "l1" else (v**2).sum())
    return out


# ------------------------------------------------------------ constraint zoo


class LinearConstraint(Constraint):
    """A w (sense) b — the workhorse. A: (m, N) or (N,); b: (m,) or scalar."""

    def __init__(self, a, b, sense: str = "<=", mode="hard"):
        super().__init__(mode)
        self.a = np.atleast_2d(np.asarray(a, dtype=float))
        self.b = np.atleast_1d(np.asarray(b, dtype=float))
        if sense not in ("==", "<=", ">="):
            raise ValueError("sense must be '==', '<=' or '>='")
        self.sense = sense

    def residuals_cvx(self, w, ctx, scale=1.0):
        r = self.a @ w - self.b * scale
        if self.sense == "==":
            return [r], [], []
        return [], [r if self.sense == "<=" else -r], []

    def residuals_np(self, w, ctx):
        r = self.a @ w - self.b
        if self.sense == "==":
            return r, np.array([])
        return np.array([]), r if self.sense == "<=" else -r


class Budget(LinearConstraint):
    """sum(w) == total (1.0 fully invested, 0.0 dollar-neutral)."""

    def __init__(self, total: float = 1.0, mode="hard"):
        self.total = float(total)
        super().__init__(np.ones(1), np.array([total]), "==", mode)

    def residuals_cvx(self, w, ctx, scale=1.0):
        import cvxpy as cp

        return [cp.sum(w) - self.total * scale], [], []

    def residuals_np(self, w, ctx):
        return np.array([w.sum() - self.total]), np.array([])


class Bounds(Constraint):
    """Per-asset bounds lower <= w <= upper (scalars or vectors)."""

    def __init__(self, lower=0.0, upper=1.0, mode="hard"):
        super().__init__(mode)
        self.lower = None if lower is None else np.asarray(lower, dtype=float)
        self.upper = None if upper is None else np.asarray(upper, dtype=float)

    def residuals_cvx(self, w, ctx, scale=1.0):
        ineq = []
        if self.lower is not None:
            ineq.append(self.lower * scale - w)
        if self.upper is not None:
            ineq.append(w - self.upper * scale)
        return [], ineq, []

    def residuals_np(self, w, ctx):
        parts = []
        if self.lower is not None:
            parts.append(np.broadcast_to(self.lower, w.shape) - w)
        if self.upper is not None:
            parts.append(w - np.broadcast_to(self.upper, w.shape))
        return np.array([]), np.concatenate(parts) if parts else np.array([])


class GrossExposure(Constraint):
    """sum(|w|) <= max_gross (leverage cap; 2.0 for a 100/100 long-short book)."""

    def __init__(self, max_gross: float, mode="hard"):
        super().__init__(mode)
        self.max_gross = float(max_gross)

    def residuals_cvx(self, w, ctx, scale=1.0):
        import cvxpy as cp

        return [], [cp.norm1(w) - self.max_gross * scale], []

    def residuals_np(self, w, ctx):
        return np.array([]), np.array([np.abs(w).sum() - self.max_gross])


class GroupLimit(Constraint):
    """lower <= sum of weights of a named asset group <= upper."""

    def __init__(self, assets: list[str], lower=None, upper=None, mode="hard"):
        super().__init__(mode)
        self.group = list(assets)
        self.lower, self.upper = lower, upper

    def _mask(self, ctx) -> np.ndarray:
        return np.array([1.0 if a in self.group else 0.0 for a in ctx.assets])

    def residuals_cvx(self, w, ctx, scale=1.0):
        m = self._mask(ctx)
        s = m @ w
        ineq = []
        if self.lower is not None:
            ineq.append(self.lower * scale - s)
        if self.upper is not None:
            ineq.append(s - self.upper * scale)
        return [], ineq, []

    def residuals_np(self, w, ctx):
        s = self._mask(ctx) @ w
        vals = []
        if self.lower is not None:
            vals.append(self.lower - s)
        if self.upper is not None:
            vals.append(s - self.upper)
        return np.array([]), np.array(vals)


class FactorExposure(Constraint):
    """lower <= B' w <= upper per factor (smart-beta tilt bands).

    ``loadings`` defaults to ctx.loadings. ``lower``/``upper``: scalars or
    per-factor vectors; None to skip a side.
    """

    def __init__(self, lower=None, upper=None, loadings=None, mode="hard"):
        super().__init__(mode)
        self.lower = lower
        self.upper = upper
        self.loadings = None if loadings is None else np.asarray(loadings, dtype=float)

    def _b(self, ctx) -> np.ndarray:
        b = self.loadings if self.loadings is not None else ctx.loadings
        if b is None:
            raise ValueError("FactorExposure needs loadings (arg or ctx.loadings)")
        return b

    def residuals_cvx(self, w, ctx, scale=1.0):
        expo = self._b(ctx).T @ w
        ineq = []
        if self.lower is not None:
            ineq.append(np.asarray(self.lower, dtype=float) * scale - expo)
        if self.upper is not None:
            ineq.append(expo - np.asarray(self.upper, dtype=float) * scale)
        return [], ineq, []

    def residuals_np(self, w, ctx):
        expo = self._b(ctx).T @ w
        parts = []
        if self.lower is not None:
            parts.append(np.broadcast_to(self.lower, expo.shape) - expo)
        if self.upper is not None:
            parts.append(expo - np.broadcast_to(self.upper, expo.shape))
        return np.array([]), np.concatenate(parts) if parts else np.array([])


class BetaExposure(Constraint):
    """beta' w == target (0.0 => market-neutral). Betas from ctx if not given."""

    def __init__(self, target: float = 0.0, betas=None, band: float = 0.0, mode="hard"):
        super().__init__(mode)
        self.target = float(target)
        self.band = float(band)
        self.betas = None if betas is None else np.asarray(betas, dtype=float)

    def _betas(self, ctx) -> np.ndarray:
        b = self.betas if self.betas is not None else ctx.betas
        if b is None:
            raise ValueError("BetaExposure needs betas (arg or ctx.betas)")
        return b

    def residuals_cvx(self, w, ctx, scale=1.0):
        expo = self._betas(ctx) @ w
        if self.band == 0.0:
            return [expo - self.target * scale], [], []
        return [], [
            expo - (self.target + self.band) * scale,
            (self.target - self.band) * scale - expo,
        ], []

    def residuals_np(self, w, ctx):
        expo = self._betas(ctx) @ w
        if self.band == 0.0:
            return np.array([expo - self.target]), np.array([])
        return np.array([]), np.array(
            [expo - (self.target + self.band), (self.target - self.band) - expo]
        )


class Turnover(Constraint):
    """sum(|w - w_prev|) <= max_turnover (two-sided turnover vs current book)."""

    def __init__(self, max_turnover: float, w_prev=None, mode="hard"):
        super().__init__(mode)
        self.max_turnover = float(max_turnover)
        self.w_prev = None if w_prev is None else np.asarray(w_prev, dtype=float)

    def _prev(self, ctx) -> np.ndarray:
        prev = self.w_prev if self.w_prev is not None else ctx.w_prev
        if prev is None:
            raise ValueError("Turnover needs w_prev (arg or ctx.w_prev)")
        return prev

    def residuals_cvx(self, w, ctx, scale=1.0):
        import cvxpy as cp

        prev = self._prev(ctx)
        return [], [cp.norm1(w - prev * scale) - self.max_turnover * scale], []

    def residuals_np(self, w, ctx):
        return np.array([]), np.array(
            [np.abs(w - self._prev(ctx)).sum() - self.max_turnover]
        )


class MeasureBound(Constraint):
    """rho(w) <= cap for ANY registered risk measure (TE cap, CVaR cap, CTEV cap...)."""

    def __init__(self, measure, cap: float, mode="hard", **params):
        super().__init__(mode)
        self.measure: RiskMeasure = get_measure(measure, **params)
        self.cap = float(cap)
        self.convex = self.measure.convex
        from .risk import Relative

        self._relative = isinstance(self.measure, Relative)
        # relative measures with a homogeneous inner ARE ratio-safe: the benchmark
        # constant homogenizes as w_b * k, i.e. rho_inner(w - w_b k) <= cap k
        self.supports_ratio = self.measure.homogeneous or (
            self._relative and self.measure.inner.homogeneous
        )

    def residuals_cvx(self, w, ctx, scale=1.0):
        if self._relative and not (np.isscalar(scale) and scale == 1.0):
            if ctx.w_benchmark is None:
                raise ValueError("Relative MeasureBound needs ctx.w_benchmark")
            expr, aux = self.measure.inner.cvx(w - ctx.w_benchmark * scale, ctx)
        else:
            expr, aux = self.measure.cvx(w, ctx)
        return [], [expr - self.cap * scale], aux

    def residuals_np(self, w, ctx):
        return np.array([]), np.array([self.measure.value(w, ctx) - self.cap])


class Cardinality(Constraint):
    """At most ``max_assets`` non-zero positions (non-convex -> NC engine only)."""

    convex = False
    supports_ratio = False

    def __init__(self, max_assets: int, threshold: float = 1e-4, mode="hard"):
        super().__init__(mode)
        self.max_assets = int(max_assets)
        self.threshold = float(threshold)

    def residuals_cvx(self, w, ctx, scale=1.0):
        raise NotImplementedError("Cardinality is non-convex; use NonConvexOptimizer")

    def residuals_np(self, w, ctx):
        n_active = int((np.abs(w) > self.threshold).sum())
        return np.array([]), np.array([float(n_active - self.max_assets)])
