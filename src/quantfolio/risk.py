"""Pluggable risk measures.

THE plug-and-play contract of the library: a risk measure is a small class with

- ``value(w, ctx)``  — numpy evaluation (non-convex engine, reporting, backtest)
- ``cvx(w, ctx)``    — cvxpy epigraph formulation ``(expression, aux_constraints)``
- flags: ``convex`` (eligible for the CVXPY engine) and ``homogeneous``
  (positively homogeneous of degree 1 -> eligible for ratio objectives like
  Sharpe / IR / CVaR-ratio via the fractional transform)

Register it with ``@register_measure`` and *every* engine, objective, frontier,
preset and report picks it up by name — no other code changes. Example: CTEV is
literally ``Relative(CVaR(alpha=0.05))``.

Loss convention: measures are stated on the LOSS side (bigger = worse), evaluated
on the portfolio return series r = X w with scenario probabilities ctx.p.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .context import PortfolioContext

# ----------------------------------------------------------------- registry

MEASURES: dict[str, type["RiskMeasure"]] = {}


def register_measure(cls):
    MEASURES[cls.name] = cls
    return cls


def get_measure(spec, **params) -> "RiskMeasure":
    """Resolve a measure from an instance, a registered name, or name+params."""
    if isinstance(spec, RiskMeasure):
        return spec
    if isinstance(spec, str):
        if spec not in MEASURES:
            raise KeyError(f"Unknown risk measure '{spec}'. Registered: {sorted(MEASURES)}")
        return MEASURES[spec](**params)
    raise TypeError("spec must be a RiskMeasure instance or a registered name")


# ---------------------------------------------------------------- base class


class RiskMeasure(ABC):
    name: str = "abstract"
    convex: bool = True
    homogeneous: bool = True

    @abstractmethod
    def value(self, w, ctx: PortfolioContext) -> float: ...

    @abstractmethod
    def cvx(self, w, ctx: PortfolioContext):
        """Return (cvxpy expression, list of auxiliary constraints)."""

    def label(self) -> str:
        return self.name

    # helper shared by scenario-based measures
    @staticmethod
    def _r(w, ctx: PortfolioContext) -> np.ndarray:
        return ctx.x @ np.asarray(w, dtype=float)


# ----------------------------------------------------------- sigma-based


@register_measure
class Variance(RiskMeasure):
    name = "variance"
    homogeneous = False  # degree 2

    def value(self, w, ctx):
        w = np.asarray(w, dtype=float)
        return float(w @ ctx.sigma @ w)

    def cvx(self, w, ctx):
        import cvxpy as cp

        return cp.quad_form(w, cp.psd_wrap(ctx.sigma)), []


@register_measure
class Volatility(RiskMeasure):
    name = "volatility"

    def value(self, w, ctx):
        w = np.asarray(w, dtype=float)
        return float(np.sqrt(max(w @ ctx.sigma @ w, 0.0)))

    def cvx(self, w, ctx):
        import cvxpy as cp

        # ||Sigma^(1/2) w||_2  (SOC-representable and positively homogeneous)
        evals, evecs = np.linalg.eigh(ctx.sigma)
        root = evecs @ np.diag(np.sqrt(np.clip(evals, 0.0, None))) @ evecs.T
        return cp.norm(root @ w, 2), []


# -------------------------------------------------------- scenario-based


@register_measure
class MAD(RiskMeasure):
    """Mean absolute deviation around the probability-weighted mean."""

    name = "mad"

    def value(self, w, ctx):
        r = ctx.x_centered @ np.asarray(w, dtype=float)
        return float(ctx.p @ np.abs(r))

    def cvx(self, w, ctx):
        import cvxpy as cp

        return cp.sum(cp.multiply(ctx.p, cp.abs(ctx.x_centered @ w))), []


@register_measure
class SemiDeviation(RiskMeasure):
    """Downside deviation below the probability-weighted mean."""

    name = "semi_deviation"

    def value(self, w, ctx):
        r = ctx.x_centered @ np.asarray(w, dtype=float)
        return float(np.sqrt(ctx.p @ np.minimum(r, 0.0) ** 2))

    def cvx(self, w, ctx):
        import cvxpy as cp

        downside = cp.pos(-(ctx.x_centered @ w))
        return cp.norm(cp.multiply(np.sqrt(ctx.p), downside), 2), []


@register_measure
class WorstRealization(RiskMeasure):
    name = "worst_realization"

    def value(self, w, ctx):
        return float(-(self._r(w, ctx)).min())

    def cvx(self, w, ctx):
        import cvxpy as cp

        return cp.max(-(ctx.x @ w)), []


@register_measure
class VaR(RiskMeasure):
    """Historical Value-at-Risk at tail probability ``alpha`` (non-convex)."""

    name = "var"
    convex = False

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def value(self, w, ctx):
        losses = -self._r(w, ctx)
        order = np.argsort(losses)[::-1]  # worst first
        cum = np.cumsum(ctx.p[order])
        k = int(np.searchsorted(cum, self.alpha, side="left"))
        return float(losses[order[min(k, len(losses) - 1)]])

    def cvx(self, w, ctx):
        raise NotImplementedError("historical VaR is non-convex; use the NC engine or CVaR")

    def label(self):
        return f"var({self.alpha})"


@register_measure
class CVaR(RiskMeasure):
    """Conditional VaR (expected shortfall) of the worst ``alpha`` tail mass.

    Rockafellar-Uryasev: CVaR = min_z z + (1/alpha) E_p[(L - z)+].
    """

    name = "cvar"

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def value(self, w, ctx):
        losses = -self._r(w, ctx)
        order = np.argsort(losses)[::-1]
        pl, ll = ctx.p[order], losses[order]
        cum = np.cumsum(pl)
        k = int(np.searchsorted(cum, self.alpha, side="left"))
        take = pl[: k + 1].copy()
        take[-1] -= cum[k] - self.alpha  # fractional atom at the quantile
        return float(take @ ll[: k + 1] / self.alpha)

    def cvx(self, w, ctx):
        import cvxpy as cp

        z = cp.Variable()
        u = cp.Variable(ctx.n_scenarios, nonneg=True)
        expr = z + (ctx.p @ u) / self.alpha
        cons = [u >= -(ctx.x @ w) - z]
        return expr, cons

    def label(self):
        return f"cvar({self.alpha})"


@register_measure
class EVaR(RiskMeasure):
    """Entropic VaR: EVaR_alpha = min_{z>0} z ln( (1/alpha) E_p[exp(L/z)] )."""

    name = "evar"

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def value(self, w, ctx):
        from scipy.optimize import minimize_scalar
        from scipy.special import logsumexp

        losses = -self._r(w, ctx)

        def objective(log_z):
            z = np.exp(log_z)
            return z * (logsumexp(losses / z, b=ctx.p) - np.log(self.alpha))

        res = minimize_scalar(objective, bounds=(-12, 6), method="bounded")
        return float(res.fun)

    def cvx(self, w, ctx):
        import cvxpy as cp

        t = cp.Variable()          # epigraph of the pre-minimization objective
        z = cp.Variable(nonneg=True)
        u = cp.Variable(ctx.n_scenarios)
        # z * exp((l_i - t)/z) <= u_i  and  E_p[u] <= z
        cons = [
            cp.constraints.ExpCone(-(ctx.x @ w) - t, cp.promote(z, (ctx.n_scenarios,)), u),
            ctx.p @ u <= z,
        ]
        expr = t + z * np.log(1.0 / self.alpha)
        return expr, cons

    def label(self):
        return f"evar({self.alpha})"


# ----------------------------------------------------------- path-based


def _cum_and_peak_cvx(w, ctx):
    import cvxpy as cp

    cum = cp.cumsum(ctx.x @ w)          # uncompounded cumulative return path
    peak = cp.Variable(ctx.n_scenarios)
    # peak tracks the running max of the path INCLUDING the starting wealth (0)
    cons = [peak[0] >= 0, peak >= cum, peak[1:] >= peak[:-1]]
    return cum, peak, cons


def _drawdowns_np(w, ctx) -> np.ndarray:
    cum = np.cumsum(ctx.x @ np.asarray(w, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return peak - cum


@register_measure
class MaxDrawdown(RiskMeasure):
    """Maximum drawdown of the uncompounded cumulative return path (convex)."""

    name = "max_drawdown"

    def value(self, w, ctx):
        return float(_drawdowns_np(w, ctx).max())

    def cvx(self, w, ctx):
        import cvxpy as cp

        cum, peak, cons = _cum_and_peak_cvx(w, ctx)
        return cp.max(peak - cum), cons


@register_measure
class CDaR(RiskMeasure):
    """Conditional Drawdown-at-Risk: mean of the worst ``alpha`` share of drawdowns."""

    name = "cdar"

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def value(self, w, ctx):
        dd = _drawdowns_np(w, ctx)
        t = len(dd)
        z = np.quantile(dd, 1 - self.alpha, method="higher")
        return float(z + np.maximum(dd - z, 0.0).sum() / (self.alpha * t))

    def cvx(self, w, ctx):
        import cvxpy as cp

        cum, peak, cons = _cum_and_peak_cvx(w, ctx)
        t = ctx.n_scenarios
        z = cp.Variable()
        u = cp.Variable(t, nonneg=True)
        cons += [u >= (peak - cum) - z]
        return z + cp.sum(u) / (self.alpha * t), cons

    def label(self):
        return f"cdar({self.alpha})"


# ---------------------------------------------------------- relative wrapper


@register_measure
class Relative(RiskMeasure):
    """Benchmark-relative version of ANY measure: applies the inner measure to
    active returns. vol -> tracking error (TEV), cvar -> CTEV, etc.

    Uses ``ctx.w_benchmark`` when available (works for sigma- and scenario-based
    measures alike, since active returns = X (w - w_b)); otherwise requires a
    benchmark scenario series and a scenario-based inner measure.
    """

    name = "relative"

    def __init__(self, inner="volatility", **params):
        self.inner = get_measure(inner, **params)
        self.convex = self.inner.convex
        self.homogeneous = False  # affine in w unless w_b = 0

    def _active_ctx_w(self, w, ctx):
        if ctx.w_benchmark is not None:
            return w - ctx.w_benchmark, ctx
        if ctx.benchmark is not None:
            # fold the benchmark series into the scenarios as an offset asset
            raise NotImplementedError(
                "series-only benchmarks require w_benchmark=None inner support; "
                "provide w_benchmark for relative measures"
            )
        raise ValueError("Relative measure needs ctx.w_benchmark (or ctx.benchmark)")

    def value(self, w, ctx):
        a, ctx = self._active_ctx_w(np.asarray(w, dtype=float), ctx)
        return self.inner.value(a, ctx)

    def cvx(self, w, ctx):
        a, ctx = self._active_ctx_w(w, ctx)
        return self.inner.cvx(a, ctx)

    def label(self):
        return f"relative[{self.inner.label()}]"


def tracking_error(**params) -> Relative:
    return Relative("volatility", **params)


def ctev(alpha: float = 0.05) -> Relative:
    """Conditional Tracking Error at Risk: CVaR of active returns."""
    return Relative("cvar", alpha=alpha)
