import numpy as np
import pytest

from quantfolio.constraints import (
    Bounds,
    Budget,
    FactorExposure,
    GroupLimit,
    LinearConstraint,
    MeasureBound,
    Soft,
)
from quantfolio.context import PortfolioContext
from quantfolio.optimize import ConvexOptimizer
from quantfolio.risk import Relative, RiskMeasure, register_measure


@pytest.fixture(scope="module")
def ctx(small_returns):
    return PortfolioContext.from_returns(small_returns)


@pytest.fixture(scope="module")
def long_only(ctx):
    return [Budget(1.0), Bounds(0.0, 1.0)]


# ------------------------------------------------------------- analytic truth


def test_unconstrained_min_variance_matches_closed_form(ctx):
    opt = ConvexOptimizer(ctx, [Budget(1.0)])  # budget only, shorting allowed
    res = opt.min_risk("variance")
    ones = np.ones(ctx.n_assets)
    w_star = np.linalg.solve(ctx.sigma, ones)
    w_star /= ones @ w_star
    np.testing.assert_allclose(res.weights.to_numpy(), w_star, atol=1e-6)


def test_unconstrained_tangency_matches_closed_form(ctx):
    opt = ConvexOptimizer(ctx, [Budget(1.0)])
    res = opt.max_sharpe(rf=0.0)
    w_star = np.linalg.solve(ctx.sigma, ctx.mu)
    w_star /= w_star.sum()
    np.testing.assert_allclose(res.weights.to_numpy(), w_star, atol=1e-5)


def test_unconstrained_max_utility_matches_closed_form(ctx):
    delta = 4.0
    opt = ConvexOptimizer(ctx, [])  # completely unconstrained
    res = opt.max_utility(risk_aversion=delta, measure="variance")
    w_star = np.linalg.solve(delta * ctx.sigma, ctx.mu)  # (delta Sigma)^-1 mu
    np.testing.assert_allclose(res.weights.to_numpy(), w_star, atol=1e-6)


# ------------------------------------------------------------------- parity


def test_min_volatility_parity_pypfopt(small_returns, ctx, long_only):
    from pypfopt.efficient_frontier import EfficientFrontier

    ours = ConvexOptimizer(ctx, long_only).min_risk("variance")
    ef = EfficientFrontier(ctx.mu, ctx.sigma, weight_bounds=(0, 1))
    theirs = ef.min_volatility()
    w_theirs = np.array([theirs[i] for i in range(ctx.n_assets)])
    np.testing.assert_allclose(ours.weights.to_numpy(), w_theirs, atol=5e-5)


def test_max_sharpe_parity_pypfopt(ctx, long_only):
    from pypfopt.efficient_frontier import EfficientFrontier

    ours = ConvexOptimizer(ctx, long_only).max_sharpe(rf=0.0)
    ef = EfficientFrontier(ctx.mu, ctx.sigma, weight_bounds=(0, 1))
    theirs = ef.max_sharpe(risk_free_rate=0.0)
    w_theirs = np.array([theirs[i] for i in range(ctx.n_assets)])
    np.testing.assert_allclose(ours.weights.to_numpy(), w_theirs, atol=1e-4)


def test_min_cvar_parity_riskfolio(small_returns, ctx, long_only):
    import riskfolio as rp

    ours = ConvexOptimizer(ctx, long_only).min_risk("cvar", alpha=0.05)

    port = rp.Portfolio(returns=small_returns)
    port.assets_stats(method_mu="hist", method_cov="hist")
    w_theirs = port.optimization(model="Classic", rm="CVaR", obj="MinRisk", rf=0, hist=True)
    np.testing.assert_allclose(
        ours.weights.to_numpy(), w_theirs.to_numpy().ravel(), atol=2e-3
    )
    # objective values should agree tightly even if weights wander along flat directions
    from quantfolio.risk import get_measure

    cvar = get_measure("cvar", alpha=0.05)
    assert np.isclose(
        cvar.value(ours.weights.to_numpy(), ctx),
        cvar.value(w_theirs.to_numpy().ravel(), ctx),
        rtol=1e-4,
    )


def test_min_cdar_parity_riskfolio(small_returns, ctx, long_only):
    import riskfolio as rp

    ours = ConvexOptimizer(ctx, long_only).min_risk("cdar", alpha=0.05)
    port = rp.Portfolio(returns=small_returns)
    port.assets_stats(method_mu="hist", method_cov="hist")
    w_theirs = port.optimization(model="Classic", rm="CDaR", obj="MinRisk", rf=0, hist=True)

    from quantfolio.risk import get_measure

    cdar = get_measure("cdar", alpha=0.05)
    assert np.isclose(
        cdar.value(ours.weights.to_numpy(), ctx),
        cdar.value(w_theirs.to_numpy().ravel(), ctx),
        rtol=1e-3,
    )


# -------------------------------------------------------------- constraints


def test_target_return_binds(ctx, long_only):
    target = float(ctx.mu.mean())  # attainable
    res = ConvexOptimizer(ctx, long_only).target_return(target, "variance")
    assert res.expected_return >= target - 1e-8
    # cheaper portfolios below target must not exist: relaxing target lowers risk
    res_lo = ConvexOptimizer(ctx, long_only).target_return(target * 0.5, "variance")
    assert res_lo.risk <= res.risk + 1e-12


def test_measure_bound_cvar_cap_binds(ctx, long_only):
    unconstrained = ConvexOptimizer(ctx, long_only).max_return()
    from quantfolio.risk import get_measure

    cvar = get_measure("cvar", alpha=0.05)
    cap = 0.8 * cvar.value(unconstrained.weights.to_numpy(), ctx)
    res = ConvexOptimizer(
        ctx, long_only + [MeasureBound("cvar", cap=cap, alpha=0.05)]
    ).max_return()
    assert cvar.value(res.weights.to_numpy(), ctx) <= cap + 1e-6
    assert res.expected_return <= unconstrained.expected_return


def test_group_limit_and_linear_constraint(ctx, long_only):
    cons = long_only + [
        GroupLimit(["SPY", "VNQ"], upper=0.30),
        LinearConstraint(np.eye(ctx.n_assets)[0], 0.05, ">="),  # SPY >= 5%
    ]
    res = ConvexOptimizer(ctx, cons).max_sharpe(rf=0.0)
    w = res.weights
    assert w["SPY"] + w["VNQ"] <= 0.30 + 1e-8
    assert w["SPY"] >= 0.05 - 1e-8


def test_soft_constraint_trades_off(ctx):
    b = np.ones((1, ctx.n_assets))
    hard = ConvexOptimizer(
        ctx, [Budget(1.0), Bounds(0.0, 1.0), FactorExposure(upper=[0.10], loadings=b.T)]
    )
    # hard cap at 10% total weight in "factor" (= everything) is infeasible with budget=1
    res_hard = hard.min_risk("variance")
    assert res_hard.status not in ("optimal",) or np.isnan(res_hard.objective)

    soft = ConvexOptimizer(
        ctx,
        [Budget(1.0), Bounds(0.0, 1.0),
         FactorExposure(upper=[0.10], loadings=b.T, mode=Soft(gamma=1e-4))],
    )
    res_soft = soft.min_risk("variance")
    assert res_soft.status == "optimal"  # soft mode makes it feasible
    np.testing.assert_allclose(res_soft.weights.sum(), 1.0, atol=1e-6)


def test_information_ratio_beats_random_feasible(ctx, small_returns, rng):
    n = ctx.n_assets
    w_b = np.full(n, 1.0 / n)
    ctx_b = PortfolioContext.from_returns(small_returns, w_benchmark=w_b)
    cons = [Budget(1.0), Bounds(0.0, 1.0)]
    res = ConvexOptimizer(ctx_b, cons).max_information_ratio()

    te = Relative("volatility")

    def ir(w):
        a = w - w_b
        return (ctx_b.mu @ a) / te.value(w, ctx_b)

    best = ir(res.weights.to_numpy())
    for _ in range(200):
        w = rng.dirichlet(np.ones(n))
        assert ir(w) <= best + 1e-6


def test_cvar_ratio_objective_runs(ctx, long_only):
    res = ConvexOptimizer(ctx, long_only).max_ratio("cvar", alpha=0.05, rf=0.0)
    assert res.status == "optimal"
    w = res.weights.to_numpy()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-6)
    assert (w >= -1e-8).all()


def test_variance_rejected_in_ratio(ctx, long_only):
    with pytest.raises(ValueError, match="homogeneous"):
        ConvexOptimizer(ctx, long_only).max_ratio("variance")


# ------------------------------------------------------------- plugin test


def test_brand_new_measure_plugs_into_engine(ctx, long_only):
    """The contract: define a measure in user code, use it everywhere by name."""

    @register_measure
    class ScaledMAD(RiskMeasure):
        name = "scaled_mad_test"

        def __init__(self, k: float = 2.0):
            self.k = k

        def value(self, w, ctx):
            r = ctx.x_centered @ np.asarray(w, dtype=float)
            return self.k * float(ctx.p @ np.abs(r))

        def cvx(self, w, ctx):
            import cvxpy as cp

            return self.k * cp.sum(cp.multiply(ctx.p, cp.abs(ctx.x_centered @ w))), []

    opt = ConvexOptimizer(ctx, long_only)
    res_min = opt.min_risk("scaled_mad_test", k=3.0)
    assert res_min.status == "optimal"

    res_ratio = opt.max_ratio("scaled_mad_test", k=3.0, rf=0.0)
    assert res_ratio.status == "optimal"

    res_capped = ConvexOptimizer(
        ctx, long_only + [MeasureBound("scaled_mad_test", cap=res_min.risk * 1.5, k=3.0)]
    ).max_return()
    assert res_capped.status == "optimal"
