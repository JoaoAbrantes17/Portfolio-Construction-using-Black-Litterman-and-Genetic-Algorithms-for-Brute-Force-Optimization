import numpy as np
import pytest

from quantfolio.constraints import Bounds, Budget, Cardinality
from quantfolio.context import PortfolioContext
from quantfolio.optimize import ConvexOptimizer, Frontier, NonConvexOptimizer
from quantfolio.risk import get_measure


@pytest.fixture(scope="module")
def ctx(small_returns):
    return PortfolioContext.from_returns(small_returns)


@pytest.fixture(scope="module")
def long_only():
    return [Budget(1.0), Bounds(0.0, 1.0)]


@pytest.fixture(scope="module")
def nc(ctx, long_only):
    return NonConvexOptimizer(ctx, long_only, pop_size=120, n_gen=150, seed=7)


def test_ga_budget_repair_is_exact(nc, ctx):
    res = nc.min_risk("variance")
    w = res.weights.to_numpy()
    assert np.isclose(w.sum(), 1.0, atol=1e-9)  # repair, not a soft penalty
    assert (w >= -1e-12).all()


def test_ga_min_variance_close_to_convex(nc, ctx, long_only):
    exact = ConvexOptimizer(ctx, long_only).min_risk("variance")
    ga = nc.min_risk("variance")
    assert ga.risk <= exact.risk * 1.10  # GA within 10% of the exact optimum


def test_ga_handles_nonconvex_var(nc, ctx):
    res = nc.min_risk("var", alpha=0.05)
    assert res.status == "optimal(ga)"
    v = get_measure("var", alpha=0.05).value(res.weights.to_numpy(), ctx)
    # sanity: no worse than the equal-weight portfolio
    ew = np.full(ctx.n_assets, 1.0 / ctx.n_assets)
    assert v <= get_measure("var", alpha=0.05).value(ew, ctx) + 1e-9


def test_cardinality_constraint_respected(ctx, long_only):
    nc = NonConvexOptimizer(
        ctx, long_only + [Cardinality(3, threshold=1e-3)], pop_size=150, n_gen=200, seed=11
    )
    res = nc.min_risk("volatility")
    w = res.weights.to_numpy()
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert (np.abs(w) > 1e-3).sum() <= 3


def test_ratio_fitness_max_sharpe_close_to_exact(nc, ctx, long_only):
    exact = ConvexOptimizer(ctx, long_only).max_sharpe(rf=0.0)
    ga = nc.max_ratio("volatility", rf=0.0)
    vol = get_measure("volatility")

    def sharpe(w):
        return (ctx.mu @ w) / vol.value(w, ctx)

    assert sharpe(ga.weights.to_numpy()) >= 0.95 * sharpe(exact.weights.to_numpy())


# ------------------------------------------------------------------ frontiers


def test_efficient_frontier_exact_and_monotone(ctx, long_only):
    front = Frontier(ctx, long_only).efficient("volatility", n_points=15)
    pts = front.points
    assert len(front) >= 10
    rets = pts["return"].to_numpy()
    risks = pts["volatility"].to_numpy()
    order = np.argsort(rets)
    # risk must be nondecreasing in return along the efficient frontier
    assert (np.diff(risks[order]) >= -1e-7).all()
    # endpoints: min-risk and max-return portfolios
    exact_min = ConvexOptimizer(ctx, long_only).min_risk("volatility")
    assert np.isclose(risks.min(), exact_min.risk, rtol=1e-4)


def test_efficient_frontier_cvar(ctx, long_only):
    front = Frontier(ctx, long_only).efficient("cvar", n_points=10, alpha=0.05)
    assert len(front) >= 8
    assert "cvar(0.05)" in front.points.columns


def test_nsga2_front_covers_convex_frontier(ctx, long_only):
    """Every exact frontier point must be nearly matched by an NSGA-II point."""
    exact = Frontier(ctx, long_only).efficient("volatility", n_points=8)
    approx = Frontier(ctx, long_only).pareto(
        ["return", "volatility"], pop_size=150, n_gen=250, seed=5
    )
    a_ret = approx.points["return"].to_numpy()
    a_vol = approx.points["volatility"].to_numpy()
    vol_span = exact.points["volatility"].max() - exact.points["volatility"].min()
    ret_span = exact.points["return"].max() - exact.points["return"].min()
    for _, row in exact.points.iterrows():
        # NSGA point that is at least as good in one dim and close in the other
        close = (np.abs(a_ret - row["return"]) <= 0.10 * ret_span + 1e-12) & (
            a_vol <= row["volatility"] + 0.10 * vol_span + 1e-12
        )
        assert close.any(), f"no NSGA-II point near exact point {row.to_dict()}"


def test_nsga2_front_dominates_random_portfolios(ctx, long_only, rng):
    front = Frontier(ctx, long_only).pareto(
        ["return", "cvar"], pop_size=120, n_gen=200, seed=3
    )
    f_ret = front.points["return"].to_numpy()
    f_cvar = front.points["cvar(0.05)"].to_numpy()
    cvar = get_measure("cvar", alpha=0.05)
    dominated = 0
    trials = 100
    for _ in range(trials):
        w = rng.dirichlet(np.ones(ctx.n_assets))
        r, c = float(ctx.mu @ w), cvar.value(w, ctx)
        if ((f_ret >= r - 1e-10) & (f_cvar <= c + 1e-10)).any():
            dominated += 1
    assert dominated >= 0.9 * trials  # front weakly dominates ~all random portfolios


def test_nsga3_three_objectives(ctx, long_only):
    front = Frontier(ctx, long_only).pareto(
        ["return", "volatility", "cvar"],
        algo="nsga3",
        pop_size=100,
        n_gen=180,
        seed=9,
        n_partitions=8,
    )
    assert len(front) >= 8
    assert list(front.points.columns) == ["return", "volatility", "cvar(0.05)"]
    # weights all feasible
    w = front.weights.to_numpy()
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-8)
    assert (w >= -1e-10).all()


def test_knee_and_best_ratio_selectors(ctx, long_only):
    front = Frontier(ctx, long_only).efficient("volatility", n_points=15)
    k = front.knee()
    assert 0 <= k < len(front)
    s = front.best_ratio("return", "volatility", rf=0.0)
    # best-Sharpe frontier point should match the direct max-Sharpe solve closely
    exact = ConvexOptimizer(ctx, long_only).max_sharpe(rf=0.0)
    sharpe_front = front.points["return"][s] / front.points["volatility"][s]
    sharpe_exact = exact.expected_return / exact.risk
    assert sharpe_front >= 0.98 * sharpe_exact


def test_custom_callable_objective_in_pareto(ctx, long_only):
    """Plugin contract: a user callable participates in the Pareto search."""

    def herfindahl(w, ctx):  # concentration to minimize
        return float((np.asarray(w) ** 2).sum())

    front = Frontier(ctx, long_only).pareto(
        ["return", ("herfindahl", herfindahl)], pop_size=80, n_gen=100, seed=1
    )
    assert "herfindahl" in front.points.columns
    assert len(front) >= 5
    # least concentrated solution should approach equal weight (1/n = 0.2)
    assert front.points["herfindahl"].min() <= 0.21
