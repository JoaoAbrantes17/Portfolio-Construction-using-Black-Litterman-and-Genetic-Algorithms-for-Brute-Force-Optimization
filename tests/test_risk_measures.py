import numpy as np
import pytest

from quantfolio.context import PortfolioContext
from quantfolio.risk import (
    MEASURES,
    CVaR,
    Relative,
    VaR,
    ctev,
    get_measure,
    tracking_error,
)

W0 = np.array([0.3, 0.2, 0.2, 0.15, 0.15])


@pytest.fixture(scope="module")
def ctx(small_returns):
    return PortfolioContext.from_returns(small_returns)


@pytest.fixture(scope="module")
def ctx_bench(small_returns):
    n = small_returns.shape[1]
    return PortfolioContext.from_returns(small_returns, w_benchmark=np.full(n, 1.0 / n))


def _cvx_value_at(measure, w0, ctx) -> float:
    """Solve min expr s.t. w == w0 — pins the epigraph at a fixed portfolio."""
    import cvxpy as cp

    w = cp.Variable(ctx.n_assets)
    expr, cons = measure.cvx(w, ctx)
    prob = cp.Problem(cp.Minimize(expr), cons + [w == w0])
    prob.solve(solver=cp.CLARABEL)
    assert prob.status == "optimal", prob.status
    return float(expr.value)


CONVEX_SPECS = [
    ("variance", {}),
    ("volatility", {}),
    ("mad", {}),
    ("semi_deviation", {}),
    ("worst_realization", {}),
    ("cvar", {"alpha": 0.05}),
    ("evar", {"alpha": 0.05}),
    ("max_drawdown", {}),
    ("cdar", {"alpha": 0.05}),
]


@pytest.mark.parametrize("name,params", CONVEX_SPECS)
def test_cvx_formulation_matches_numpy_value(ctx, name, params):
    m = get_measure(name, **params)
    ours = m.value(W0, ctx)
    via_cvx = _cvx_value_at(m, W0, ctx)
    assert np.isclose(via_cvx, ours, rtol=2e-5, atol=1e-8), (name, ours, via_cvx)


def test_riskfolio_parity_scenario_measures(ctx, small_returns):
    import riskfolio as rp

    r = (small_returns.to_numpy() @ W0).reshape(-1, 1)
    checks = {
        "mad": rp.MAD(r),
        "semi_deviation": rp.SemiDeviation(r),
        "cvar": rp.CVaR_Hist(r, alpha=0.05),
        "evar": rp.EVaR_Hist(r, alpha=0.05)[0],
        "worst_realization": rp.WR(r),
        "max_drawdown": rp.MDD_Abs(r),
        "cdar": rp.CDaR_Abs(r, alpha=0.05),
        "var": rp.VaR_Hist(r, alpha=0.05),
    }
    with_alpha = {"cvar", "evar", "cdar", "var"}
    for name, theirs in checks.items():
        params = {"alpha": 0.05} if name in with_alpha else {}
        ours = get_measure(name, **params).value(W0, ctx)
        assert np.isclose(ours, float(theirs), rtol=2e-3), (name, ours, float(theirs))


def test_probability_weighting_changes_measures(ctx, small_returns):
    t = len(small_returns)
    p_tail = np.ones(t)
    p_tail[-100:] = 3.0  # overweight the recent past
    ctx_p = PortfolioContext.from_returns(small_returns, p=p_tail)
    for name in ("mad", "cvar", "semi_deviation"):
        base = get_measure(name).value(W0, ctx)
        tilted = get_measure(name).value(W0, ctx_p)
        assert not np.isclose(base, tilted), name


def test_var_is_quantile(ctx):
    v = VaR(alpha=0.05).value(W0, ctx)
    losses = -(ctx.x @ W0)
    assert np.isclose(v, np.quantile(losses, 0.95, method="higher"), atol=1e-9)


def test_cvar_dominates_var_and_scales(ctx):
    var = VaR(0.05).value(W0, ctx)
    cvar = CVaR(0.05).value(W0, ctx)
    assert cvar >= var
    # positive homogeneity of degree 1
    assert np.isclose(CVaR(0.05).value(2 * W0, ctx), 2 * cvar, rtol=1e-10)


def test_relative_wrapper_tev_and_ctev(ctx_bench):
    te = tracking_error().value(W0, ctx_bench)
    active = W0 - ctx_bench.w_benchmark
    expected = float(np.sqrt(active @ ctx_bench.sigma @ active))
    assert np.isclose(te, expected, rtol=1e-12)

    c = ctev(alpha=0.05)
    ours = c.value(W0, ctx_bench)
    inner = CVaR(0.05).value(active, ctx_bench)
    assert np.isclose(ours, inner, rtol=1e-12)
    # the epigraph of the relative measure is exact too
    via_cvx = _cvx_value_at(c, W0, ctx_bench)
    assert np.isclose(via_cvx, ours, rtol=2e-5)


def test_relative_at_benchmark_is_zero(ctx_bench):
    assert np.isclose(tracking_error().value(ctx_bench.w_benchmark, ctx_bench), 0.0, atol=1e-12)


def test_registry_contains_all_and_resolves():
    for name in ("variance", "volatility", "mad", "semi_deviation", "worst_realization",
                 "var", "cvar", "evar", "max_drawdown", "cdar", "relative"):
        assert name in MEASURES
    m = get_measure("relative", inner="cvar", alpha=0.10)
    assert isinstance(m, Relative)
    assert m.label() == "relative[cvar(0.1)]"
