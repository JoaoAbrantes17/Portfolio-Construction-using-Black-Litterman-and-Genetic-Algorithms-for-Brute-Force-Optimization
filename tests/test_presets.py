import numpy as np
import pytest

from quantfolio.context import PortfolioContext
from quantfolio.optimize import ConvexOptimizer
from quantfolio.optimize.presets import (
    dollar_neutral,
    long_only,
    long_short,
    market_neutral,
    smart_beta,
)
from quantfolio.risk import tracking_error


@pytest.fixture(scope="module")
def ctx(small_returns):
    n = small_returns.shape[1]
    # betas vs SPY (first column) from a simple regression
    x = small_returns.to_numpy()
    spy = x[:, 0]
    betas = np.array([np.cov(x[:, i], spy)[0, 1] / spy.var() for i in range(n)])
    return PortfolioContext.from_returns(
        small_returns, w_benchmark=np.full(n, 1.0 / n), betas=betas
    )


def test_long_only_properties(ctx):
    res = ConvexOptimizer(ctx, long_only(max_weight=0.5)).max_sharpe(rf=0.0)
    w = res.weights.to_numpy()
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert (w >= -1e-8).all() and (w <= 0.5 + 1e-8).all()


def test_long_short_gross_and_net(ctx):
    res = ConvexOptimizer(ctx, long_short(max_gross=1.6, max_weight=0.4)).max_sharpe(rf=0.0)
    w = res.weights.to_numpy()
    assert np.isclose(w.sum(), 1.0, atol=1e-6)          # net fully invested
    assert np.abs(w).sum() <= 1.6 + 1e-6                # 130/30-style leverage cap
    assert (np.abs(w) <= 0.4 + 1e-8).all()


def test_dollar_neutral_properties(ctx):
    res = ConvexOptimizer(ctx, dollar_neutral(gross=2.0, max_weight=0.5)).max_return()
    w = res.weights.to_numpy()
    assert np.isclose(w.sum(), 0.0, atol=1e-6)          # zero net
    assert np.abs(w).sum() <= 2.0 + 1e-6
    assert np.abs(w).sum() > 1.0                        # actually uses the book


def test_market_neutral_kills_beta(ctx):
    res = ConvexOptimizer(
        ctx, market_neutral(ctx.betas, gross=2.0, max_weight=0.5)
    ).max_return()
    w = res.weights.to_numpy()
    assert np.isclose(w.sum(), 0.0, atol=1e-6)
    assert np.isclose(ctx.betas @ w, 0.0, atol=1e-6)    # beta-neutral
    # sanity: a plain dollar-neutral max-return book is NOT beta-neutral here
    res_dn = ConvexOptimizer(ctx, dollar_neutral(gross=2.0, max_weight=0.5)).max_return()
    assert abs(ctx.betas @ res_dn.weights.to_numpy()) > 1e-3


def test_smart_beta_tilts_and_te_cap(ctx, small_returns):
    n = ctx.n_assets
    loadings = np.column_stack([ctx.betas, np.eye(n)[:, 1]])  # [beta, TLT indicator]
    cons = smart_beta(
        loadings,
        tilt_lower=[0.9, 0.10],   # keep beta ~1, at least 10% in TLT "factor"
        tilt_upper=[1.1, 0.60],
        max_weight=0.6,
        te_cap=0.05,
    )
    res = ConvexOptimizer(ctx, cons).max_sharpe(rf=0.0)
    w = res.weights.to_numpy()
    expo = loadings.T @ w
    assert 0.9 - 1e-6 <= expo[0] <= 1.1 + 1e-6
    assert 0.10 - 1e-6 <= expo[1] <= 0.60 + 1e-6
    assert tracking_error().value(w, ctx) <= 0.05 + 1e-6
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert (w >= -1e-8).all()
