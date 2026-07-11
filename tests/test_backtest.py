import numpy as np
import pandas as pd
import pytest

from quantfolio.backtest import WalkForward, deflated_sharpe_ratio, summary
from quantfolio.backtest.metrics import max_drawdown, probabilistic_sharpe_ratio
from quantfolio.constraints import Bounds, Budget
from quantfolio.context import PortfolioContext
from quantfolio.data import periodic_risk_free, to_returns
from quantfolio.optimize import ConvexOptimizer


def equal_weight(pit):
    n = pit.returns.shape[1]
    return pd.Series(1.0 / n, index=pit.returns.columns)


def min_variance_strategy(pit):
    ctx = PortfolioContext.from_returns(pit.returns)
    res = ConvexOptimizer(ctx, [Budget(1.0), Bounds(0.0, 1.0)]).min_risk("variance")
    return res.weights


@pytest.fixture(scope="module")
def weekly_full(prices):
    return to_returns(prices, "W")  # full panel WITH pre-inception NaNs


def test_no_look_ahead(small_returns):
    """Perturbing the future must not change weights decided before it."""
    wf_args = dict(estimation_window=52, rebalance_every=13)
    base = WalkForward(small_returns, **wf_args).run(equal_weight_recorder())
    cut = len(small_returns) // 2

    perturbed = small_returns.copy()
    perturbed.iloc[cut:] = perturbed.iloc[cut:].to_numpy() * -0.5 + 0.01
    pert = WalkForward(perturbed, **wf_args).run(equal_weight_recorder())

    cutoff_date = small_returns.index[cut]
    w_base = base.weights.loc[base.weights.index < cutoff_date]
    w_pert = pert.weights.loc[pert.weights.index < cutoff_date]
    pd.testing.assert_frame_equal(w_base, w_pert)


def equal_weight_recorder():
    def strat(pit):
        # depends on the data it can see: mean-return rank tilt (deterministic)
        mu = pit.returns.mean()
        tilt = mu.rank() / mu.rank().sum()
        return tilt

    return strat


def test_point_in_time_universe(weekly_full):
    wf = WalkForward(weekly_full, estimation_window=52, rebalance_every=13, min_history=52)
    res = wf.run(equal_weight, name="ew")
    w = res.weights
    # MTUM lists in 2013: earliest rebalances give it exactly zero weight
    early = w.loc[w.index < "2013-06-01", "MTUM"]
    late = w.loc[w.index > "2015-01-01", "MTUM"]
    assert len(early) > 0 and (early == 0.0).all()
    assert (late > 0).all()
    # but SPY participates from the very first rebalance (2011, not 2015)
    assert w.index[0].year == 2011
    assert (w["SPY"] > 0).all()


def test_drift_matches_manual_buy_and_hold(small_returns):
    # one rebalance, then pure drift: engine value must equal manual compounding
    sub = small_returns.iloc[:120]
    wf = WalkForward(sub, estimation_window=52, rebalance_every=10_000, cost_bps=0.0)
    res = wf.run(equal_weight, name="bh")

    n = sub.shape[1]
    hold = np.full(n, 1.0 / n)
    manual_value = []
    v = 1.0
    holdings = hold.copy()
    for t in range(52, len(sub)):
        holdings = holdings * (1 + sub.iloc[t].to_numpy())
        v = holdings.sum()
        manual_value.append(v)
    np.testing.assert_allclose(res.value.to_numpy(), manual_value, rtol=1e-12)


def test_costs_reduce_value_by_turnover(small_returns):
    wf0 = WalkForward(small_returns, estimation_window=52, rebalance_every=13, cost_bps=0.0)
    wf1 = WalkForward(small_returns, estimation_window=52, rebalance_every=13, cost_bps=25.0)
    strat = equal_weight_recorder()
    r0, r1 = wf0.run(strat), wf1.run(strat)
    assert r1.value.iloc[-1] < r0.value.iloc[-1]
    # first rebalance: turnover ~1 (cash -> invested), cost = 25bps * turnover
    assert np.isclose(r1.turnover.iloc[0], 1.0, atol=1e-9)
    assert np.isclose(r1.costs.iloc[0], 0.0025, atol=1e-10)
    # identical weight decisions (costs don't feed back into this strategy)
    pd.testing.assert_frame_equal(r0.weights, r1.weights)


def test_cash_earns_rf(small_returns):
    # strategy holds 50% cash; with high rf the cash leg must compound at rf
    rf = pd.Series(0.001, index=small_returns.index)  # 0.1% weekly

    def half_invested(pit):
        n = pit.returns.shape[1]
        return pd.Series(0.5 / n, index=pit.returns.columns)

    wf = WalkForward(small_returns, rf=rf, estimation_window=52, rebalance_every=10_000)
    res = wf.run(half_invested)
    wf0 = WalkForward(small_returns, rf=0.0, estimation_window=52, rebalance_every=10_000)
    res0 = wf0.run(half_invested)
    t = len(res.value)
    uplift = res.value.iloc[-1] - res0.value.iloc[-1]
    assert np.isclose(uplift, 0.5 * (1.001**t - 1), rtol=1e-2)


def test_full_integration_with_optimizer_and_rf(weekly_full, rf_percent):
    rf = periodic_risk_free(rf_percent, "W").reindex(weekly_full.index).fillna(0.0)
    wf = WalkForward(
        weekly_full.iloc[:300], rf=rf.iloc[:300],
        estimation_window=52, rebalance_every=13, cost_bps=10.0,
    )
    res = wf.run(min_variance_strategy, name="min_var")
    assert res.value.notna().all()
    assert (res.weights.sum(axis=1) <= 1.0 + 1e-6).all()
    m = res.metrics()
    for key in ("CAGR", "Sharpe", "Max Drawdown", "Avg Turnover", "PSR"):
        assert key in m.index and np.isfinite(m[key])


def test_metrics_hand_computed():
    idx = pd.date_range("2020-01-05", periods=4, freq="W")
    r = pd.Series([0.10, -0.05, 0.02, 0.03], index=idx)
    v = (1 + r).cumprod()
    assert np.isclose(max_drawdown(v), 0.05)
    psr = probabilistic_sharpe_ratio(r)
    assert 0.0 <= psr <= 1.0


def test_deflated_sharpe_penalizes_many_trials(rng):
    idx = pd.date_range("2015-01-04", periods=400, freq="W")
    good = pd.Series(rng.normal(0.003, 0.02, 400), index=idx)
    dsr1 = deflated_sharpe_ratio(good, n_trials=1)
    dsr100 = deflated_sharpe_ratio(good, n_trials=100)
    assert 0.0 <= dsr100 < dsr1 <= 1.0


def test_summary_table(small_returns):
    wf = WalkForward(small_returns, estimation_window=52, rebalance_every=13)
    table = summary({"ew": wf.run(equal_weight, "ew")})
    assert "Sharpe" in table.columns and len(table) == 1
