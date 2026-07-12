import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from quantfolio.backtest import WalkForward
from quantfolio.constraints import Bounds, Budget
from quantfolio.context import PortfolioContext
from quantfolio.optimize import Frontier
from quantfolio.plotting import (
    plot_drawdown,
    plot_frontier,
    plot_parallel,
    plot_weights_over_time,
    tearsheet,
)


@pytest.fixture(scope="module")
def front(small_returns):
    ctx = PortfolioContext.from_returns(small_returns)
    return Frontier(ctx, [Budget(1.0), Bounds(0.0, 1.0)]).efficient("volatility", n_points=8)


def test_frontier_and_parallel_plots(front):
    assert plot_frontier(front) is not None
    assert plot_parallel(front) is not None


def test_backtest_plots_and_tearsheet(small_returns):
    def ew(pit):
        n = pit.returns.shape[1]
        return pd.Series(1.0 / n, index=pit.returns.columns)

    res = WalkForward(small_returns, estimation_window=52, rebalance_every=13).run(ew, "ew")
    assert plot_weights_over_time(res.weights) is not None
    assert plot_drawdown(res.value) is not None
    fig, table = tearsheet({"ew": res})
    assert fig is not None and "Sharpe" in table.columns
