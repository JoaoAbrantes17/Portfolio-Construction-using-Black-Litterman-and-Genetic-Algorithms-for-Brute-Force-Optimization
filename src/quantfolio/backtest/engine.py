"""Walk-forward, point-in-time backtesting.

Guarantees the original notebook's backtester lacked:

- **No look-ahead by construction**: the strategy callable receives a
  ``PITWindow`` sliced strictly BEFORE the rebalance date — it cannot see the
  period it will be evaluated on, and a test asserts that perturbing future
  data does not change past weights.
- **Point-in-time universe**: an asset is eligible at a rebalance only once it
  has ``min_history`` observations inside the estimation window. Late-listing
  assets (e.g. MTUM in 2013) enter the universe when their data exists instead
  of silently truncating the whole sample to the latest inception date.
- **Weight drift**: between rebalances holdings drift with returns
  (buy-and-hold); the old engine implicitly re-balanced to fixed weights weekly.
- **Cash and costs**: un-invested budget earns the per-period risk-free rate;
  linear transaction costs (bps on turnover) are charged at each rebalance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PITWindow:
    """Everything a strategy is allowed to know at a rebalance date."""

    date: pd.Timestamp
    returns: pd.DataFrame              # estimation window, eligible assets only, no NaN
    rf: float                          # per-period risk-free rate known at date
    w_prev: pd.Series                  # current drifted weights (eligible assets)
    extras: dict = field(default_factory=dict)   # e.g. factor returns slice


@dataclass
class BacktestResult:
    name: str
    value: pd.Series                   # portfolio value per period (after costs)
    returns: pd.Series                 # per-period portfolio returns (after costs)
    weights: pd.DataFrame              # target weights at each rebalance (full universe)
    turnover: pd.Series                # two-sided turnover at each rebalance
    costs: pd.Series                   # cost drag (fraction of value) at each rebalance
    rf: pd.Series                      # per-period risk-free series used

    def metrics(self, benchmark_returns: pd.Series | None = None, periods_per_year: int = 52):
        from .metrics import compute_metrics

        return compute_metrics(self, benchmark_returns, periods_per_year)


class WalkForward:
    def __init__(
        self,
        returns: pd.DataFrame,
        rf: pd.Series | float = 0.0,
        estimation_window: int = 52,
        rebalance_every: int = 13,
        min_history: int | None = None,
        cost_bps: float = 0.0,
        initial_value: float = 1.0,
        extras: dict[str, pd.DataFrame] | None = None,
    ):
        self.returns = returns
        self.rf = (
            rf.reindex(returns.index).fillna(0.0)
            if isinstance(rf, pd.Series)
            else pd.Series(float(rf), index=returns.index)
        )
        self.estimation_window = int(estimation_window)
        self.rebalance_every = int(rebalance_every)
        self.min_history = int(min_history if min_history is not None else estimation_window)
        if self.min_history > self.estimation_window:
            raise ValueError("min_history cannot exceed estimation_window")
        self.cost_bps = float(cost_bps)
        self.initial_value = float(initial_value)
        self.extras = extras or {}

    # ------------------------------------------------------------------ run
    def rebalance_dates(self) -> list[int]:
        return list(
            range(self.estimation_window, len(self.returns), self.rebalance_every)
        )

    def run(self, strategy, name: str = "strategy") -> BacktestResult:
        rets = self.returns
        idx = rets.index
        n = rets.shape[1]
        assets = list(rets.columns)
        rebalances = set(self.rebalance_dates())
        first = min(rebalances)

        holdings = np.zeros(n)            # value held per asset (currency units)
        cash = self.initial_value
        values, port_rets = [], []
        w_rows, turn_rows, cost_rows, reb_dates = [], [], [], []

        for t in range(first, len(rets)):
            value = holdings.sum() + cash

            if t in rebalances:
                window = rets.iloc[t - self.estimation_window : t]
                eligible = window.notna().sum() >= self.min_history
                elig_cols = [a for a in assets if eligible[a]]
                win = window[elig_cols].dropna()

                w_prev_full = holdings / value if value != 0 else np.zeros(n)
                w_prev = pd.Series(w_prev_full, index=assets)[elig_cols]

                pit = PITWindow(
                    date=idx[t],
                    returns=win,
                    rf=float(self.rf.iloc[t]),
                    w_prev=w_prev,
                    extras={
                        k: v.loc[v.index < idx[t]] for k, v in self.extras.items()
                    },
                )
                target = strategy(pit)
                w_new = pd.Series(0.0, index=assets)
                w_new.loc[list(target.index)] = np.asarray(target, dtype=float)

                turnover = float(np.abs(w_new.to_numpy() - w_prev_full).sum())
                cost = self.cost_bps / 1e4 * turnover
                value_after = value * (1.0 - cost)

                holdings = w_new.to_numpy() * value_after
                cash = value_after - holdings.sum()

                w_rows.append(w_new)
                turn_rows.append(turnover)
                cost_rows.append(cost)
                reb_dates.append(idx[t])
                value = value_after

            # apply period t returns (held assets drift, cash earns rf)
            r_t = np.nan_to_num(rets.iloc[t].to_numpy(dtype=float), nan=0.0)
            holdings = holdings * (1.0 + r_t)
            cash = cash * (1.0 + float(self.rf.iloc[t]))
            new_value = holdings.sum() + cash
            port_rets.append(new_value / value - 1.0)
            values.append(new_value)

        out_idx = idx[first:]
        return BacktestResult(
            name=name,
            value=pd.Series(values, index=out_idx, name=name),
            returns=pd.Series(port_rets, index=out_idx, name=name),
            weights=pd.DataFrame(w_rows, index=pd.Index(reb_dates, name="rebalance")),
            turnover=pd.Series(turn_rows, index=reb_dates),
            costs=pd.Series(cost_rows, index=reb_dates),
            rf=self.rf.iloc[first:],
        )
