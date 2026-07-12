"""Matplotlib helpers: frontiers (2D/3D/parallel-coordinates), weights, tearsheet."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_frontier(front, ax=None, mark_knee: bool = True, mark_best_ratio: bool = True, rf: float = 0.0):
    """2-objective ParetoFront scatter/line with knee and best-ratio markers."""
    if front.points.shape[1] != 2:
        raise ValueError("plot_frontier expects a 2-objective front; use plot_parallel for 3+")
    xcol, ycol = front.points.columns[1], front.points.columns[0]
    x, y = front.points[xcol], front.points[ycol]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    order = np.argsort(x.to_numpy())
    ax.plot(x.to_numpy()[order], y.to_numpy()[order], "-o", ms=4, lw=1.2, alpha=0.8)
    if mark_knee:
        k = front.knee()
        ax.scatter(x.iloc[k], y.iloc[k], marker="D", s=90, zorder=5, label="knee")
    if mark_best_ratio and "return" in front.points.columns:
        s = front.best_ratio("return", xcol, rf=rf)
        ax.scatter(x.iloc[s], y.iloc[s], marker="*", s=180, zorder=5, label="best ratio")
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_title("Efficient frontier")
    ax.legend()
    return ax


def plot_front_3d(front, ax=None):
    """3-objective non-dominated set as a 3D scatter."""
    if front.points.shape[1] != 3:
        raise ValueError("plot_front_3d expects exactly 3 objectives")
    cols = list(front.points.columns)
    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(projection="3d")
    pts = front.points.to_numpy()
    sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 0], cmap="viridis", s=25)
    ax.set_xlabel(cols[0])
    ax.set_ylabel(cols[1])
    ax.set_zlabel(cols[2])
    plt.colorbar(sc, ax=ax, shrink=0.6, label=cols[0])
    ax.set_title("Pareto front (3 objectives)")
    return ax


def plot_parallel(front, ax=None):
    """Parallel-coordinates view of a front with any number of objectives."""
    z = front._normalized()
    cols = list(front.points.columns)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))
    for row in z:
        ax.plot(range(len(cols)), row, alpha=0.35, lw=1)
    k = front.knee()
    ax.plot(range(len(cols)), z[k], color="black", lw=2.5, label="knee")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_ylabel("normalized objective (0 = best)")
    ax.set_title("Pareto front — parallel coordinates")
    ax.legend()
    return ax


def plot_weights_over_time(weights: pd.DataFrame, ax=None, title: str = "Weights over time"):
    """Stacked area of rebalance weights (long-only) or line plot when shorts exist."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    if (weights.to_numpy() < -1e-9).any():
        weights.plot(ax=ax, lw=1.2)
    else:
        weights.plot.area(ax=ax, stacked=True, alpha=0.8, lw=0)
    ax.set_ylabel("weight")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    return ax


def plot_drawdown(value: pd.Series, ax=None):
    dd = 1.0 - value / value.cummax()
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(dd.index, -dd, 0, alpha=0.6)
    ax.set_ylabel("drawdown")
    ax.set_title(f"Drawdown (max {dd.max():.1%})")
    return ax


def tearsheet(results: dict, benchmark: pd.Series | None = None, periods_per_year: int = 52):
    """Value curves + drawdowns + metrics table for a dict of BacktestResults."""
    from .backtest.metrics import summary

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for name, res in results.items():
        axes[0].plot(res.value / res.value.iloc[0], label=name, lw=1.4)
        dd = 1.0 - res.value / res.value.cummax()
        axes[1].plot(dd.index, -dd, lw=1.0, alpha=0.8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("growth of 1 (log)")
    axes[0].legend()
    axes[1].set_ylabel("drawdown")
    fig.suptitle("Walk-forward backtest")
    fig.tight_layout()
    return fig, summary(results, benchmark, periods_per_year)
