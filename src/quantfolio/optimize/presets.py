"""Allocation templates: named ConstraintSet builders for common mandates.

Each preset returns a plain list of Constraint objects — compose freely with
extra constraints and pass to any engine. Nothing here is special-cased inside
the optimizers.
"""

from __future__ import annotations

import numpy as np

from ..constraints import (
    BetaExposure,
    Bounds,
    Budget,
    FactorExposure,
    GrossExposure,
    MeasureBound,
    Soft,
)


def long_only(max_weight: float = 1.0, min_weight: float = 0.0) -> list:
    """Fully invested, no shorting: sum(w)=1, 0 <= w <= max_weight."""
    return [Budget(1.0), Bounds(min_weight, max_weight)]


def long_short(
    max_gross: float = 1.6,
    max_weight: float = 0.30,
    min_weight: float | None = None,
) -> list:
    """Net 100% invested with leverage: sum(w)=1, sum|w| <= max_gross.

    Default 1.6 gross = a classic 130/30 book. Per-asset bounds symmetric unless
    ``min_weight`` given.
    """
    lo = -max_weight if min_weight is None else min_weight
    return [Budget(1.0), GrossExposure(max_gross), Bounds(lo, max_weight)]


def dollar_neutral(gross: float = 2.0, max_weight: float = 0.25) -> list:
    """Zero net exposure: sum(w)=0, sum|w| <= gross (2.0 = 100 long / 100 short)."""
    return [Budget(0.0), GrossExposure(gross), Bounds(-max_weight, max_weight)]


def market_neutral(
    betas,
    gross: float = 2.0,
    max_weight: float = 0.25,
    beta_band: float = 0.0,
) -> list:
    """Dollar-neutral AND beta-neutral: sum(w)=0, beta'w = 0 (± band), gross cap."""
    return dollar_neutral(gross, max_weight) + [
        BetaExposure(target=0.0, betas=np.asarray(betas, dtype=float), band=beta_band)
    ]


def smart_beta(
    loadings,
    tilt_lower,
    tilt_upper,
    max_weight: float = 0.15,
    te_cap: float | None = None,
    soft_tilts: float | None = None,
) -> list:
    """Long-only with factor tilt bands: tilt_lower <= B'w <= tilt_upper.

    ``soft_tilts``: if given, the tilt bands become soft with that penalty gamma
    (mandate leans toward the tilts instead of failing when they bind).
    ``te_cap``: optional tracking-error cap vs ctx.w_benchmark (hard).
    """
    mode = "hard" if soft_tilts is None else Soft(gamma=float(soft_tilts))
    cons = long_only(max_weight=max_weight) + [
        FactorExposure(lower=tilt_lower, upper=tilt_upper, loadings=loadings, mode=mode)
    ]
    if te_cap is not None:
        cons.append(MeasureBound("relative", cap=float(te_cap), inner="volatility"))
    return cons
