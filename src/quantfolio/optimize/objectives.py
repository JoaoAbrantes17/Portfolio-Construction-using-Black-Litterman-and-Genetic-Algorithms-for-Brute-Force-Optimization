"""Objective resolution shared by the evolutionary engine and Pareto frontiers.

An objective spec is any of:
- ``"return"``                     -> maximize expected return (minimized as -mu'w)
- a registered risk measure name   -> minimized (params via get_measure)
- a RiskMeasure instance           -> minimized
- ``("label", callable)``          -> callable(w, ctx) minimized
- a bare callable                  -> minimized, labelled by __name__
"""

from __future__ import annotations

import numpy as np

from ..risk import RiskMeasure, get_measure


def resolve_objective(spec, **params):
    """Return (label, fn) with fn(w, ctx) -> float to be MINIMIZED."""
    if spec == "return":
        return "return", lambda w, ctx: -float(ctx.mu @ np.asarray(w, dtype=float))
    if isinstance(spec, RiskMeasure):
        return spec.label(), spec.value
    if isinstance(spec, str):
        m = get_measure(spec, **params)
        return m.label(), m.value
    if isinstance(spec, tuple) and len(spec) == 2 and callable(spec[1]):
        return str(spec[0]), spec[1]
    if callable(spec):
        return getattr(spec, "__name__", "objective"), spec
    raise TypeError(f"Cannot resolve objective spec: {spec!r}")


def objective_display_value(label: str, value: float) -> float:
    """Flip minimized '-return' back to +return for reporting."""
    return -value if label == "return" else value
