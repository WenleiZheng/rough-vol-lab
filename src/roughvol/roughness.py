"""Measuring roughness of a log-volatility series (Gatheral, Jaisson, Rosenbaum 2018).

For x_t = log sigma_t the scaling  m(q, D) = mean |x_{t+D} - x_t|^q  ~  D^(zeta_q)  with zeta_q = q H
holds under a rough fractional model. Three estimators are provided so they can be compared.
"""

from __future__ import annotations

import numpy as np


def structure_function(x: np.ndarray, lags, q: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.array([np.mean(np.abs(x[lag:] - x[:-lag]) ** q) for lag in lags])


def zeta(x: np.ndarray, lags, qs) -> np.ndarray:
    """Scaling exponents zeta_q: slope of log m(q, D) on log D."""
    lx = np.log(np.asarray(lags, dtype=float))
    return np.array([np.polyfit(lx, np.log(structure_function(x, lags, q)), 1)[0] for q in qs])


def hurst_scaling(x, lags=range(1, 31), qs=(0.5, 1.0, 1.5, 2.0, 3.0)) -> float:
    """Multi-moment estimator: regress zeta_q on q through the origin, H = slope."""
    qs = np.asarray(qs, dtype=float)
    z = zeta(x, lags, qs)
    return float(qs @ z / (qs @ qs))


def hurst_variogram(x, lags=range(1, 31)) -> float:
    """q = 2 only: E (x_{t+D} - x_t)^2 ~ D^(2H)."""
    lx = np.log(np.asarray(lags, dtype=float))
    return float(np.polyfit(lx, np.log(structure_function(x, lags, 2.0)), 1)[0] / 2)


def hurst_absolute_moment(x, lags=range(1, 31)) -> float:
    """q = 1 only: E |x_{t+D} - x_t| ~ D^H (more robust to outliers than the variogram)."""
    lx = np.log(np.asarray(lags, dtype=float))
    return float(np.polyfit(lx, np.log(structure_function(x, lags, 1.0)), 1)[0])


def estimate_all(x, lags=range(1, 31)) -> dict:
    return {
        "scaling": hurst_scaling(x, lags),
        "variogram": hurst_variogram(x, lags),
        "absolute_moment": hurst_absolute_moment(x, lags),
    }


def mean_estimates(paths: np.ndarray, **kw) -> dict:
    """Average of each estimator over the rows of `paths`."""
    est = [estimate_all(p, **kw) for p in paths]
    return {k: float(np.mean([e[k] for e in est])) for k in est[0]}
