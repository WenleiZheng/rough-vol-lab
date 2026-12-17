"""Forecasting log realized volatility: naive, AR, HAR and the rough-fractional (RFSV) predictor.

RFSV predictor (Gatheral, Jaisson, Rosenbaum 2018, eq. 5.1): for a fractional Brownian motion W^H,
    E[W_{t+D} | F_t] = cos(pi H) / pi * D^(H+1/2) * int_{-inf}^t W_s / ((t - s + D) (t - s)^(H+1/2)) ds.
The kernel integrates to 1, so we discretise it over the last `window` observations and renormalise.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def rfsv_weights(H: float, horizon: float, window: int = 250) -> np.ndarray:
    """Weights of the lags 0..window-1 (lag k covers u in [k - 1/2, k + 1/2], lag 0 covers [0, 1/2])."""
    c = np.cos(np.pi * H) / np.pi * horizon ** (H + 0.5)

    def kernel(u):
        return c / ((u + horizon) * u ** (H + 0.5))

    w = np.empty(window)
    for k in range(window):
        lo, hi = max(k - 0.5, 0.0), k + 0.5
        w[k] = quad(kernel, lo, hi)[0]
    return w / w.sum()


def _lagged(x: np.ndarray, lags: int) -> np.ndarray:
    """Row t holds x_t, x_{t-1}, ..., x_{t-lags+1}; rows start at t = lags - 1."""
    n = len(x)
    return np.column_stack([x[lags - 1 - j : n - j] for j in range(lags)])


def _har_features(x: np.ndarray) -> tuple[np.ndarray, int]:
    lag = _lagged(x, 22)
    feats = np.column_stack([lag[:, 0], lag[:, :5].mean(axis=1), lag.mean(axis=1)])
    return feats, 21  # first usable t


def _ols_fit(features: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = np.column_stack([np.ones(len(features)), features])
    return np.linalg.lstsq(a, y, rcond=None)[0]


def _ols_predict(beta: np.ndarray, features: np.ndarray) -> np.ndarray:
    return beta[0] + features @ beta[1:]


def evaluate_forecasts(
    y: np.ndarray,
    h: int,
    H: float,
    target: np.ndarray | None = None,
    train_frac: float = 0.6,
    ar_lags: int = 22,
    window: int = 250,
) -> dict:
    """Out-of-sample MSE of h-step-ahead forecasts of x_{t+h}, models fitted on the first `train_frac` of the sample.

    y is the observed log-vol series (possibly noisy); `target` is what is scored (default y; use the latent
    series in simulations to see the noise-free error). Returns {model: mse}.
    """
    y = np.asarray(y, dtype=float)
    target = y if target is None else np.asarray(target, dtype=float)
    n = len(y)
    split = int(train_frac * n)
    start = max(window, 22) - 1

    # all forecast origins t in [start, n - h - 1]; target is x_{t+h}
    origins = np.arange(start, n - h)
    goal = target[origins + h]
    train = origins < split - h
    test = ~train & (origins >= split)

    mu = y[:split].mean()
    preds = {"naive": y[origins], "mean": np.full(len(origins), mu)}

    lag_ar = _lagged(y, ar_lags)  # row i <-> t = ar_lags - 1 + i
    ar_x = lag_ar[origins - (ar_lags - 1)]
    beta = _ols_fit(ar_x[train], goal[train])
    preds[f"AR({ar_lags})"] = _ols_predict(beta, ar_x)

    har_x, first = _har_features(y)
    har_x = har_x[origins - first]
    beta = _ols_fit(har_x[train], goal[train])
    preds["HAR"] = _ols_predict(beta, har_x)

    w = rfsv_weights(H, float(h), window)
    lag_w = _lagged(y, window)[origins - (window - 1)]
    preds["RFSV"] = mu + (lag_w - mu) @ w

    return {name: float(np.mean((p[test] - goal[test]) ** 2)) for name, p in preds.items()}


def simulate_fou(n: int, H: float, kappa: float, nu: float, mu: float, rng=None) -> np.ndarray:
    """Fractional OU log-vol: dx = kappa (mu - x) dt + nu dB^H, Euler scheme with dt = 1 (one day)."""
    from .fbm import simulate_fgn

    rng = np.random.default_rng(rng)
    burn = 500
    inc = simulate_fgn(n + burn, H, size=1, rng=rng)[0]
    x = np.empty(n + burn)
    x[0] = mu
    for i in range(1, n + burn):
        x[i] = x[i - 1] + kappa * (mu - x[i - 1]) + nu * inc[i]
    return x[burn:]
