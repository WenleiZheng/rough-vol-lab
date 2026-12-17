"""Rough Bergomi model: exact Gaussian simulation, European option prices, implied vol and ATM skew.

    dS_t / S_t = sqrt(V_t) dZ_t,   V_t = xi0 * exp(eta * Y_t - eta^2 / 2 * t^(2H))
    Y_t = sqrt(2H) * int_0^t (t - u)^(H - 1/2) dW_u,   Z = rho * W + sqrt(1 - rho^2) * W_perp

(Bayer, Friz, Gatheral 2016). Y and W are simulated jointly from their exact covariance
(McCrickerd and Pakkanen 2018), so the only error is the Euler step of log S.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import hyp2f1
from scipy.stats import norm


def volterra_cov_yy(s: np.ndarray, t: np.ndarray, H: float) -> np.ndarray:
    """Cov(Y_s, Y_t) for s <= t."""
    a = H + 0.5
    return 2 * H / a * s**a * t ** (H - 0.5) * hyp2f1(0.5 - H, 1.0, H + 1.5, s / t)


def volterra_cov_yw(t: np.ndarray, s: np.ndarray, H: float) -> np.ndarray:
    """Cov(Y_t, W_s)."""
    a = H + 0.5
    lag = np.clip(t - s, 0.0, None)
    return np.sqrt(2 * H) / a * (t**a - lag**a)


def joint_cov(n: int, T: float, H: float) -> np.ndarray:
    """Covariance of (Y_{t_1..t_n}, W_{t_1..t_n}) on the grid t_i = i T / n."""
    t = np.arange(1, n + 1) * (T / n)
    tt, ss = np.meshgrid(t, t, indexing="ij")
    lo, hi = np.minimum(tt, ss), np.maximum(tt, ss)
    syy = volterra_cov_yy(lo, hi, H)
    syw = volterra_cov_yw(tt, ss, H)
    sww = lo
    return np.block([[syy, syw], [syw.T, sww]])


def simulate_terminal(H, eta, rho, xi0, n, T, maturity_idx, n_paths, seed=0, chunk=20000):
    """Simulate S at grid indices `maturity_idx` (1-based step numbers); returns (n_paths, len(idx)).

    Antithetic pairs are used and each column is rescaled to have sample mean 1 (S is a martingale).
    """
    rng = np.random.default_rng(seed)
    dt = T / n
    chol = np.linalg.cholesky(joint_cov(n, T, H) + 1e-12 * np.eye(2 * n))
    t_grid = np.arange(0, n) * dt  # left points t_0..t_{n-1}
    out = []
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        half = (m + 1) // 2
        g = rng.standard_normal((half, 2 * n))
        g = np.concatenate([g, -g])[:m]
        yw = g @ chol.T
        y, w = yw[:, :n], yw[:, n:]
        dw = np.diff(np.concatenate([np.zeros((m, 1)), w], axis=1), axis=1)
        y_left = np.concatenate([np.zeros((m, 1)), y[:, :-1]], axis=1)
        v = xi0 * np.exp(eta * y_left - 0.5 * eta**2 * t_grid ** (2 * H))
        dw_perp = rng.standard_normal((m, n)) * np.sqrt(dt)
        dz = rho * dw + np.sqrt(1 - rho**2) * dw_perp
        logs = np.cumsum(-0.5 * v * dt + np.sqrt(v) * dz, axis=1)
        out.append(np.exp(logs[:, np.asarray(maturity_idx) - 1]))
        done += m
    s = np.concatenate(out)
    return s / s.mean(axis=0)


def bs_call(k: float, total_var: float) -> float:
    """Black-Scholes call with S0 = 1, strike exp(k), zero rates; total_var = sigma^2 * T."""
    sd = np.sqrt(total_var)
    d1 = (-k + 0.5 * total_var) / sd
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sd)


def implied_vol(call_price: float, k: float, T: float) -> float:
    """Black-Scholes implied vol of a call (S0 = 1, strike exp(k)); nan if no solution."""
    intrinsic = max(1.0 - np.exp(k), 0.0)
    if not intrinsic < call_price < 1.0:
        return float("nan")
    try:
        tv = brentq(lambda v: bs_call(k, v) - call_price, 1e-10, 25.0)
    except ValueError:
        return float("nan")
    return float(np.sqrt(tv / T))


def smile(s_T: np.ndarray, T: float, ks) -> np.ndarray:
    """Implied vols at log-strikes ks. OTM options are priced (puts below spot) and converted by parity."""
    out = []
    for k in ks:
        strike = np.exp(k)
        if k >= 0:
            c = np.maximum(s_T - strike, 0.0).mean()
        else:
            c = np.maximum(strike - s_T, 0.0).mean() + 1.0 - strike
        out.append(implied_vol(c, k, T))
    return np.array(out)


def atm_skew(s_T: np.ndarray, T: float, delta: float = 0.03) -> float:
    """Central difference d(implied vol) / dk at k = 0."""
    lo, hi = smile(s_T, T, [-delta, delta])
    return (hi - lo) / (2 * delta)


def fit_skew_exponent(maturities, skews) -> float:
    """Slope of log|skew| on log T. Rough models predict H - 1/2 (a classical diffusion gives 0)."""
    x, y = np.log(maturities), np.log(np.abs(skews))
    return float(np.polyfit(x, y, 1)[0])
