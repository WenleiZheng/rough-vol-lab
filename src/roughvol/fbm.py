"""Exact simulation of fractional Gaussian noise and fractional Brownian motion (circulant embedding)."""

from __future__ import annotations

import numpy as np


def fgn_autocov(n: int, H: float) -> np.ndarray:
    """Autocovariance of unit-step fractional Gaussian noise at lags 0..n."""
    k = np.arange(n + 1, dtype=float)
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def simulate_fgn(n: int, H: float, size: int = 1, rng=None) -> np.ndarray:
    """Draw `size` independent paths of n unit-step fGn increments, shape (size, n).

    Circulant embedding (Davies-Harte): the covariance matrix is embedded in a
    2n x 2n circulant matrix C and C^(1/2) z is computed with FFTs. The law is exact.
    """
    if not 0 < H < 1:
        raise ValueError("H must be in (0, 1)")
    rng = np.random.default_rng(rng)
    gamma = fgn_autocov(n, H)
    row = np.concatenate([gamma, gamma[-2:0:-1]])
    lam = np.fft.fft(row).real
    if lam.min() < -1e-8:
        raise ValueError("circulant embedding is not non-negative definite")
    lam = np.clip(lam, 0.0, None)
    z = rng.standard_normal((size, 2 * n))
    x = np.fft.ifft(np.sqrt(lam) * np.fft.fft(z, axis=-1), axis=-1).real
    return x[:, :n]


def simulate_fbm(n: int, H: float, T: float = 1.0, size: int = 1, rng=None) -> np.ndarray:
    """Fractional Brownian motion on n steps of [0, T]; shape (size, n + 1), first column 0."""
    inc = simulate_fgn(n, H, size=size, rng=rng) * (T / n) ** H
    return np.concatenate([np.zeros((size, 1)), np.cumsum(inc, axis=1)], axis=1)
