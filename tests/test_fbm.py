import numpy as np
import pytest

from roughvol.fbm import fgn_autocov, simulate_fbm, simulate_fgn


@pytest.mark.parametrize("H", [0.1, 0.5, 0.8])
def test_fgn_covariance_matches_theory(H):
    x = simulate_fgn(128, H, size=20000, rng=1)
    gamma = fgn_autocov(3, H)
    assert abs(x.var() - 1.0) < 0.03
    for lag in (1, 2):
        emp = np.mean(x[:, lag:] * x[:, :-lag])
        assert abs(emp - gamma[lag]) < 0.03


def test_fbm_variance_scales_as_t_2H():
    H, T = 0.3, 2.0
    w = simulate_fbm(100, H, T=T, size=20000, rng=2)
    assert w[:, 0].tolist() == [0.0] * 20000
    assert abs(w[:, -1].var() / T ** (2 * H) - 1) < 0.05


def test_h_out_of_range():
    with pytest.raises(ValueError):
        simulate_fgn(10, 1.2)
