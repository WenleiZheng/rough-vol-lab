import numpy as np
import pytest

from roughvol.fbm import simulate_fbm
from roughvol.roughness import estimate_all, hurst_scaling, mean_estimates, structure_function, zeta


@pytest.mark.parametrize("H", [0.15, 0.5, 0.8])
def test_estimators_recover_hurst_on_fbm(H):
    paths = simulate_fbm(2000, H, T=2000, size=15, rng=3)
    for name, est in mean_estimates(paths).items():
        assert abs(est - H) < 0.03, name


def test_zeta_is_linear_in_q():
    x = simulate_fbm(3000, 0.3, T=3000, rng=4)[0]
    z = zeta(x, range(1, 21), [1.0, 2.0, 3.0])
    assert z[1] / z[0] == pytest.approx(2.0, rel=0.1)
    assert z[2] / z[0] == pytest.approx(3.0, rel=0.1)


def test_measurement_noise_biases_h_downwards():
    paths = simulate_fbm(2000, 0.3, T=2000, size=10, rng=5)
    noisy = paths + np.random.default_rng(6).standard_normal(paths.shape) * 3.0
    assert mean_estimates(noisy)["scaling"] < mean_estimates(paths)["scaling"] - 0.05


def test_structure_function_on_known_series():
    x = np.arange(10, dtype=float)
    assert structure_function(x, [1, 2], 2.0).tolist() == [1.0, 4.0]
    assert hurst_scaling(x, lags=[1, 2, 4]) == pytest.approx(1.0)
    assert set(estimate_all(x, lags=[1, 2, 4])) == {"scaling", "variogram", "absolute_moment"}
