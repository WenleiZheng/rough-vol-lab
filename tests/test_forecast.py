import numpy as np
import pytest

from roughvol.forecast import evaluate_forecasts, rfsv_weights, simulate_fou


def test_rfsv_weights_sum_to_one_and_decay():
    w = rfsv_weights(0.15, 5.0, window=100)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    assert w[0] > w[10] > w[90]


def test_all_models_beat_the_unconditional_mean_at_short_horizon():
    x = simulate_fou(3000, 0.15, kappa=0.003, nu=0.3, mu=-4.5, rng=0)
    res = evaluate_forecasts(x, 1, 0.15)
    assert set(res) == {"naive", "mean", "AR(22)", "HAR", "RFSV"}
    for name in ("naive", "AR(22)", "HAR", "RFSV"):
        assert res[name] < res["mean"]
    assert res["AR(22)"] < res["naive"]


def test_noise_free_rfsv_close_to_har():
    x = simulate_fou(3000, 0.15, kappa=0.003, nu=0.3, mu=-4.5, rng=1)
    res = evaluate_forecasts(x, 5, 0.15)
    assert res["RFSV"] < 1.1 * res["HAR"]


def test_simulate_fou_reproducible():
    a = simulate_fou(200, 0.2, 0.01, 0.3, -4.0, rng=9)
    b = simulate_fou(200, 0.2, 0.01, 0.3, -4.0, rng=9)
    assert np.array_equal(a, b)
