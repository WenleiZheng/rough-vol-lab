import numpy as np
import pytest
from scipy.integrate import quad

from roughvol.rbergomi import (
    atm_skew,
    bs_call,
    fit_skew_exponent,
    implied_vol,
    joint_cov,
    simulate_terminal,
    volterra_cov_yw,
    volterra_cov_yy,
)


@pytest.mark.parametrize("H,s,t", [(0.1, 0.1, 0.5), (0.3, 0.3, 0.9), (0.1, 0.2, 0.2)])
def test_covariance_closed_forms_match_quadrature(H, s, t):
    num = quad(lambda u: 2 * H * (t - u) ** (H - 0.5) * (s - u) ** (H - 0.5), 0, s, limit=200)[0]
    assert volterra_cov_yy(np.array(s), np.array(t), H) == pytest.approx(num, rel=1e-6)
    num_yw = quad(lambda u: np.sqrt(2 * H) * (t - u) ** (H - 0.5), 0, s)[0]
    assert volterra_cov_yw(np.array(t), np.array(s), H) == pytest.approx(num_yw, rel=1e-8)


def test_joint_covariance_is_psd_and_var_is_t_2H():
    H, n = 0.1, 40
    c = joint_cov(n, 1.0, H)
    assert np.linalg.eigvalsh(c).min() > -1e-9
    assert c[n - 1, n - 1] == pytest.approx(1.0, rel=1e-9)  # Var Y_1 = 1


def test_implied_vol_inverts_black_scholes():
    sigma, T, k = 0.23, 0.5, 0.05
    assert implied_vol(bs_call(k, sigma**2 * T), k, T) == pytest.approx(sigma, rel=1e-6)
    assert np.isnan(implied_vol(0.0, 0.5, 1.0))


def test_martingale_and_skew_ordering():
    idx = [5, 20]
    kw = dict(eta=1.9, rho=-0.9, xi0=0.235**2, n=40, T=1.0, maturity_idx=idx, n_paths=40000, seed=5)
    rough = simulate_terminal(0.1, **kw)
    classic = simulate_terminal(0.5, **kw)
    assert rough.mean(axis=0) == pytest.approx([1.0, 1.0])
    sk_rough = [atm_skew(rough[:, i], t) for i, t in enumerate([0.125, 0.5])]
    sk_classic = [atm_skew(classic[:, i], t) for i, t in enumerate([0.125, 0.5])]
    assert max(sk_rough + sk_classic) < 0  # negative correlation -> downward smile
    assert abs(sk_rough[0]) > 1.4 * abs(sk_classic[0])  # rough models: much steeper short-dated skew
    assert abs(sk_rough[0]) > abs(sk_rough[1])  # and a skew that decays with maturity


def test_fit_exponent_recovers_power_law():
    T = np.array([0.05, 0.1, 0.2, 0.4])
    assert fit_skew_exponent(T, -0.3 * T**-0.4) == pytest.approx(-0.4)
