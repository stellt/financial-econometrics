import numpy as np
import pytest

from finmetrics import arma


def test_acf_pacf_ar1():
    y = arma.simulate(20000, 0.0, [0.5], [], 1.0, seed=1)
    r = arma.acf(y, 5)
    assert r[0] == pytest.approx(0.5, abs=0.02)
    assert r[1] == pytest.approx(0.25, abs=0.03)
    pc = arma.pacf(r)
    assert pc[0] == pytest.approx(r[0])
    assert np.all(np.abs(pc[1:]) < 0.03)


def test_ljung_box_white_noise_not_rejected():
    y = np.random.default_rng(3).standard_normal(2000)
    _, p = arma.ljung_box(arma.acf(y, 12), len(y))
    assert p > 0.01


def test_kalman_matches_closed_form_ar1():
    # exact AR(1) likelihood: stationary first obs + conditional terms
    mu, phi, s2 = 0.3, 0.6, 1.5
    y = arma.simulate(300, mu, [phi], [], s2, seed=2)
    ll, _ = arma.kalman(y, mu, [phi], [], s2)
    v0 = s2 / (1 - phi**2)
    x = y - mu
    exact = -0.5 * (np.log(2 * np.pi * v0) + x[0] ** 2 / v0)
    e = x[1:] - phi * x[:-1]
    exact += -0.5 * np.sum(np.log(2 * np.pi * s2) + e**2 / s2)
    assert ll == pytest.approx(exact, rel=1e-10)


def test_kalman_matches_dense_gaussian_ma1():
    from scipy.stats import multivariate_normal

    mu, th, s2 = -0.1, 0.4, 2.0
    y = arma.simulate(60, mu, [], [th], s2, seed=4)
    T = len(y)
    S = np.zeros((T, T))
    np.fill_diagonal(S, s2 * (1 + th**2))
    idx = np.arange(T - 1)
    S[idx, idx + 1] = S[idx + 1, idx] = s2 * th
    dense = multivariate_normal(np.full(T, mu), S).logpdf(y)
    assert arma.kalman(y, mu, [], [th], s2)[0] == pytest.approx(dense, rel=1e-9)


@pytest.mark.parametrize("p,q,phi,theta", [(1, 0, [0.4], []), (0, 1, [], [-0.3]),
                                           (1, 1, [0.6], [-0.3])])
def test_mle_recovers_parameters(p, q, phi, theta):
    y = arma.simulate(3000, 0.2, phi, theta, 1.0, seed=7)
    fit = arma.fit_mle(y, p, q)
    np.testing.assert_allclose(fit.phi, phi, atol=0.06)
    np.testing.assert_allclose(fit.theta, theta, atol=0.06)
    assert fit.sigma2 == pytest.approx(1.0, abs=0.06)


def test_regression_ar_matches_ols():
    y = arma.simulate(2000, 0.0, [0.3, -0.2], [], 1.0, seed=5)
    fit = arma.fit_regression(y, 2, 0)
    np.testing.assert_allclose(fit.phi, [0.3, -0.2], atol=0.05)


def test_forecast_metrics_benchmark_is_zero():
    y = np.random.default_rng(0).standard_normal(100)
    f = np.zeros(100)
    m = arma.forecast_metrics(y, f, f)
    assert m["r2_oos"] == 0.0
