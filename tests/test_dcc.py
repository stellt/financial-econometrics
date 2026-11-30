import numpy as np
import pytest

from finmetrics import dcc


@pytest.fixture(scope="module")
def fit():
    S = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
    gp = [(0.0, 0.05, 0.05, 0.9), (0.0, 0.03, 0.08, 0.9), (0.0, 0.04, 0.06, 0.92)]
    X = dcc.simulate(4000, 0.03, 0.95, S, gp, seed=3)
    return dcc.fit_dcc(X)


def test_recovers_dcc_parameters(fit):
    assert fit.a == pytest.approx(0.03, abs=0.015)
    assert fit.b == pytest.approx(0.95, abs=0.04)
    assert fit.lr_stat > 0


def test_correlations_valid(fit):
    R = fit.R
    np.testing.assert_allclose(np.einsum("tii->ti", R), 1.0, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_mvp_weights_sum_to_one_and_minimise():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 4))
    H = A @ A.T + 4 * np.eye(4)
    w = dcc.mvp_weights(H)
    assert w.sum() == pytest.approx(1.0)
    for _ in range(50):
        d = rng.standard_normal(4)
        d -= d.mean()
        w2 = w + 0.1 * d
        assert w2 @ H @ w2 >= w @ H @ w - 1e-12
