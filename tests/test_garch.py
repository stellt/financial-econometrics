import numpy as np
import pytest

from finmetrics import garch

TRUE = dict(mu=0.05, omega=0.02, alpha=0.08, beta=0.9)


@pytest.fixture(scope="module")
def sim():
    return garch.simulate(8000, **TRUE, seed=11)


@pytest.fixture(scope="module")
def fit(sim):
    return garch.fit_garch(sim)


def test_recovers_parameters(fit):
    assert fit.alpha == pytest.approx(TRUE["alpha"], abs=0.02)
    assert fit.beta == pytest.approx(TRUE["beta"], abs=0.03)
    assert fit.persistence == pytest.approx(0.98, abs=0.01)
    assert np.all(fit.se_robust > 0)


def test_matches_arch_package(sim, fit):
    arch = pytest.importorskip("arch")
    res = arch.arch_model(sim, mean="Constant", vol="GARCH", p=1, q=1,
                          dist="normal", rescale=False).fit(disp="off")
    p = res.params
    assert fit.alpha == pytest.approx(p["alpha[1]"], abs=5e-3)
    assert fit.beta == pytest.approx(p["beta[1]"], abs=5e-3)
    assert fit.loglik == pytest.approx(res.loglikelihood, abs=2.0)


def test_forecast_reverts_to_long_run(fit):
    path = fit.forecast(5000)
    assert path[-1] == pytest.approx(fit.long_run_var, rel=1e-6)


def test_rho1_squared_formula_positive(fit):
    assert 0 < fit.rho1_squared < 1
