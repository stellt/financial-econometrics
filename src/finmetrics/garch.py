"""Gaussian GARCH(1,1) by maximum likelihood, written from scratch.

    r_t = mu + eps_t,   eps_t = sigma_t z_t,   z_t ~ N(0, 1)
    sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2

Constraints (omega > 0, alpha, beta >= 0, alpha + beta < 1) are enforced by optimising
over unconstrained parameters u:

    omega = exp(u1) * var(r),  alpha + beta = logistic(u2),  alpha / (alpha + beta) = logistic(u3)

Standard errors are the Bollerslev-Wooldridge sandwich H^-1 J H^-1, robust to fat-tailed
standardised residuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm


def garch_variance(theta, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residuals and conditional variances. The recursion starts at the sample variance."""
    mu, omega, alpha, beta = theta
    e = r - mu
    s2 = np.empty_like(r, dtype=float)
    s2[0] = e.var()
    x = omega + alpha * e[:-1] ** 2
    s2[1:] = lfilter([1.0], [1.0, -beta], x, zi=[beta * s2[0]])[0]
    return e, s2


def loglik_obs(theta, r: np.ndarray) -> np.ndarray:
    """Per-observation Gaussian log likelihood."""
    e, s2 = garch_variance(theta, r)
    return -0.5 * (np.log(2 * np.pi) + np.log(s2) + e**2 / s2)


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def _unpack(u, scale: float) -> np.ndarray:
    pers = _logistic(u[2])
    share = _logistic(u[3])
    return np.array([u[0], np.exp(u[1]) * scale, pers * share, pers * (1 - share)])


def _num_jac(f, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Jacobian of a vector-valued f (central differences), shape (len(f(x)), len(x))."""
    cols = []
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h * max(1.0, abs(x[i]))
        cols.append((f(x + step) - f(x - step)) / (2 * step[i]))
    return np.column_stack(cols)


@dataclass
class GarchFit:
    mu: float
    omega: float
    alpha: float
    beta: float
    loglik: float
    se_robust: np.ndarray
    se_hessian: np.ndarray
    e: np.ndarray
    s2: np.ndarray

    @property
    def theta(self) -> np.ndarray:
        return np.array([self.mu, self.omega, self.alpha, self.beta])

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_var(self) -> float:
        return self.omega / (1 - self.persistence)

    def long_run_vol(self, periods_per_year: int = 252) -> float:
        return float(np.sqrt(periods_per_year * self.long_run_var))

    @property
    def half_life(self) -> float:
        return float(np.log(0.5) / np.log(self.persistence))

    @property
    def rho1_squared(self) -> float:
        """Implied first autocorrelation of squared returns."""
        a, b = self.alpha, self.beta
        return a * (1 - a * b - b**2) / (1 - 2 * a * b - b**2)

    def forecast(self, horizon: int) -> np.ndarray:
        """E_T[sigma^2_{T+h}] for h = 1..horizon."""
        s2_next = self.omega + self.alpha * self.e[-1] ** 2 + self.beta * self.s2[-1]
        h = np.arange(1, horizon + 1)
        return self.long_run_var + self.persistence ** (h - 1) * (s2_next - self.long_run_var)


def fit_garch(r: np.ndarray) -> GarchFit:
    """Fit a Gaussian GARCH(1,1): Nelder-Mead, then BFGS polish."""
    r = np.asarray(r, float)
    scale = r.var()
    u0 = np.array([r.mean(), np.log(0.05), 2.0, -1.5])  # alpha+beta ~ 0.88, alpha ~ 0.16

    def nll(u):
        return -loglik_obs(_unpack(u, scale), r).sum()

    res = minimize(nll, u0, method="Nelder-Mead",
                   options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9})
    res = minimize(nll, res.x, method="BFGS")
    theta = _unpack(res.x, scale)

    scores = _num_jac(lambda t: loglik_obs(t, r), theta)  # T x 4
    H = _num_jac(lambda t: _num_jac(lambda s: loglik_obs(s, r), t).sum(axis=0), theta)
    H = 0.5 * (H + H.T)
    Hinv = np.linalg.inv(-H)
    se_rob = np.sqrt(np.abs(np.diag(Hinv @ (scores.T @ scores) @ Hinv)))
    se_h = np.sqrt(np.abs(np.diag(Hinv)))
    e, s2 = garch_variance(theta, r)
    return GarchFit(*theta, loglik=-float(res.fun), se_robust=se_rob, se_hessian=se_h, e=e, s2=s2)


def robust_acf_se(x: np.ndarray, nlags: int) -> np.ndarray:
    """Standard error of sample autocorrelations, robust to volatility clustering."""
    e = x - x.mean()
    denom = np.sum(e**2)
    return np.array([np.sqrt(np.sum(e[k:] ** 2 * e[:-k] ** 2)) / denom
                     for k in range(1, nlags + 1)])


def constant_variance_loglik(x: np.ndarray) -> float:
    return float(norm.logpdf(x, x.mean(), x.std()).sum())


def simulate(n: int, mu: float, omega: float, alpha: float, beta: float,
             seed: int = 0, burn: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + burn)
    s2 = omega / (1 - alpha - beta)
    out = np.empty(n + burn)
    for t in range(n + burn):
        eps = np.sqrt(s2) * z[t]
        out[t] = mu + eps
        s2 = omega + alpha * eps**2 + beta * s2
    return out[burn:]
