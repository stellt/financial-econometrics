"""Corrected dynamic conditional correlation (cDCC) model of Aielli (2013), two-step.

Step 1: a GARCH(1,1) for each series gives standardised residuals z_t.
Step 2:

    Q_t = (1 - a - b) S + a z*_{t-1} z*_{t-1}' + b Q_{t-1},   z*_t = diag(Q_t)^{1/2} z_t
    R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}

Engle's (2002) original DCC uses z_{t-1} z_{t-1}' instead, which makes the usual
"sample correlation of z" estimator of S inconsistent. With the correction,
S = E[z*_t z*_t'], so S is estimated by the sample second moment of z*, rescaled
to a unit diagonal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .garch import GarchFit, fit_garch


def cdcc_filter(a: float, b: float, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conditional correlation matrices R_t (T x N x N) and the intercept S."""
    T, N = z.shape
    c = 1 - a - b
    qd = np.ones((T, N))  # diagonal of Q_t; s_ii = 1
    for t in range(1, T):
        qd[t] = c + a * qd[t - 1] * z[t - 1] ** 2 + b * qd[t - 1]
    zs = np.sqrt(qd) * z
    S = zs.T @ zs / T
    d = np.sqrt(np.diag(S))
    S = S / np.outer(d, d)
    Q = np.empty((T, N, N))
    Q[0] = S
    for t in range(1, T):
        Q[t] = c * S + a * np.outer(zs[t - 1], zs[t - 1]) + b * Q[t - 1]
    dq = np.sqrt(np.einsum("tii->ti", Q))
    R = Q / (dq[:, :, None] * dq[:, None, :])
    return R, S


def corr_loglik_obs(R: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Correlation part of the Gaussian log likelihood, one term per day."""
    _, logdet = np.linalg.slogdet(R)
    quad = np.einsum("ti,ti->t", z, np.linalg.solve(R, z[:, :, None])[:, :, 0])
    return -0.5 * (logdet + quad - np.einsum("ti,ti->t", z, z))


def _ab(u) -> tuple[float, float]:
    pers = 1 / (1 + np.exp(-u[0]))
    share = 1 / (1 + np.exp(-u[1]))
    return pers * share, pers * (1 - share)


@dataclass
class DccFit:
    a: float
    b: float
    se: np.ndarray
    loglik: float
    loglik_ccc: float
    R: np.ndarray
    S: np.ndarray
    R_const: np.ndarray
    garch: list[GarchFit]
    sigma: np.ndarray  # T x N conditional standard deviations
    z: np.ndarray

    @property
    def lr_stat(self) -> float:
        return 2 * (self.loglik - self.loglik_ccc)

    @property
    def half_life(self) -> float:
        return float(np.log(0.5) / np.log(self.a + self.b))

    def covariances(self, constant_corr: bool = False) -> np.ndarray:
        """H_t = D_t R_t D_t (one-step-ahead conditional covariances)."""
        R = np.broadcast_to(self.R_const, self.R.shape) if constant_corr else self.R
        return R * self.sigma[:, :, None] * self.sigma[:, None, :]

    def pairwise(self) -> np.ndarray:
        """T x N(N-1)/2 array of conditional correlations (upper triangle)."""
        iu = np.triu_indices(self.R.shape[1], 1)
        return self.R[:, iu[0], iu[1]]


def fit_dcc(X: np.ndarray, u0=(4.0, 4.0)) -> DccFit:
    X = np.asarray(X, float)
    garch = [fit_garch(X[:, i]) for i in range(X.shape[1])]
    sig = np.column_stack([np.sqrt(g.s2) for g in garch])
    eps = np.column_stack([g.e for g in garch])
    z = eps / sig

    def nll(u):
        return -corr_loglik_obs(cdcc_filter(*_ab(u), z)[0], z).sum()

    res = minimize(nll, np.asarray(u0, float), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    a, b = _ab(res.x)
    R, S = cdcc_filter(a, b, z)

    # standard errors for (a, b) from the numerical Hessian, conditional on step 1
    def nll_ab(p):
        return -corr_loglik_obs(cdcc_filter(p[0], p[1], z)[0], z).sum()

    h = 1e-4
    p0 = np.array([a, b])
    H = np.zeros((2, 2))
    E = np.eye(2) * h
    for i in range(2):
        for j in range(2):
            H[i, j] = (nll_ab(p0 + E[i] + E[j]) - nll_ab(p0 + E[i] - E[j])
                       - nll_ab(p0 - E[i] + E[j]) + nll_ab(p0 - E[i] - E[j])) / (4 * h * h)
    try:
        se = np.sqrt(np.abs(np.diag(np.linalg.inv(H))))
    except np.linalg.LinAlgError:
        se = np.full(2, np.nan)

    Rc = np.corrcoef(z.T)
    ll_ccc = corr_loglik_obs(np.broadcast_to(Rc, R.shape), z).sum()
    return DccFit(a, b, se, -float(res.fun), float(ll_ccc), R, S, Rc, garch, sig, z)


def mvp_weights(H: np.ndarray) -> np.ndarray:
    """Minimum variance weights w = H^-1 1 / (1' H^-1 1); works on stacks of matrices."""
    ones = np.ones(H.shape[-1])
    x = np.linalg.solve(H, np.broadcast_to(ones, H.shape[:-1])[..., None])[..., 0]
    return x / x.sum(axis=-1, keepdims=True)


def simulate(n: int, a: float, b: float, S: np.ndarray, garch_params, seed: int = 0,
             burn: int = 500) -> np.ndarray:
    """Simulate returns from a cDCC-GARCH(1,1). garch_params: list of (mu, omega, alpha, beta)."""
    rng = np.random.default_rng(seed)
    N = S.shape[0]
    c = 1 - a - b
    Q = S.copy()
    s2 = np.array([w / (1 - al - be) for _, w, al, be in garch_params])
    out = np.empty((n + burn, N))
    for t in range(n + burn):
        dq = np.sqrt(np.diag(Q))
        R = Q / np.outer(dq, dq)
        zt = np.linalg.cholesky(R) @ rng.standard_normal(N)
        eps = np.sqrt(s2) * zt
        out[t] = [m for m, *_ in garch_params] + eps
        zs = dq * zt
        Q = c * S + a * np.outer(zs, zs) + b * Q
        s2 = np.array([w + al * e**2 + be * v
                       for (_, w, al, be), e, v in zip(garch_params, eps, s2)])
    return out[burn:]
