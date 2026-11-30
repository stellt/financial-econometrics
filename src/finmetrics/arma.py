"""ARMA(p, q) models estimated by regression and by exact Gaussian maximum likelihood.

Everything here is written from scratch with NumPy. The only library routine used for
estimation is SciPy's Nelder-Mead optimiser.

Model::

    y_t = c + sum_i phi_i y_{t-i} + eps_t + sum_j theta_j eps_{t-j},   eps_t ~ N(0, sigma^2)

The exact log likelihood is computed with the Kalman filter (prediction error
decomposition), started from the stationary distribution of the state. Once the filter reaches its
steady state the remaining innovations come from one vectorised inverse-ARMA filter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter, lfiltic
from scipy.stats import chi2

# ---------------------------------------------------------------------------
# Sample dependence
# ---------------------------------------------------------------------------


def acf(x: np.ndarray, nlags: int = 12) -> np.ndarray:
    """Sample autocorrelations at lags 1..nlags."""
    x = np.asarray(x, float) - np.mean(x)
    T = len(x)
    g = np.array([x[k:] @ x[: T - k] for k in range(nlags + 1)]) / T
    return g[1:] / g[0]


def pacf(rho: np.ndarray) -> np.ndarray:
    """Partial autocorrelations from autocorrelations (Durbin-Levinson recursion)."""
    out: list[float] = []
    phi = np.array([])
    for k in range(1, len(rho) + 1):
        if k == 1:
            a = rho[0]
        else:
            a = (rho[k - 1] - phi @ rho[: k - 1][::-1]) / (1 - phi @ rho[: k - 1])
        phi = np.append(phi - a * phi[::-1], a)
        out.append(a)
    return np.array(out)


def ljung_box(rho: np.ndarray, T: int, nlags: int = 12) -> tuple[float, float]:
    """Ljung-Box Q statistic for the first ``nlags`` autocorrelations and its p-value."""
    k = np.arange(1, nlags + 1)
    Q = T * (T + 2) * np.sum(rho[:nlags] ** 2 / (T - k))
    return float(Q), float(chi2.sf(Q, nlags))


# ---------------------------------------------------------------------------
# Regression estimates (OLS / Hannan-Rissanen)
# ---------------------------------------------------------------------------


@dataclass
class ArmaFit:
    p: int
    q: int
    mu: float
    phi: np.ndarray
    theta: np.ndarray
    sigma2: float
    loglik: float = np.nan
    se: np.ndarray = field(default_factory=lambda: np.array([]))
    raw: np.ndarray | None = None  # unconstrained optimiser vector (MLE only)

    @property
    def label(self) -> str:
        return arma_label(self.p, self.q)


def arma_label(p: int, q: int) -> str:
    if p == 0 and q == 0:
        return "Constant mean"
    if q == 0:
        return f"AR({p})"
    if p == 0:
        return f"MA({q})"
    return f"ARMA({p},{q})"


def ols(y: np.ndarray, X: np.ndarray):
    """OLS coefficients, residuals and classical standard errors."""
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    s2 = e @ e / (len(y) - X.shape[1])
    return b, e, np.sqrt(np.diag(XtXi) * s2)


def fit_regression(y: np.ndarray, p: int, q: int, long_ar: int = 12) -> ArmaFit:
    """Regression estimates.

    Pure AR models use OLS on lagged values. Models with MA terms use the two-step
    Hannan-Rissanen method: a long AR(``long_ar``) supplies estimates of the unobserved
    innovations, then OLS on lagged values and lagged innovation estimates.
    """
    y = np.asarray(y, float)
    T = len(y)
    eps = np.zeros(T)
    start = p
    if q > 0:
        m = long_ar
        X = np.column_stack([np.ones(T - m)] + [y[m - j : T - j] for j in range(1, m + 1)])
        eps[m:] = ols(y[m:], X)[1]
        start = max(p, m + q)
    X = np.column_stack(
        [np.ones(T - start)]
        + [y[start - j : T - j] for j in range(1, p + 1)]
        + [eps[start - j : T - j] for j in range(1, q + 1)]
    )
    b, e, se = ols(y[start:], X)
    phi, theta = b[1 : 1 + p], b[1 + p :]
    return ArmaFit(p, q, b[0] / (1 - phi.sum()), phi, theta, e @ e / len(e), se=se[1:])


# ---------------------------------------------------------------------------
# Exact maximum likelihood via the Kalman filter
# ---------------------------------------------------------------------------


def kalman(y: np.ndarray, mu: float, phi, theta, sigma2: float) -> tuple[float, np.ndarray]:
    """Exact Gaussian log likelihood and one-step-ahead forecasts of ``y``.

    Uses the Harvey state-space form of an ARMA(p, q) with state dimension
    r = max(p, q + 1). ``forecasts[t]`` is E[y_t | y_1..y_{t-1}].
    """
    phi, theta = np.atleast_1d(phi).astype(float), np.atleast_1d(theta).astype(float)
    p, q = len(phi), len(theta)
    r = max(p, q + 1)
    Tm = np.zeros((r, r))
    Tm[:p, 0] = phi
    Tm[: r - 1, 1:] = np.eye(r - 1)
    R = np.r_[1.0, theta, np.zeros(r - 1 - q)]
    Q = sigma2 * np.outer(R, R)
    # stationary state covariance: vec(P) = (I - T kron T)^{-1} vec(Q)
    P = np.linalg.solve(np.eye(r * r) - np.kron(Tm, Tm), Q.ravel()).reshape(r, r)

    a = np.zeros(r)
    ll = 0.0
    n = len(y)
    f = np.empty(n)
    F = P[0, 0]
    K = Tm @ P[:, 0] / F
    t = 0
    while t < n:
        f[t] = mu + a[0]
        v = y[t] - f[t]
        ll -= 0.5 * (np.log(2 * np.pi * F) + v * v / F)
        a = Tm @ a + K * v
        t += 1
        # Riccati recursion until the filter reaches its steady state
        Pn = Tm @ P @ Tm.T + Q - F * np.outer(K, K)
        done = np.abs(Pn - P).max() < 1e-13
        P = Pn
        F = P[0, 0]
        K = Tm @ P[:, 0] / F
        if done:
            break
    if t < n:
        # In steady state the innovations obey phi(L) x_t = theta(L) v_t exactly, so the
        # rest of the sample is one vectorised filter call instead of a Python loop.
        x = y - mu
        v_past = x[:t] - (f[:t] - mu)
        b_, a_ = np.r_[1.0, -phi], np.r_[1.0, theta]
        k = max(len(b_), len(a_))
        zi = lfiltic(b_, a_, v_past[::-1][:k], x[:t][::-1][:k])
        v = lfilter(b_, a_, x[t:], zi=zi)[0]
        f[t:] = y[t:] - v
        ll -= 0.5 * ((n - t) * np.log(2 * np.pi * F) + v @ v / F)
    return float(ll), f


def _unpack(z: np.ndarray, p: int, q: int):
    return z[0], z[1 : 1 + p], z[1 + p : 1 + p + q], float(np.exp(z[-1]))


def _is_stationary_invertible(phi, theta, tol: float = 0.999) -> bool:
    if len(phi) and np.abs(np.roots(np.r_[1, -phi])).max() >= tol:
        return False
    if len(theta) and np.abs(np.roots(np.r_[1, theta])).max() >= tol:
        return False
    return True


def _nll(z, y, p, q) -> float:
    mu, phi, theta, s2 = _unpack(z, p, q)
    # np.roots returns the reciprocals of the polynomial's roots in the lag operator,
    # so "inside the unit circle" here means stationary / invertible.
    if not _is_stationary_invertible(phi, theta):
        return 1e10
    return -kalman(y, mu, phi, theta, s2)[0]


def numerical_hessian(f, z: np.ndarray, h: float = 1e-4) -> np.ndarray:
    n = len(z)
    H = np.zeros((n, n))
    E = np.eye(n) * h
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (
                f(z + E[i] + E[j]) - f(z + E[i] - E[j]) - f(z - E[i] + E[j]) + f(z - E[i] - E[j])
            ) / (4 * h * h)
    return H


def fit_mle(y: np.ndarray, p: int, q: int, start: np.ndarray | None = None) -> ArmaFit:
    """Exact maximum likelihood with multiple starting values.

    Starts: zeros, the regression estimates, and the MLEs of the nested models with one
    fewer AR or MA term. Passing ``start`` (e.g. a previous fit's ``raw``) uses only that.
    """
    y = np.asarray(y, float)
    starts = []
    if start is not None:
        starts.append(np.asarray(start, float))
    else:
        starts.append(np.r_[y.mean(), np.zeros(p + q), np.log(y.var())])
        g = fit_regression(y, p, q)
        starts.append(np.r_[g.mu, g.phi, g.theta, np.log(g.sigma2)])
        for dp, dq in ((1, 0), (0, 1)):
            if p >= dp and q >= dq:
                n = fit_mle(y, p - dp, q - dq)
                starts.append(np.r_[n.mu, n.phi, [0.0] * dp, n.theta, [0.0] * dq, np.log(n.sigma2)])

    best = None
    for s in starts:
        if _nll(s, y, p, q) >= 1e10:
            continue
        o = None
        x = s
        for tol in (1e-7, 1e-9):
            o = minimize(
                _nll,
                x,
                args=(y, p, q),
                method="Nelder-Mead",
                options=dict(xatol=tol, fatol=tol * 1e-3, maxiter=20000, maxfev=20000),
            )
            x = o.x
        if best is None or o.fun < best.fun:
            best = o
    if best is None:
        raise RuntimeError("no admissible starting value")

    z = best.x
    H = numerical_hessian(lambda w: _nll(w, y, p, q), z)
    try:
        se = np.sqrt(np.abs(np.diag(np.linalg.inv(H))))
    except np.linalg.LinAlgError:
        se = np.full(len(z), np.nan)
    mu, phi, theta, s2 = _unpack(z, p, q)
    return ArmaFit(p, q, mu, phi, theta, s2, loglik=-best.fun, se=se[1 : 1 + p + q], raw=z)


# ---------------------------------------------------------------------------
# Forecast evaluation
# ---------------------------------------------------------------------------


def forecast_path(y_all: np.ndarray, n_train: int, fit: ArmaFit) -> np.ndarray:
    """One-step-ahead forecasts for y_all[n_train:], parameters held fixed."""
    return kalman(y_all, fit.mu, fit.phi, fit.theta, fit.sigma2)[1][n_train:]


def next_value(y: np.ndarray, fit: ArmaFit) -> float:
    """Forecast of the observation after the last one in ``y``."""
    return float(kalman(np.append(y, 0.0), fit.mu, fit.phi, fit.theta, fit.sigma2)[1][-1])


def forecast_metrics(y: np.ndarray, f: np.ndarray, f_bench: np.ndarray) -> dict:
    """RMSE, out-of-sample R^2 against a benchmark, and the Diebold-Mariano statistic."""
    e, eb = y - f, y - f_bench
    d = eb**2 - e**2
    return dict(
        rmse=float(np.sqrt(np.mean(e**2))),
        r2_oos=float(1 - (e @ e) / (eb @ eb)),
        dm=float(d.mean() / np.sqrt(d.var(ddof=1) / len(d))) if d.var() > 0 else np.nan,
    )


def simulate(n: int, mu: float, phi, theta, sigma2: float, seed: int = 0, burn: int = 500):
    """Simulate a Gaussian ARMA path (used by tests and the demo mode)."""
    rng = np.random.default_rng(seed)
    phi, theta = np.atleast_1d(phi), np.atleast_1d(theta)
    p, q = len(phi), len(theta)
    eps = rng.normal(0, np.sqrt(sigma2), n + burn)
    x = np.zeros(n + burn)
    for t in range(n + burn):
        ar = sum(phi[i] * x[t - 1 - i] for i in range(p) if t - 1 - i >= 0)
        ma = sum(theta[j] * eps[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
        x[t] = ar + eps[t] + ma
    return mu + x[burn:]
