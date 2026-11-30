"""Dynamic correlations (corrected DCC) and minimum-variance portfolios.

Five large-cap US stocks, daily, 1990-2026.

Usage:
    python projects/03-dcc-portfolios/run.py          # downloads Yahoo Finance data
    python projects/03-dcc-portfolios/run.py --demo   # simulated data, no download

Outputs go to projects/03-dcc-portfolios/output/ (or output_demo/).
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from finmetrics import dcc  # noqa: E402

HERE = Path(__file__).resolve().parent
TICKERS = ["MSFT", "CAT", "IBM", "MMM", "MRK"]


def load(demo: bool) -> pd.DataFrame:
    if demo:
        S = np.array([[1.0, 0.33, 0.41, 0.32, 0.28], [0.33, 1.0, 0.34, 0.48, 0.25],
                      [0.41, 0.34, 1.0, 0.34, 0.26], [0.32, 0.48, 0.34, 1.0, 0.30],
                      [0.28, 0.25, 0.26, 0.30, 1.0]])
        gp = [(0.05, 0.06, 0.07, 0.918), (0.05, 0.06, 0.041, 0.945), (0.04, 0.03, 0.044, 0.946),
              (0.04, 0.008, 0.019, 0.977), (0.04, 0.1, 0.05, 0.91)]
        X = dcc.simulate(4000, 0.011, 0.984, S, gp, seed=5)
        return pd.DataFrame(X, columns=TICKERS, index=pd.bdate_range("1990-01-02", periods=len(X)))
    from finmetrics.data import yahoo_returns

    ret = yahoo_returns(TICKERS, "1989-12-20", "2026-11-19")
    return ret.loc["1990-01-01":, TICKERS].dropna()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    out = HERE / ("output_demo" if args.demo else "output")
    out.mkdir(exist_ok=True)

    df = load(args.demo)
    X = df.to_numpy()
    fit = dcc.fit_dcc(X)
    pairs = [f"{a}-{b}" for a, b in combinations(TICKERS, 2)]
    rho = pd.DataFrame(fit.pairwise(), index=df.index, columns=pairs)
    sample_corr = np.corrcoef(X.T)[np.triu_indices(len(TICKERS), 1)]

    res: dict = {"T": len(df)}
    res["garch"] = {k: dict(alpha=g.alpha, beta=g.beta, persistence=g.persistence,
                            long_run_vol=g.long_run_vol()) for k, g in zip(TICKERS, fit.garch)}
    res["dcc"] = dict(a=fit.a, b=fit.b, se=fit.se, persistence=fit.a + fit.b,
                      half_life=fit.half_life, loglik=fit.loglik, loglik_ccc=fit.loglik_ccc,
                      lr=fit.lr_stat)
    res["pairs"] = pd.DataFrame({"sample": sample_corr, "avg": rho.mean(), "sd": rho.std(),
                                 "min": rho.min(), "max": rho.max()}, index=pairs).round(3).to_dict("index")
    avg, mn = rho.mean(axis=1), rho.min(axis=1)
    res["comovement"] = dict(avg_full=float(avg.mean()), peak_avg=float(avg.max()),
                             peak_date=str(avg.idxmax().date()), peak_min=float(mn.max()),
                             peak_min_date=str(mn.idxmax().date()))

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(avg.index, avg, color="#1f3b73", lw=0.8, label="average of 10 pairs")
    ax.plot(mn.index, mn, color="#c0392b", lw=0.6, label="lowest pair")
    ax.set_ylabel("conditional correlation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "correlations.png", dpi=150)
    plt.close(fig)

    # minimum variance portfolios
    w_static = dcc.mvp_weights(np.cov(X.T))
    W = dcc.mvp_weights(fit.covariances())
    Wc = dcc.mvp_weights(fit.covariances(constant_corr=True))
    turnover = np.abs(np.diff(W, axis=0)).sum(axis=1)
    turnover_c = np.abs(np.diff(Wc, axis=0)).sum(axis=1)

    def vol(p):
        return float(p.std() * np.sqrt(252))

    res["weights"] = {
        k: dict(static=float(w_static[i]), dcc_avg=float(W[:, i].mean()), dcc_sd=float(W[:, i].std()),
                p5=float(np.percentile(W[:, i], 5)), p95=float(np.percentile(W[:, i], 95)),
                avg_abs_dev=float(np.abs(W[:, i] - w_static[i]).mean()))
        for i, k in enumerate(TICKERS)
    }
    res["portfolio"] = dict(
        share_days_any_short=float((W < 0).any(axis=1).mean()),
        turnover_per_year_dcc=float(turnover.mean() * 252),
        turnover_per_year_const_corr=float(turnover_c.mean() * 252),
        realised_vol=dict(equal=vol(X.mean(axis=1)), static=vol(X @ w_static),
                          const_corr=vol((Wc * X).sum(axis=1)), dcc=vol((W * X).sum(axis=1))),
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for i, k in enumerate(TICKERS):
        ax.plot(df.index, pd.Series(W[:, i]).rolling(21).mean(), lw=0.8, label=k)
    ax.axhline(0, c="k", lw=0.5)
    ax.set_ylabel("weight (21-day mean)")
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(out / "mvp_weights.png", dpi=150)
    plt.close(fig)

    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: np.asarray(o).tolist()))
    print(json.dumps({k: res[k] for k in ("dcc", "comovement", "portfolio")}, indent=1,
                     default=lambda o: np.round(np.asarray(o), 4).tolist()))


if __name__ == "__main__":
    main()
