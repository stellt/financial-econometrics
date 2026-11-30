"""Volatility clustering and GARCH(1,1): US market vs Microsoft, 1990-2020.

Usage:
    python projects/02-garch-volatility/run.py          # downloads French + Yahoo data
    python projects/02-garch-volatility/run.py --demo   # simulated data, no download

Outputs go to projects/02-garch-volatility/output/ (or output_demo/).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from finmetrics import arma, garch  # noqa: E402

HERE = Path(__file__).resolve().parent
START, END = "1990-01-02", "2020-12-31"


def load(demo: bool) -> pd.DataFrame:
    if demo:
        idx = pd.bdate_range(START, periods=7812)
        m = garch.simulate(len(idx), 0.07, 0.02, 0.11, 0.87, seed=1)
        e = garch.simulate(len(idx), 0.0, 0.004, 0.024, 0.972, seed=2)
        return pd.DataFrame({"market": m, "msft": 0.04 + 1.14 * m + e}, index=idx)
    from finmetrics.data import market_return_daily, yahoo_returns

    msft = yahoo_returns(["MSFT"], "1989-12-20", "2021-01-01")["MSFT"].rename("msft")
    df = pd.concat([market_return_daily(), msft], axis=1, join="inner").dropna()
    return df.loc[START:END]


def clustering_stats(x: np.ndarray) -> dict:
    a_r2 = arma.acf(x**2, 20)
    return dict(
        ann_vol=float(x.std() * np.sqrt(252)),
        kurtosis=float(((x - x.mean()) ** 4).mean() / x.var() ** 2),
        rho1_r=float(arma.acf(x, 1)[0]),
        lb20_r=arma.ljung_box(arma.acf(x, 20), len(x), 20)[0],
        rho1_r2=float(a_r2[0]),
        rho20_r2=float(a_r2[-1]),
        avg_rho_r2=float(a_r2.mean()),
        avg_rho_abs=float(arma.acf(np.abs(x), 20).mean()),
        lb20_r2=arma.ljung_box(a_r2, len(x), 20)[0],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    out = HERE / ("output_demo" if args.demo else "output")
    out.mkdir(exist_ok=True)

    df = load(args.demo)
    res: dict = {"T": len(df)}

    # (a) volatility clustering
    res["clustering"] = {c: clustering_stats(df[c].to_numpy()) for c in df}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for a, c in zip(ax, df):
        x = df[c].to_numpy()
        a.bar(range(1, 21), arma.acf(x**2, 20), color="#1f3b73", width=0.6)
        a.plot(range(1, 21), 1.96 * garch.robust_acf_se(x**2, 20), "r--", lw=0.8)
        a.set_title(f"{c}: autocorrelation of squared returns", fontsize=9)
        a.set_xlabel("lag (days)")
    fig.tight_layout()
    fig.savefig(out / "acf_squared_returns.png", dpi=150)
    plt.close(fig)

    # (b) GARCH(1,1) by maximum likelihood
    fits = {c: garch.fit_garch(df[c].to_numpy()) for c in df}
    res["garch"] = {
        c: dict(mu=g.mu, omega=g.omega, alpha=g.alpha, beta=g.beta, se_robust=g.se_robust,
                persistence=g.persistence, long_run_vol=g.long_run_vol(), half_life=g.half_life,
                loglik=g.loglik, implied_rho1_r2=g.rho1_squared)
        for c, g in fits.items()
    }

    # (c) systematic vs idiosyncratic volatility
    rm, ri = df["market"].to_numpy(), df["msft"].to_numpy()
    X = np.column_stack([np.ones_like(rm), rm])
    (a0, b), *_ = np.linalg.lstsq(X, ri, rcond=None)
    eps = ri - a0 - b * rm
    g_e = garch.fit_garch(eps)
    lr = 2 * (g_e.loglik - garch.constant_variance_loglik(eps))
    sys_var = b**2 * fits["market"].s2
    share = pd.Series(sys_var / (sys_var + g_e.s2), index=df.index)
    periods = {"1990-1994": ("1990", "1994"), "1998-2002": ("1998", "2002"),
               "2003-2007": ("2003", "2007"), "Sep 2008-Jun 2009": ("2008-09", "2009-06"),
               "2010-2019": ("2010", "2019"), "Mar-Apr 2020": ("2020-03", "2020-04")}
    res["decomposition"] = dict(
        beta=b, r2=1 - eps.var() / ri.var(), resid_alpha=g_e.alpha, resid_beta=g_e.beta,
        lr_vs_constant=lr, resid_half_life=g_e.half_life,
        corr_vol_paths=float(np.corrcoef(np.sqrt(fits["market"].s2), np.sqrt(g_e.s2))[0, 1]),
        share_days_systematic_gt_half=float((share > 0.5).mean()),
        avg_share_by_period={k: float(share.loc[s:e].mean()) for k, (s, e) in periods.items()},
    )
    fig, ax = plt.subplots(figsize=(10, 3))
    share.rolling(21).mean().plot(ax=ax, color="#1f3b73", lw=0.8)
    ax.set_ylabel("systematic share")
    ax.set_title("Share of Microsoft's conditional variance explained by the market (21-day mean)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "systematic_share.png", dpi=150)
    plt.close(fig)

    # (d) one-month forecast for the market
    g = fits["market"]
    path = g.forecast(21)
    vol_month = float(np.sqrt(path.sum()))
    res["forecast"] = dict(
        start_ann_vol=float(np.sqrt(252 * path[0])), end_ann_vol=float(np.sqrt(252 * path[-1])),
        long_run_ann_vol=g.long_run_vol(), month_sd=vol_month,
        month_sd_long_run=float(np.sqrt(21 * g.long_run_var)),
        loss_95=float(-(21 * g.mu - norm.ppf(0.95) * vol_month)),
    )
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(1, 22), np.sqrt(252 * path), color="#1f3b73", label="forecast")
    ax.axhline(g.long_run_vol(), color="grey", ls="--", label="long-run level")
    ax.set_xlabel("trading days ahead")
    ax.set_ylabel("annualised volatility (%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "forecast.png", dpi=150)
    plt.close(fig)

    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: np.asarray(o).tolist()))
    print(json.dumps({k: res[k] for k in ("garch", "decomposition", "forecast")}, indent=1,
                     default=lambda o: np.round(np.asarray(o), 4).tolist()))


if __name__ == "__main__":
    main()
