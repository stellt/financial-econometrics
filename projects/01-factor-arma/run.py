"""Predicting factor returns from their own past (ARMA models).

Usage:
    python projects/01-factor-arma/run.py --data path/to/usa_all_themes_monthly_vw_cap.csv
    python projects/01-factor-arma/run.py --demo      # simulated data, no download

Outputs go to projects/01-factor-arma/output/ (or output_demo/ with --demo).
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

from finmetrics import arma  # noqa: E402

HERE = Path(__file__).resolve().parent
FACTORS = ["size", "short_term_reversal", "seasonality", "low_risk"]
# models chosen from the ACF/PACF in Problem 1: (p, q)
CHOSEN = {"size": (3, 0), "short_term_reversal": (0, 1), "seasonality": (2, 1), "low_risk": (0, 0)}
N_TRAIN = 492  # 1975-2015


def load(args) -> pd.DataFrame:
    if args.demo:
        idx = pd.date_range("1975-01-31", periods=612, freq="ME")
        sims = {
            "size": arma.simulate(612, 0.12, [0.08, 0.07, -0.09], [], 5.0, seed=1),
            "short_term_reversal": arma.simulate(612, 0.10, [], [-0.11], 1.7, seed=2),
            "seasonality": arma.simulate(612, 0.12, [0.97, 0.01], [-0.95], 0.33, seed=3),
            "low_risk": arma.simulate(612, 0.12, [], [], 15.0, seed=4),
        }
        return pd.DataFrame(sims, index=idx)
    from finmetrics.data import jkp_factors_monthly

    return jkp_factors_monthly(args.data, FACTORS).loc["1975":"2025"]


def plot_acf(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(2, 4, figsize=(11, 4), sharey=True)
    for i, f in enumerate(FACTORS):
        y = df[f].to_numpy()
        r = arma.acf(y, 12)
        band = 1.96 / np.sqrt(len(y))
        for j, (vals, name) in enumerate(((r, "ACF"), (arma.pacf(r), "PACF"))):
            a = ax[j, i]
            a.bar(range(1, 13), vals, color="#1f3b73", width=0.6)
            a.axhline(0, c="k", lw=0.5)
            for s in (band, -band):
                a.axhline(s, c="#c0392b", ls="--", lw=0.8)
            a.set_title(f"{f.replace('_', ' ').capitalize()}: {name}", fontsize=8)
            a.set_xticks([1, 3, 6, 9, 12])
            a.tick_params(labelsize=7)
        ax[1, i].set_xlabel("months back", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "acf_pacf.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to JKP usa_all_themes_monthly_vw_cap.csv")
    ap.add_argument("--demo", action="store_true", help="use simulated data")
    args = ap.parse_args()
    if not args.demo and not args.data:
        ap.error("pass --data PATH or --demo")

    out = HERE / ("output_demo" if args.demo else "output")
    out.mkdir(exist_ok=True)
    df = load(args)
    plot_acf(df, out)

    results: dict = {}
    rows = []
    for f in FACTORS:
        y = df[f].to_numpy()
        T = len(y)
        r = arma.acf(y, 12)
        Q, pv = arma.ljung_box(r, T)
        models = {(1, 0), (1, 1), CHOSEN[f]}
        bench = np.full(T - N_TRAIN, y[:N_TRAIN].mean())
        expanding_mean = np.array([y[:t].mean() for t in range(N_TRAIN, T)])
        res = dict(mean=y.mean(), sd=y.std(), ljung_box=Q, p_value=pv, models={})
        for p, q in sorted(models):
            reg, mle = arma.fit_regression(y, p, q), arma.fit_mle(y, p, q)
            tr_reg, tr_mle = arma.fit_regression(y[:N_TRAIN], p, q), arma.fit_mle(y[:N_TRAIN], p, q)
            oos_reg = arma.forecast_metrics(y[N_TRAIN:], arma.forecast_path(y, N_TRAIN, tr_reg), bench)
            oos_mle = arma.forecast_metrics(y[N_TRAIN:], arma.forecast_path(y, N_TRAIN, tr_mle), bench)
            # yearly re-estimation on all data available
            fc, z = [], None
            for s in range(N_TRAIN, T, 12):
                g = arma.fit_mle(y[:s], p, q, z)
                z = g.raw
                fc.append(arma.forecast_path(y[: s + 12], s, g))
            refit = arma.forecast_metrics(y[N_TRAIN:], np.concatenate(fc), expanding_mean)
            label = arma.arma_label(p, q) + (" *" if (p, q) == CHOSEN[f] else "")
            res["models"][label] = dict(
                reg=dict(mu=reg.mu, phi=reg.phi, theta=reg.theta),
                mle=dict(mu=mle.mu, phi=mle.phi, theta=mle.theta, loglik=mle.loglik, se=mle.se),
                oos_reg=oos_reg, oos_mle=oos_mle, oos_refit=refit,
                next_month=arma.next_value(y, mle),
            )
            rows.append(dict(factor=f, model=label, loglik=round(mle.loglik, 2),
                             phi=np.round(mle.phi, 3).tolist(), theta=np.round(mle.theta, 3).tolist(),
                             r2_oos_pct=round(100 * oos_mle["r2_oos"], 2),
                             dm=round(oos_mle["dm"], 2) if np.isfinite(oos_mle["dm"]) else None))
        results[f] = res

    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=lambda o: np.asarray(o).tolist()))
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
