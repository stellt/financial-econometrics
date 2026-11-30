# Financial Econometrics

[![CI](https://github.com/stellt/financial-econometrics/actions/workflows/ci.yml/badge.svg)](https://github.com/stellt/financial-econometrics/actions/workflows/ci.yml)

Time-series models for asset returns, **implemented from first principles** in NumPy/SciPy
and applied to real market data. Each project is a self-contained empirical question with a
runnable pipeline, a write-up of the findings, and tests that check the estimators on
simulated data (and against the `arch` package for GARCH).

| Project | Question | Methods |
| --- | --- | --- |
| [01 · Factor return predictability](projects/01-factor-arma/) | Can monthly equity factor returns be forecast from their own past? | ACF/PACF, Ljung–Box, Hannan–Rissanen, exact Kalman-filter MLE, out-of-sample R², Diebold–Mariano |
| [02 · Volatility clustering & GARCH](projects/02-garch-volatility/) | Market vs Microsoft volatility: how much of a stock's risk is systematic? | GARCH(1,1) MLE, Bollerslev–Wooldridge SEs, variance decomposition, volatility forecasting |
| [03 · Dynamic correlations & portfolios](projects/03-dcc-portfolios/) | How much do stock correlations move, and does it matter for minimum-variance portfolios? | Corrected DCC (Aielli), conditional covariances, minimum-variance weights, turnover |

## Highlights

- **Factor returns are nearly unpredictable.** All four factors reject "no autocorrelation"
  jointly, yet no ARMA model beats the historical mean out of sample by a significant margin
  (best: AR(3) for size, R²_oos = 1.4%).
- **58% of Microsoft's variance is firm-specific**, but the systematic share swings from 0.19
  in calm years to 0.89 in the COVID crash, so index hedges work best exactly in crises.
- **Correlations have a half-life of ~7 months** and all spike together in 2008. Dynamic
  minimum-variance weights deliver the lowest realised risk, but at ~17× annual turnover.

## Library

```
src/finmetrics/
├── arma.py    ACF/PACF, Ljung–Box, OLS & Hannan–Rissanen, exact Kalman-filter likelihood, forecast metrics
├── garch.py   GARCH(1,1) likelihood, constrained MLE, robust sandwich SEs, variance forecasts
├── dcc.py     corrected DCC filter and likelihood, two-step estimation, minimum-variance weights
└── data.py    loaders for the French data library, Yahoo Finance and JKP factors (cached in data/)
```

## Quick start

```bash
git clone https://github.com/stellt/financial-econometrics && cd financial-econometrics
pip install -e ".[data,dev]"
pytest                                           # estimator tests on simulated data

python projects/02-garch-volatility/run.py --demo   # any project runs offline with --demo
python projects/02-garch-volatility/run.py          # real data (downloads and caches it)
```

Project 01 needs the JKP factor file, which requires a free account; see its README.

Python ≥ 3.10. Dependencies: numpy, scipy, pandas, matplotlib (plus yfinance for downloads).
