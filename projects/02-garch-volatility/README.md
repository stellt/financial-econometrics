# Volatility clustering and GARCH(1,1)

Do a diversified index and a single stock cluster in volatility the same way, and how much
of a stock's risk is really the market? Daily returns for the US market and Microsoft,
2 January 1990 – 31 December 2020 (T = 7,812).

```bash
pip install -e ".[data]"
python projects/02-garch-volatility/run.py          # downloads French library + Yahoo data
python projects/02-garch-volatility/run.py --demo   # simulated data, no download
```

**Data.** The market return is the Kenneth French market excess return plus the risk-free
rate (a public proxy for the CRSP value-weighted index). Microsoft returns come from Yahoo
Finance adjusted closes.

## (a) Volatility clustering

Prior, stated before looking: the market should cluster *more*, because clustering comes
from common shocks that persist for months, while single-stock idiosyncratic news arrives
as one-off jumps that add large squared returns unrelated to the volatility regime.

| | Market | Microsoft |
| --- | --- | --- |
| Annualised volatility | 18.2% | 32.1% |
| Kurtosis | 13.5 | 9.5 |
| ρ₁ of squared returns | 0.320 | 0.181 |
| Average ρₖ(r²), lags 1–20 | 0.252 | 0.101 |
| Ljung–Box Q(20), squared returns | 10,795 | 1,794 |

The prior holds. Persistence turns out nearly identical (below), so the difference comes from
α: the GARCH-implied ρ₁(r²) = α(1 − αβ − β²)/(1 − 2αβ − β²) is 0.35 for the market and 0.24
for Microsoft, matching the ranking in the data.

## (b) GARCH(1,1) by maximum likelihood

Hand-coded likelihood ([`src/finmetrics/garch.py`](../../src/finmetrics/garch.py)) with
constraints enforced through a reparameterisation, Nelder–Mead then BFGS, and
**Bollerslev–Wooldridge robust standard errors** (the standardised residuals are fat-tailed).
The test suite checks the estimates against the `arch` package.

| | Market | Microsoft |
| --- | --- | --- |
| α | 0.110 (0.012) | 0.078 (0.024) |
| β | 0.873 (0.013) | 0.907 (0.030) |
| Persistence α + β | 0.984 | 0.986 |
| Long-run volatility | 17.4% | 33.9% |
| Half-life of a shock | 43 days | 48 days |
| Log likelihood (own code / `arch`) | −10,305.9 / −10,306.1 | −15,652.3 / −15,651.9 |

## (c) Is Microsoft's volatility just the market?

Fit the market model r_MSFT = a + b·r_mkt + e, then a GARCH on e. The systematic share of
Microsoft's conditional variance on day t is b²σ²_mkt,t / (b²σ²_mkt,t + σ²_e,t).

- β = 1.14, R² = 0.42: **58% of the variance is firm-specific.** Idiosyncratic volatility
  (24.4%) exceeds systematic volatility (20.8%).
- The residual has its own strong clustering (LR vs constant variance = 1,478) and is *more*
  persistent than the market (half-life 152 days vs 43).
- The systematic share is state-dependent: 0.19 in 1990–94, 0.63 in the 2008–09 crisis,
  0.89 in March–April 2020.

So the claim is false in general and roughly true only in market-wide crises. An index hedge
removes about 40% of Microsoft's variance on average, works best in crashes, and leaves most
of the risk in normal times.

## (d) One-month volatility forecast from 31 December 2020

E_T[σ²_{T+h}] = σ̄² + (α + β)^{h−1}(σ²_{T+1} − σ̄²), summed over 21 trading days.

- Volatility starts at 9.2% annualised, about half the 17.4% long-run level, and drifts up
  to about 12% by the end of January.
- One-month standard deviation: 3.1% (5.0% at the long-run level). A 1-in-20 bad month
  loses roughly 3.6–5%.
- Treat these as lower bounds: under normal shocks a 10% monthly loss is a 1-in-10,000
  event, yet 2% of rolling months since 1990 lost that much.

## Outputs

`acf_squared_returns.png`, `systematic_share.png`, `forecast.png` and `results.json` in `output/`.
