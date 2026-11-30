# Predicting factor returns from their own past

Can monthly equity factor returns be forecast from their own history? I fit ARMA models to
four long-short factors, 1975–2025 (612 months), estimate each by regression and by exact
maximum likelihood, and test the forecasts out of sample on 2016–2025.

**Short answer:** there is statistically detectable but economically tiny dependence. Every
factor rejects "no autocorrelation" jointly, but no model beats the historical mean out of
sample by a significant margin.

## Data

Monthly value-weighted factor returns from the [JKP global factor database](https://jkpfactors.com)
(`usa_all_themes_monthly_vw_cap.csv`, free account required). Download the file, then:

```bash
python projects/01-factor-arma/run.py --data path/to/usa_all_themes_monthly_vw_cap.csv
python projects/01-factor-arma/run.py --demo   # simulated series, no download
```

| Factor | Long | Short | Mean (%/mo) | SD |
| --- | --- | --- | --- | --- |
| Size | small caps | large caps | 0.115 | 2.25 |
| Short-term reversal | last month's losers | last month's winners | 0.095 | 1.30 |
| Seasonality | same-calendar-month winners | losers | 0.125 | 0.58 |
| Low risk | low-risk stocks | high-risk stocks | 0.118 | 3.91 |

## Methods (all hand-coded, see [`src/finmetrics/arma.py`](../../src/finmetrics/arma.py))

- **Identification:** sample ACF/PACF, Ljung–Box Q(12).
- **Regression estimates:** OLS for AR models; two-step **Hannan–Rissanen** for models with
  MA terms (a long AR(12) supplies estimates of the unobserved innovations).
- **Exact maximum likelihood:** the Gaussian likelihood via the **prediction error
  decomposition**, with the **Kalman filter** started from the model's stationary
  distribution. This is exact rather than conditional on initial values, and avoids
  inverting a 612 × 612 covariance matrix. Nelder–Mead from several starts (zeros, the
  regression estimates, nested models), restricted to stationary and invertible parameters.
  Standard errors from the numerical Hessian.
- **Forecast evaluation:** one-step-ahead forecasts with fixed parameters, out-of-sample R²
  against the training-sample mean, and the **Diebold–Mariano** statistic. A variant
  re-estimates the model every 12 months on all data available.

## Results

**Identification.** All four Ljung–Box p-values are below 0.05, but few individual lags
are outside the ±1.96/√T bands. Models chosen from the ACF/PACF: AR(3) for size, MA(1) for
short-term reversal (a single negative spike at lag 1), ARMA(2,1) for seasonality (small
autocorrelations rising toward lags 11–12) and a constant mean for low risk.

**Estimation (full sample).** Pure AR and pure MA models agree closely across the two methods.
For ARMA(1,1) they differ sharply (short-term reversal: −0.56 / 0.46 by regression, −0.20 /
0.09 by MLE), because the AR and MA parts nearly cancel and the likelihood is flat. Only two
models clearly improve the fit: AR(3) over AR(1) for size (LR = 8.1, p = 0.018), and
ARMA(1,1) over AR(1) for seasonality (LR = 6.0, p = 0.014), through a small but very
persistent component (φ = 0.98, θ = −0.96).

**Out of sample, 2016–2025 (MLE, R² in %).**

| Factor | AR(1) | ARMA(1,1) | Chosen model |
| --- | --- | --- | --- |
| Size | 0.64 | 0.60 | **1.41** (AR(3)) |
| Short-term reversal | −1.71 | −2.80 | **−1.22** (MA(1)) |
| Seasonality | **−0.11** | −0.26 | −0.55 (ARMA(2,1)) |
| Low risk | **0.75** | **0.75** | 0.00 (constant) |

No Diebold–Mariano statistic exceeds 1.2 in absolute value. The in-sample gain for
seasonality does not carry over out of sample.

**What the preferred model says about next month.** For short-term reversal, MA(1) with
μ = 0.095% and θ = −0.111: December 2025's return of 0.333% beat its forecast by 0.304, so
part of it is expected to reverse, giving a January 2026 forecast of 0.061%. That is 0.03
percentage points below the mean, about 3% of a monthly standard deviation: economically
negligible.

## Outputs

`run.py` writes `acf_pacf.png`, `summary.csv` and a full `results.json` to `output/`.
