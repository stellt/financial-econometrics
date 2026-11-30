# Dynamic correlations and minimum-variance portfolios

How much do correlations between stocks move over time, and does it matter for building a
portfolio? Daily returns for Microsoft, Caterpillar, IBM, 3M and Merck,
2 January 1990 – 18 November 2026 (T = 9,289).

```bash
pip install -e ".[data]"
python projects/03-dcc-portfolios/run.py          # downloads Yahoo Finance data
python projects/03-dcc-portfolios/run.py --demo   # simulated data, no download
```

## Model: corrected DCC (Aielli)

Two steps ([`src/finmetrics/dcc.py`](../../src/finmetrics/dcc.py)): a GARCH(1,1) per stock gives
standardised residuals z_t; then

```
Q_t = (1 − a − b) S + a z*_{t−1} z*_{t−1}' + b Q_{t−1},     z*_t = diag(Q_t)^{1/2} z_t
R_t = diag(Q_t)^{−1/2} Q_t diag(Q_t)^{−1/2}
```

Engle's original DCC uses z_{t−1}z_{t−1}' instead, which makes the usual estimator of S
(the sample correlation of z) inconsistent. With Aielli's correction S = E[z*z*'], so S is
estimated by the sample second moment of z*, rescaled to a unit diagonal.

## Results

**Which pairs co-move?** Prior: Caterpillar–3M most correlated (same industrial cycle),
Microsoft–Merck least. The first half holds (0.48, the highest pair). The second half is
partly right: the least correlated stock is Merck, the defensive pharma name, which appears
in all three lowest pairs, but its weakest link is Caterpillar (0.25), not Microsoft (0.28).

| DCC parameter | Estimate |
| --- | --- |
| a | 0.011 (0.0007) |
| b | 0.984 (0.0012) |
| Half-life of a correlation shock | 142 days |
| LR test vs constant correlation | 1,404 (p ≈ 0) |

Each day's news moves correlations only slightly, but those moves persist for months, so
every pair swings over a wide range (several move from near zero to above 0.6).

**When do all correlations rise together?** The clearest spike is the 2008 financial crisis:
the average pairwise correlation (0.31 over the sample) peaks at 0.64 on 2 December 2008,
and even the lowest pair reaches 0.60. Smaller system-wide spikes: late 2011 (US downgrade,
euro debt crisis) and March–April 2020.

**Minimum-variance portfolios** w = Σ⁻¹1 / 1'Σ⁻¹1, shorting allowed:

| Stock | Static | DCC average | DCC 5th–95th pct |
| --- | --- | --- | --- |
| MSFT | 0.108 | 0.139 | −0.04 to 0.33 |
| CAT | 0.061 | 0.064 | −0.09 to 0.21 |
| IBM | 0.196 | 0.224 | 0.05 to 0.42 |
| MMM | 0.339 | 0.302 | 0.05 to 0.53 |
| MRK | 0.295 | 0.272 | 0.11 to 0.49 |

| Portfolio | Realised annualised volatility |
| --- | --- |
| Equal weights | 19.4% |
| Static full-sample weights | 18.6% |
| GARCH volatilities, constant correlation | 18.4% |
| DCC weights | **18.1%** |

The dynamic portfolio has the lowest realised risk even though the static weights use the
full sample (future information). But the gain is modest relative to the trading it needs:
turnover is about 17× per year, and at least one stock is held short on 32% of days.

**Implications.** A single covariance matrix hides how the optimal portfolio shifts across
regimes, and it is furthest from optimal in crises, exactly when diversification matters
most. Daily rebalancing to DCC weights would cost more than it saves; in practice you would
rebalance less often, smooth the weights, penalise turnover, or trade only outside a band,
and usually impose a short-sale constraint, which also stabilises the weights.

## Outputs

`correlations.png`, `mvp_weights.png` and `results.json` in `output/`.
