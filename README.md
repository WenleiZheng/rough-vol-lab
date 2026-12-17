# Rough volatility lab: smile, roughness and forecasting

![ci](https://github.com/WenleiZheng/rough-vol-lab/actions/workflows/ci.yml/badge.svg)

A small, tested Python lab around the rough-volatility literature. It answers three questions with simulations where the true answer is known, so each tool is checked before it is trusted on market data:

1. **Pricing.** Does a rough Bergomi model produce the steep short-dated equity skew that a diffusion cannot?
2. **Measuring roughness.** Do the standard Hurst estimators recover H, and what happens when the volatility series is observed with noise?
3. **Forecasting.** How does the rough-fractional predictor compare with naive, AR and HAR forecasts of log-volatility?

## What this is, and what it is not

- Everything below runs on **simulated data**. No market data is bundled or downloaded. The code can read a daily realized-variance CSV (`ROUGHVOL_DATA`, see below), but I have not run it on real data in this repo, so there is no empirical claim about SPX here.
- Not implemented: the Quadratic Rough Heston model, calibration to option quotes, joint SPX/VIX calibration. Those are the natural next steps (see the end).
- The point is the method and its pitfalls, not a verdict on whether rough models are practical.

## Method

| Piece | What the code does |
|---|---|
| `fbm.py` | Exact fractional Gaussian noise by circulant embedding (Davies-Harte), fractional Brownian motion. |
| `rbergomi.py` | Rough Bergomi (Bayer, Friz, Gatheral 2016). The Volterra process Y and the Brownian motion W are drawn jointly from their **exact** covariance (closed form with a hypergeometric function, checked against numerical integration in the tests). Only the Euler step of log S is approximate. Antithetic paths, S rescaled to mean 1. OTM options (puts below spot) priced by Monte Carlo, implied vol by root finding, ATM skew by a central difference at k = 0. |
| `roughness.py` | Scaling of `E|x(t+D) - x(t)|^q ~ D^(qH)` on log-volatility x (Gatheral, Jaisson, Rosenbaum 2018). Three estimators: multi-moment regression, variogram (q = 2), absolute moment (q = 1). |
| `forecast.py` | Out-of-sample h-step forecasts of log-vol: naive, unconditional mean, AR(22), HAR (1, 5, 22 days), and the rough-fractional predictor of GJR (eq. 5.1, kernel discretised on 250 lags and renormalised). Models are fitted on the first 60% of the sample and scored on the last 40%. |

Simulated log-volatility for experiments 2 and 3 is a fractional OU process, `dx = kappa (mu - x) dt + nu dB^H` with kappa = 0.003 per day (slow mean reversion), nu = 0.3, daily step. These values are my choice for illustration, not fitted to any data.

## Results

Reproduce everything with `python scripts/run_analysis.py` (about 3 seconds).

### 1. Rough Bergomi produces a skew that blows up at short maturities

Parameters: eta = 1.9, rho = -0.9, xi0 = 0.235^2, 200,000 antithetic paths, 100 steps per year. Absolute ATM skew `|d sigma_imp / d k|` at k = 0:

| H | T = 0.05 | 0.1 | 0.2 | 0.4 | 0.8 | 1.0 | fitted exponent | theory (H - 1/2) |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 0.830 | 0.733 | 0.592 | 0.455 | 0.343 | 0.314 | -0.34 | -0.40 |
| 0.25 | 0.740 | 0.691 | 0.600 | 0.503 | 0.412 | 0.385 | -0.23 | -0.25 |
| 0.50 | 0.338 | 0.374 | 0.387 | 0.384 | 0.362 | 0.351 | 0.01 | 0.00 |

At H = 0.5 (a classical stochastic-volatility model) the skew is flat in maturity. At H = 0.1 it is 2.6 times larger at T = 0.05 than at T = 1. The fitted exponent is a little above the theoretical one because the theory is the T -> 0 limit and the fit uses maturities up to one year on a coarse grid.

![Skew term structure](figures/skew_term_structure.png)

### 2. Hurst estimators work on clean data and are biased down by noise

Forty fractional-OU paths of 2,500 days per H. The three estimators agree to within 0.002. "Noisy" adds i.i.d. Gaussian noise with standard deviation 0.3 (equal to the daily increment of x), mimicking a noisy realized-volatility proxy.

| True H | Clean | Noisy |
|---|---|---|
| 0.1 | 0.101 | 0.044 |
| 0.2 | 0.200 | 0.106 |
| 0.3 | 0.299 | 0.185 |
| 0.5 | 0.494 | 0.373 |
| 0.7 | 0.678 | 0.565 |

Measurement error pushes the estimate towards zero, so a rough-looking estimate from a noisy proxy does not by itself prove the volatility is rough. This is the concern raised by Cont and Das ("Rough volatility: fact or artefact?"). The practical consequence is that any realized-variance input should come from high-frequency data, and the noise level should be reported with the estimate.

![Hurst recovery](figures/hurst_recovery.png)

### 3. Forecasting log-volatility

H = 0.15, 3,000 days, 20 simulated paths, mean squared error against the **latent** log-vol on the last 40% of each path. Lower is better. "Noise 0" gives the models the exact series; "noise 0.3" gives them the noisy proxy.

| Noise | Horizon | Naive | AR(22) | HAR | RFSV |
|---|---|---|---|---|---|
| 0 | 1 day | 0.0921 | 0.0709 | 0.0708 | 0.0712 |
| 0 | 5 days | 0.1479 | 0.1105 | 0.1097 | **0.1090** |
| 0 | 22 days | 0.2402 | 0.1739 | 0.1733 | **0.1724** |
| 0.3 | 1 day | 0.1831 | 0.0855 | 0.0859 | 0.1046 |
| 0.3 | 5 days | 0.2366 | 0.1185 | **0.1183** | 0.1236 |
| 0.3 | 22 days | 0.3307 | 0.1769 | **0.1761** | 0.1790 |

- With exact observations the rough predictor is level with HAR at one day and about 0.5% better at 5 and 22 days. I did not test whether that gap is statistically meaningful, and it is small.
- With a noisy proxy, AR and HAR clearly beat the rough predictor at short horizons, because the rough predictor treats the last observations as exact while the linear models learn to average the noise away.
- All three beat the naive forecast by a wide margin. The gain from a rough model depends on how clean the volatility input is, and in this simulation it is small even in the best case.

## Reproduce

```bash
pip install -e ".[dev]"
ruff check . && pytest -q        # 24 tests
python scripts/run_analysis.py   # results/results.json and three figures
```

Optional real-data section: `ROUGHVOL_DATA=daily_rv.csv python scripts/run_analysis.py` with columns `date` and `rv` (daily realized variance, not annualised volatility). It adds the Hurst estimates and the forecast comparison for that series to `results.json`. The input quality caveat from experiment 2 applies.

## Tests

- Closed-form covariances of the Volterra process against numerical integration; joint covariance positive semi-definite with Var(Y_1) = 1.
- fGn autocovariances and fBm variance `t^(2H)` against theory on 20,000 simulated paths.
- Simulated S has mean 1; skew is negative, steeper and decaying in maturity for H = 0.1 versus H = 0.5.
- Implied-vol inversion recovers the Black-Scholes input.
- Hurst estimators recover H on fBm within 0.03; noise biases H down.
- Rough predictor weights sum to 1; every model beats the unconditional mean at one day; end-to-end run of the script including the CSV loader.

## Next steps

1. Run the roughness and forecasting pipeline on a real 5-minute realized-variance series, with noise-robust estimators.
2. Replace the Monte Carlo smile by fast semi-analytic pricing and calibrate to option quotes across many dates to look at parameter stability.
3. Implement the Quadratic Rough Heston model and its joint SPX/VIX calibration.

## References

- Gatheral, Jaisson, Rosenbaum (2018), *Volatility is rough*, Quantitative Finance.
- Bayer, Friz, Gatheral (2016), *Pricing under rough volatility*, Quantitative Finance.
- McCrickerd, Pakkanen (2018), *Turbocharging Monte Carlo pricing for the rough Bergomi model*, Quantitative Finance.
- Cont, Das, *Rough volatility: fact or artefact?*.
- Davies, Harte (1987), *Tests for Hurst effect*, Biometrika.
