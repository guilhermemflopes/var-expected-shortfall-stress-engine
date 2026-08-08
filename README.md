# VaR, Expected Shortfall, and Stress Testing Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guilhermemflopes/var-expected-shortfall-stress-engine/blob/main/var_expected_shortfall_stress_engine.ipynb)

An auditable Google Colab market-risk research project for a static $10 million multi-asset ETF portfolio. The engine compares seven one-day VaR and Expected Shortfall models, attributes risk to holdings, validates rolling forecasts without look-ahead, replays historical crises, evaluates hypothetical shocks, and packages decision-ready tables and charts.

This project is intentionally framed as model-risk research—not as a validated production or regulatory capital system.

## Research question

How much does measured tail risk change when the same portfolio is evaluated with empirical, parametric, volatility-filtered, simulation, and extreme-value models—and do those models remain reliable when volatility clusters?

The central result is that model choice materially changes the answer. On the verified public-data run through **2026-08-07**, one-day 99% VaR ranges from **$163,769 to $216,642**, while 99% Expected Shortfall ranges from **$187,625 to $293,592**. Historical Simulation estimates **$181,841 VaR** and **$225,184 ES**.

![99% model comparison](var_es_stress_outputs/01_risk_model_comparison.png)

## Portfolio

| Ticker | Exposure | Weight |
|---|---|---:|
| SPY | U.S. large-cap equity | 35% |
| TLT | Long U.S. Treasuries | 25% |
| GLD | Gold | 15% |
| EEM | Emerging-market equity | 15% |
| HYG | High-yield credit | 10% |

The verified run contains **4,862 aligned daily return observations** from 2007-04-12 through 2026-08-07. The portfolio's annualized volatility is **11.66%**, maximum drawdown is **−30.90%**, and worst one-day return is **−5.87%**.

## What the engine implements

- Historical Simulation with an explicit higher-order-statistic VaR convention and exact probability-mass ES.
- Gaussian VaR/ES using Ledoit–Wolf covariance shrinkage.
- Fitted univariate Student-t portfolio risk.
- Causal RiskMetrics-style EWMA volatility.
- Filtered Historical Simulation with rolling residual normalization.
- Multivariate Student-t Monte Carlo with 100,000 seeded scenarios.
- EVT Peaks Over Threshold using a Generalized Pareto tail fit.
- Euler component VaR and additive historical component ES.
- Conditional tail-correlation diagnostics, explicitly separated from copula tail dependence.
- Strictly out-of-sample rolling VaR forecasts with Kupiec, Christoffersen independence, and conditional-coverage tests.
- Historical crisis replay, worst rolling windows, editable hypothetical shocks, covariance breakdown, and minimum-Mahalanobis reverse stress.
- Optional fail-soft FRED macro context, controlled synthetic fallback, export gating, input hashing, and run metadata.

## The important validation finding

Two of four rolling 99% VaR models pass unconditional Kupiec coverage at the 5% level, but **all four fail Christoffersen independence**. Their exceptions cluster in stress regimes, and every conditional-coverage p-value is below 0.001.

That is not a failed project—it is the main research result. Reasonable average exception counts can conceal time-varying risk and clustered model failures.

![FHS backtest](var_es_stress_outputs/02_fhs_var_backtest.png)

## Stress results

- Worst historical replay: **Inflation / rates shock, −23.27% of NAV**.
- Lehman / deleveraging replay: approximately **−22.15% of NAV**.
- Worst hypothetical scenario: **Liquidity crisis, −15.95% of NAV**.
- Reverse stress solves for the minimum covariance-distance asset shock that produces a **10% one-day portfolio loss**.

Historical scenarios include the first event-day return by measuring from the final close strictly before each scenario start.

![Stress scenario comparison](var_es_stress_outputs/03_stress_scenarios.png)

## Run it in Google Colab

1. Upload `var_expected_shortfall_stress_engine.ipynb` to Google Colab.
2. Select **Runtime → Run all**.
3. Allow the first cell to install the pinned dependencies.
4. Download `var_es_stress_outputs.zip` from the final executable cell.

The notebook requires internet access for Yahoo Finance. FRED is optional: the verified release recorded it as unavailable and completed every portfolio-risk calculation normally.

## Project files

| File | Purpose |
|---|---|
| `var_expected_shortfall_stress_engine.ipynb` | Clean Colab notebook for rerunning. |
| `var_expected_shortfall_stress_engine_executed.ipynb` | Sanitized, recruiter-friendly notebook with verified outputs embedded. |
| `var_es_stress_outputs/` | Tables, metadata, and three publication-ready PNGs. |
| `var_es_stress_outputs.zip` | Downloadable report-artifact bundle created by the notebook. |
| `requirements.txt` | Exact tested dependency versions. |
| `build_publication_notebook.py` | Deterministic notebook-source generator used for maintenance. |

## Data lineage and reproducibility

- Primary market data: Yahoo Finance auto-adjusted ETF closes.
- Optional macro context: keyless FRED CSV endpoints.
- Frozen request end: `2026-08-08`, which is exclusive and therefore targets data through `2026-08-07`.
- Model version: `1.3.0-publication`.
- Random seed: `42`.
- Each run records configuration, dependency versions, active holdings, data mode, timestamps, optional-source status, and a SHA-256 hash of the cleaned price frame.

The configuration is reproducible and the input vintage is auditable. Yahoo may revise adjusted history, however, so the stored hash identifies a vintage but cannot reconstruct vendor data that later changes.

## Limitations

- Static linear holdings; no options, nonlinear Greeks, turnover, transaction costs, liquidity horizons, or intraday marks.
- Public adjusted closes are not institutional golden-source data.
- VaR coverage tests do not validate Expected Shortfall; an institutional extension should add an ES backtest such as ESR or Acerbi–Székely.
- EVT uses a fixed 90% threshold and only 94 exceedances in the verified run; parameter uncertainty is not modeled.
- The multivariate-t model imposes symmetric elliptical dependence and one common tail parameter.
- Conditional Pearson correlation on portfolio-loss dates is exploratory and selection-biased; it is not a tail-dependence coefficient.
- Optional FRED data were unavailable during the verified run and are disclosed in `run_metadata.json`.

## License and disclaimer

Original code is released under the MIT License. Third-party market and macro data remain subject to their providers' terms; the license does not grant redistribution rights to those data.

This repository is educational research, not investment advice, a trading recommendation, or a regulatory risk model.

## Resume bullet

Built an auditable Python market-risk research engine comparing Historical, parametric, EWMA/FHS, Monte Carlo, and EVT VaR/Expected Shortfall models, with Kupiec–Christoffersen validation, additive tail-risk attribution, crisis replay, reverse stress testing, and controlled report exports.
