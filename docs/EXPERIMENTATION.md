# Experimentation

## Experimentation engine

`atlas.experiments.engine.ExperimentationEngine` translates a hypothesis into
a reproducible statistical experiment and executes it against actual historical
observations.

### Mandatory safeguards

* Chronological train / validation / test separation.
* Walk-forward validation.
* Embargo periods (overlapping labels excluded).
* Multiple-hypothesis-testing corrections (Bonferroni / Benjamini-Hochberg FDR).
* Out-of-sample evaluation.
* Look-ahead bias controls (only information publicly available at the
  decision time is used as a predictor).

### Statistical methods available

`atlas.statistics.tests` provides deterministic implementations:

* Pearson / Spearman correlation
* Cross-correlation (leads/lags)
* Lagged regression (OLS, robust SEs)
* Augmented Dickey-Fuller and KPSS stationarity tests
* Granger causality (statistical predictability — not economic causation)
* Engle-Granger cointegration
* Bootstrap confidence intervals
* Permutation testing
* Information coefficient (rank correlation of predictions vs outcomes)
* Multiple-testing adjustment (Bonferroni, FDR-BH, FDR-BY)

All calculations are performed by `scipy` / `statsmodels` / `numpy`. An LLM
never invents experiment results.

### Experiment results

Each experiment records: hypothesis ID, dataset version, feature and model
configuration, training/validation/test periods, methodology, sample size,
effect size, p-value, adjusted significance, confidence intervals, predictive
performance, robustness results, reproducibility metadata and conclusion
(supported / partially supported / rejected / inconclusive / requires further
investigation).

## Running experiments

```bash
# Run one autonomous research cycle (generates + tests a hypothesis)
atlas research discover AAPL --days 180

# Run the experiment for an existing hypothesis
atlas research run <hypothesis_id> --symbol AAPL --days 180

# List experiments
atlas experiments list

# Show an experiment
atlas experiments show <experiment_id>