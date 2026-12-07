# Research Methodology

## Core research cycle

Atlas operates a continuous loop:

1. **Observe** — collect financial and alternative data from providers.
2. **Discover** — identify potentially interesting relationships and anomalies.
3. **Hypothesise** — generate explicit, falsifiable trading hypotheses.
4. **Formalise** — convert hypotheses into measurable mathematical propositions.
5. **Experiment** — design and execute statistical tests.
6. **Validate** — evaluate predictive performance with rigorous out-of-sample testing.
7. **Backtest** — translate successful hypotheses into executable strategies.
8. **Evaluate** — measure risk-adjusted returns after realistic transaction costs.
9. **Refine** — modify unsuccessful hypotheses or investigate alternatives.
10. **Record** — preserve all experiments, results, evidence and conclusions.

## Prediction targets

### Directional price movement
Probability of significant upside / downside / no movement over configurable
horizons (5 min, 15 min, 1 h, 4 h, 1 day, 5 days, 20 days). Significant
movement is defined relative to instrument volatility (volatility-normalised
future returns), not a universal percentage threshold.

### Volatility movement
Probability of volatility increasing / decreasing, expected volatility and
expected change, across realised, rolling, intraday and implied volatility.

## Hypothesis structure

Every hypothesis is stored as a structured, falsifiable record including:
ID, title, description, economic rationale, mechanism, instruments, data
sources, independent/dependent variables, expected relationship, horizon,
required data, statistical test, null and alternative hypotheses, confounding
variables, limitations, success criteria, timestamps and status.

## Statistical safeguards (mandatory)

* Chronological train / validation / test separation.
* Walk-forward validation.
* Purged cross-validation where appropriate.
* Embargo periods for overlapping labels.
* Multiple-hypothesis-testing corrections (Bonferroni / Benjamini-Hochberg FDR).
* False-discovery-rate control.
* Out-of-sample evaluation.
* Survivorship-bias controls.
* Look-ahead-bias controls.
* Transaction-cost modelling.
* Robustness testing and sensitivity analysis.

A hypothesis succeeding after hundreds of uncorrected experiments is not
automatically significant; the total count of hypotheses and experiments is
tracked.

## Experiment outcomes

Supported / Partially supported / Rejected / Inconclusive / Requires further
investigation.

## Statistical significance vs tradable edge

Atlas distinguishes three separate milestones:

1. **Statistical predictive edge** — a significant out-of-sample relationship.
2. **Tradable economic edge** — profitable after realistic transaction costs.
3. **Risk-adjusted portfolio edge** — acceptable Sharpe/drawdown at portfolio
   level.

Statistical significance is necessary but not sufficient.

## Knowledge base

All hypotheses, experiments, results and conclusions are persisted. Semantic
retrieval lets new hypotheses reference prior experiments and avoid duplication.
Failed experiments are retained as valuable information. Every result must be
reproducible (dataset version, feature config, model config, seed, code hash).
