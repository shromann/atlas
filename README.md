# 🌏 atlas 
## Autonomous Quantitative Research & Alpha Discovery Engine

Atlas is a quantitative research laboratory for autonomously discovering,
testing and validating predictive relationships between real-world (alternative)
information and financial markets.

It is **not** a conventional prediction application and it does **not** place
live orders.  It is a research and simulation platform.

## Repository layout

```text
atlas/
├── pyproject.toml          # Project metadata & dependencies (uv)
├── README.md
├── .env.example            # Copy to .env and fill in provider credentials
├── config/                 # YAML configuration (providers, research, models)
├── src/atlas/              # Python package
│   ├── cli/                # Typer CLI (atlas ...)
│   ├── core/               # Errors, settings, container
│   ├── data/               # Providers, ingestion, normalisation, storage
│   ├── features/           # Feature engineering
│   ├── hypotheses/         # Structured hypothesis schemas
│   ├── experiments/        # Experimentation engine
│   ├── statistics/         # Deterministic statistical tests
│   ├── models/             # Baseline ML models
│   ├── backtesting/        # Backtesting engine + portfolio metrics
│   ├── portfolio/          # Portfolio-level risk metrics
│   ├── agents/             # Autonomous research orchestrator
│   ├── knowledge/          # Persistent research knowledge base
│   └── reporting/          # Research reports
├── tests/                  # Pytest suite
├── docs/                   # ARCHITECTURE, RESEARCH_METHODOLOGY, DATA_SOURCES, EXPERIMENTATION
└── examples/               # Offline synthetic-demonstration notebooks/scripts
```

## Quick start (offline, no credentials)

```bash
# Create a workspace
atlas init

# Sync synthetic (offline-demonstration) data
atlas data sync synthetic --symbol AAPL --days 180

# Run one autonomous research cycle
atlas research discover AAPL --days 180

# Produce a research report
atlas report
```

## Using real providers

Copy `.env.example` to `.env` and set the credentials you have:

* `ATLAS_LSE_API_KEY` / `LSE_API_KEY` — London Strategic Edge (lse-data)
* `NEWSDATA_API_KEY` / `ATLAS_NEWSDATA_API_KEY` — NewsData.io
* twscrape — authorised X/Twitter accounts (cookies), configured via its CLI

Then:

```bash
atlas data sync lse --symbol AAPL --days 180
```

Providers that are not configured raise a clear error rather than silently
skipping or fabricating data.

## Research philosophy

Atlas follows a continuous loop:

Observe → Discover → Hypothesise → Formalise → Experiment → Validate →
Backtest → Evaluate → Refine → Record

Mandatory safeguards: chronological train/validation/test separation,
walk-forward validation, embargo periods, multiple-testing corrections (FDR),
out-of-sample evaluation, look-ahead bias controls, and transaction-cost
modelling.

Statistical significance ≠ tradable edge.  Synthetic demonstration results
must never be presented as validated strategies.

## Development

```bash
uv sync --extra dev --extra financial --extra social --extra ml
uv run pytest
uv run ruff check src tests
uv run atlas --help
```
