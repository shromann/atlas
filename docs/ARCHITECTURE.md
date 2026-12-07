# Atlas Architecture

## Design principles

* **Modular provider abstraction.** Each data source implements
  `atlas.data.providers.base.BaseProvider`. Providers are independently
  replaceable; the research engine is not coupled to any one provider.
* **Common normalised representation.** Every record is transformed into
  `atlas.data.normalisation.NormalisedRecord` (or a subclass), preserving
  source, original timestamp, publication timestamp, observation timestamp,
  ingestion timestamp, entities, instrument associations, data quality and the
  original source identifier.
* **Look-ahead bias control.** Atlas distinguishes when an *event* occurred
  (`original_timestamp`) from when the information *became publicly available*
  (`publication_timestamp`). Historical experiments may only use information
  genuinely available at the simulated decision time.
* **Deterministic statistics.** All statistical computations are performed by
  scientific Python libraries (`scipy`, `statsmodels`, `numpy`, `scikit-learn`).
  The LLM acts as coordinator and interpreter only; it never invents
  experiment results.
* **No live trading.** Atlas is a research and simulation platform. It does not
  place orders or access brokerage execution endpoints.

## Package structure

```
src/atlas/
├── cli/            # Typer command-line interface
├── core/           # Errors, settings
├── data/
│   ├── providers/  # BaseProvider + lse, newsdata, twscrape, synthetic, registry
│   ├── ingestion.py# Provider → store pipeline with look-ahead validation
│   ├── normalisation.py  # Common record schemas
│   └── storage.py  # DuckDB research store
├── features/       # Feature engineering (look-ahead safe)
├── hypotheses/     # Structured, falsifiable hypothesis schemas
├── experiments/    # Experimentation engine (chronological split, embargo, FDR)
├── statistics/     # Deterministic statistical tests
├── models/         # Baseline ML models
├── backtesting/    # Backtesting engine + risk metrics
├── knowledge/      # Persistent research knowledge base + semantic retrieval
├── reporting/      # Research reports
└── agents/         # Autonomous research orchestrator
```

## Persistence

* **DuckDB** (`atlas_research.duckdb`) for analytical storage and research
  metadata (hypotheses, experiments, results, backtests, audit log). Embedded,
  zero-operational-overhead, Parquet-native.
* **Parquet** exports for analytical tables.

## Provider integration status

| Source | Type | Integrated | Notes |
|---|---|---|---|
| lse-data | Python library (MIT) | ✅ adapter | Primary financial data; requires API key |
| NewsData.io | REST API | ✅ adapter | News/event intelligence; requires API key |
| twscrape | Python library (MIT) | ✅ adapter | X/Twitter social; requires authorised accounts |
| Synthetic | generator (MIT) | ✅ adapter | Offline demonstration only |
| gods-eye-view | Browser app (Node, MIT) | ❌ not a library | Context/visualisation only |
| brue | Trade-entry language (MIT) | ❌ not a data provider | Execution language; reference for backtesting |
| lse-terminal | Desktop IDE (MIT) | ❌ separate application | Reference architecture only |

See `docs/DATA_SOURCES.md` for the full integration assessment.

## Safety boundaries

* No autonomous live trading in the initial phase.
* Provider credentials in environment variables or a secrets manager (never
  committed).
* Audit log for agent decisions and research actions (`research_log` table).
* Failed experiments are preserved; they are valuable information.
