# AGENTS.md

Atlas is a Python 3.14 quantitative research/simulation platform: ingest market + alternative data, form hypotheses, run deterministic statistics, backtest, persist results in DuckDB, and explore them in a React dashboard. It never places live orders, and synthetic-demo results must never be presented as validated alpha.

## Setup and checks

- Use `uv`; `uv.lock` is authoritative. Python is pinned to 3.14 (`.python-version`).
- Full environment: `uv sync --extra dev --extra financial --extra social --extra ml --extra dashboard`. A base install lacks the dashboard, ML, and real-provider extras.
- Run the suite: `uv run pytest`. One test: `uv run pytest tests/test_phase10.py::test_campaign_creation -q`.
- Lint: `uv run ruff check src tests` (line length 100, target py314).
- No CI, pre-commit, or pytest config exists; the README commands are the only gate. `mypy` is configured strict in `pyproject.toml` but is not part of that gate.
- Tests are offline: each creates a temp DuckDB (`tmp_path`/`tempfile`), and twscrape is mocked. No external services are needed.

## Current repository traps

- `atlas.data` is absent. Most Phase 7–10 modules and 7 of 8 test files import `atlas.data.storage`, `.normalisation`, `.providers`, etc., but `src/atlas/data/` does not exist and was never committed. Root cause: `.gitignore`'s `data/` rule also matches `src/atlas/data/`. Until restored, `uv run atlas` and `uv run pytest` fail at import/collection (`tests/test_statistics.py` is the only test file that avoids `atlas.data`). When restoring or adding files there, use `git add -f src/atlas/data/...`; do not rename the package to dodge the ignore rule.
- Root `accounts.db` is a tracked twscrape account database containing password/cookie columns. Treat it as a secret: never print, copy, or extend it, and never commit real account material.
- `dashboard_frontend/node_modules/` is committed (about 7,600 of the repo's ~7,700 files). Exclude it from searches, never edit it, and don't commit dependency churn there. `package-lock.json` is also tracked.
- README and `PHASE7_PLAN.md` are ahead of the code: they describe `src/atlas/portfolio/`, `examples/`, and a complete `atlas.data` layer that are not present. The portfolio code that does exist is `src/atlas/strategies/portfolio.py`.
- `config/*.yaml` is not loaded anywhere under `src/`. Runtime settings come from `ATLAS_*` env vars / `.env` via `atlas.core.config.AtlasSettings`; editing YAML alone has no effect.
- The CLI hardcodes `DATA_DIR = "data"` and always opens `data/atlas_research.duckdb`; it ignores `ATLAS_DATA_DIR` and `load_settings()`.
- `atlas dashboard` starts uvicorn with `atlas.dashboard.api:create_app` and no store, so `create_app()` falls back to an in-memory DuckDB and shows no persisted research. Pass a `ResearchStore` to `create_app` to read real data.
- Two CLI names are registered twice: `discovery` and `campaign-dashboard`. Click keeps the later definition, silently shadowing the earlier one; use unique command names.

## Architecture entrypoints

- Persistence is centralized in `atlas.data.storage.ResearchStore` (DuckDB + Parquet exports, audit log). Domain classes receive a `store` in their constructor; `atlas.knowledge.store.KnowledgeStore` wraps it.
- Main flows: `atlas.agents.orchestrator.ResearchOrchestrator.run_cycle` (one symbol cycle), `atlas.experiments.engine.ExperimentationEngine` (one hypothesis), and `atlas.research.campaign_executor.CampaignExecutor` (end-to-end campaign pipeline).
- The CLI is a single Typer app in `src/atlas/cli/main.py` with `data`, `research`, `experiments`, `models`, `backtest`, `strategies`, and `graph` sub-apps. Handlers lazily import phase modules, so grep there for command names.
- Dashboard backend: `src/atlas/dashboard/api.py` (FastAPI, `/api/*`). Frontend: `dashboard_frontend/src` (React/Vite, proxy `/api` → `127.0.0.1:8000`). FastAPI serves `dashboard_frontend/dist` when it exists.
- Phase comments (`Phase 7`, `Phase 8`, …) mark module boundaries. Extend the existing package rather than adding parallel layers.

## Invariants to preserve

- All statistical results must come from deterministic numpy/scipy/statsmodels/sklearn code. The LLM coordinates and interprets; it never invents outcomes.
- Preserve look-ahead controls: use publication/availability timestamps, chronological train/validation/test splits, embargo periods, out-of-sample evaluation, and multiple-testing correction (default `fdr_bh`).
- Seed everything (default 42) and keep schema/version/reproducibility metadata with experiments.
- Pydantic v2 schemas use `extra="forbid"`; keep new fields explicit and versioned.
- Synthetic data (source `synthetic`) is an offline demonstration. Label it clearly and never describe it as validated or tradable alpha.

Read `docs/ARCHITECTURE.md`, `docs/RESEARCH_METHODOLOGY.md`, `docs/EXPERIMENTATION.md`, and `docs/DATA_SOURCES.md` before changing research behavior; code and tests override conflicting prose.
