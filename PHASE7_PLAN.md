# Atlas Phase 7 — Implementation Plan

**Phase 7: Portfolio Construction & Risk Management Layer**

Fills the empty `src/atlas/portfolio/` package and completes research
methodology milestone 3 — *"Risk-adjusted portfolio edge: acceptable
Sharpe/drawdown at portfolio level."* Connects backtests → portfolios →
risk-adjusted evaluation. No live trading (simulation only).

**Assumption:** Phases 1–6 are complete (data providers, normalisation,
DuckDB storage, hypotheses, experiments, statistics, models, backtesting,
knowledge base, reporting, autonomous agent). Phase 7 does not duplicate
any of those layers; it consumes them.

---

## 0. Design principles (follow existing patterns)

| Principle | Existing pattern to mirror |
|---|---|
| Pydantic schemas | `atlas.hypotheses.schemas`, `atlas.experiments.schemas` — `BaseModel`, `ConfigDict(extra="forbid")`, `Field(...)` |
| DuckDB storage | `atlas.data.storage.ResearchStore` — `TABLE_SCHEMA` + typed CRUD methods + `StorageError` wrapping |
| Provider abstraction | `atlas.data.providers.base` — `BaseProvider`, `ProviderConfig`, `Query`, registry (not needed here, but signals stay decoupled) |
| Deterministic math | `atlas.statistics.tests` — pure numpy/scipy/statsmodels, never LLM-invented |
| CLI | `atlas.cli.main` — Typer sub-apps + `rich` tables/panels + `AtlasError` handling |
| Look-ahead safety | Predictor/weights computed only from information available at rebalance time |
| Reproducibility | Seed, config version, code hash stored with every portfolio |

---

## 1. New files to create

| Path | Purpose |
|---|---|
| `src/atlas/portfolio/__init__.py` | Package marker; re-exports `PortfolioEngine`, `RiskMetrics`, schemas. Mirrors `atlas.backtesting.__init__` style (single `engine.py` module). |
| `src/atlas/portfolio/schemas.py` | Pydantic schemas: `WeightMethod` (enum), `RebalanceFrequency` (enum), `PortfolioConfig`, `PortfolioPosition`, `PortfolioSnapshot`, `PortfolioResult`, `RiskMetrics`. |
| `src/atlas/portfolio/risk.py` | Deterministic risk metrics: volatility, VaR/CVaR (historical), max drawdown, Sharpe/Sortino/Calmar, beta vs benchmark, correlation matrix, concentration (Herfindahl), turnover. Pure numpy/pandas; reuses `atlas.statistics.tests` where applicable. |
| `src/atlas/portfolio/construction.py` | Portfolio construction from signals: equal-weight, inverse-vol (risk parity), mean-variance (numpy closed-form, optional `cvxpy` fallback), Kelly-fraction sizing, concentration caps, per-position position-size limits. Look-ahead safe (weights from data available at rebalance time only). |
| `src/atlas/portfolio/engine.py` | `PortfolioEngine`: takes backtest `Trade`/signal frames → rebalanced portfolio equity curve, positions, snapshots; models transaction costs; emits `PortfolioResult`. Thin orchestration layer like `atlas.backtesting.engine.BacktestEngine`. |
| `tests/test_portfolio.py` | Pytest suite: risk metrics on synthetic fixtures, construction weight constraints, engine end-to-end with in-memory DuckDB, look-ahead safety test. Mirrors `tests/test_storage.py` style (`tmp_path`, `ResearchStore(str(db))`). |

No new dependencies required: numpy + pandas (already core deps). Mean-variance uses a numpy closed-form fallback; `cvxpy` is **not** added to `pyproject.toml` (kept optional/out of scope).

---

## 2. Existing files to modify

### `src/atlas/data/storage.py`
Add portfolio tables to `TABLE_SCHEMA` and CRUD methods to `ResearchStore`.

Changes:
1. Append four `CREATE TABLE IF NOT EXISTS` statements to `TABLE_SCHEMA` (see §3).
2. Add methods:
   - `insert_portfolio(fields) -> UUID`
   - `get_portfolio(portfolio_id) -> Optional[dict]`
   - `list_portfolios() -> pd.DataFrame`
   - `insert_portfolio_position(fields) -> UUID`
   - `get_portfolio_positions(portfolio_id) -> pd.DataFrame`
   - `insert_portfolio_snapshot(fields) -> UUID`
   - `get_portfolio_snapshots(portfolio_id) -> pd.DataFrame`
   - `insert_portfolio_risk_metric(fields) -> UUID`
   - `get_portfolio_risk_metrics(portfolio_id) -> pd.DataFrame`
3. Each mutating method calls `self._log(...)` for the audit log, matching `insert_hypothesis`/`insert_experiment` style.

Pattern to copy: the generic `cols = list(fields.keys()); placeholders; INSERT ... ON CONFLICT` used in `insert_hypothesis`.

### `src/atlas/cli/main.py`
Add a `portfolio` Typer sub-app and register it.

Changes:
1. Import: `from atlas.portfolio.engine import PortfolioEngine` and `from atlas.portfolio.schemas import PortfolioConfig, WeightMethod, RebalanceFrequency`.
2. After `backtest_app` registration, add:
   ```python
   portfolio_app = typer.Typer(help="Portfolio construction and risk management (simulation only)")
   app.add_typer(portfolio_app, name="portfolio")
   ```
3. Add commands (see §5).

### `config/research.yaml`
Add a `portfolio:` section with defaults (initial capital, transaction cost bps, default weight method, concentration cap, risk thresholds). Mirrors existing top-level keys (`research:`, `providers:`, `models:`).

### `pyproject.toml`
No change required (numpy/pandas already core dependencies). Note in plan that `cvxpy` is deliberately NOT added.

---

## 3. New database tables (SQL schema)

All tables versioned (`version INTEGER DEFAULT 1`) and UUID primary keys, consistent with existing `TABLE_SCHEMA` style in `storage.py`. Foreign keys reference `portfolios(portfolio_id)`.

```sql
CREATE TABLE IF NOT EXISTS portfolios (
    portfolio_id UUID PRIMARY KEY,
    name VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    weight_method VARCHAR NOT NULL,
    initial_capital DOUBLE NOT NULL,
    transaction_cost_bps DOUBLE NOT NULL DEFAULT 0,
    concentration_cap DOUBLE,            -- max weight per position (0..1)
    symbols VARCHAR[],
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    created_timestamp TIMESTAMPTZ NOT NULL,
    version INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS portfolio_positions (
    position_id UUID PRIMARY KEY,
    portfolio_id UUID NOT NULL,
    symbol VARCHAR NOT NULL,
    position_date DATE NOT NULL,
    size DOUBLE NOT NULL,
    weight DOUBLE NOT NULL,
    price DOUBLE NOT NULL,
    value DOUBLE NOT NULL,
    FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id)
);

CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    snapshot_id UUID PRIMARY KEY,
    portfolio_id UUID NOT NULL,
    snapshot_date DATE NOT NULL,
    equity DOUBLE NOT NULL,
    cash DOUBLE NOT NULL,
    gross_exposure DOUBLE NOT NULL,
    net_exposure DOUBLE NOT NULL,
    turnover DOUBLE NOT NULL DEFAULT 0,
    daily_return DOUBLE,
    FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id)
);

CREATE TABLE IF NOT EXISTS portfolio_risk_metrics (
    metric_id UUID PRIMARY KEY,
    portfolio_id UUID NOT NULL,
    as_of_date DATE NOT NULL,
    volatility DOUBLE,
    sharpe_ratio DOUBLE,
    sortino_ratio DOUBLE,
    calmar_ratio DOUBLE,
    max_drawdown DOUBLE,
    var_95 DOUBLE,
    cvar_95 DOUBLE,
    beta DOUBLE,
    correlation_matrix JSON,
    concentration DOUBLE,          -- Herfindahl
    turnover DOUBLE,
    FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id)
);
```

---

## 4. CLI commands to add

All under `atlas portfolio ...`; output via `rich` tables/panels, matching `cli/main.py` conventions (`_store()`, try/finally `store.close()`, `console.print`).

| Command | Arguments/options | Behavior |
|---|---|---|
| `atlas portfolio build` | `--strategy-id`, `--symbols` (comma list), `--start`, `--end`, `--method` (equal_weight\|risk_parity\|mean_variance), `--initial-capital`, `--transaction-cost-bps`, `--concentration-cap` | Builds a portfolio from stored backtest signals for the strategy; persists portfolio + positions + snapshots + risk metrics; prints summary table. |
| `atlas portfolio risk` | `--portfolio-id`, `--as-of` (optional date) | Recomputes and shows `RiskMetrics` for a portfolio; stores result in `portfolio_risk_metrics`. |
| `atlas portfolio list` | — | Lists portfolios (id, name, strategy, method, capital, created). |
| `atlas portfolio show` | `<portfolio-id>` | Shows portfolio config, latest snapshot equity, and key risk metrics as JSON/markdown. |
| `atlas portfolio rebalance` | `--portfolio-id`, `--frequency` (weekly\|monthly) | Re-runs construction at the given frequency over the stored history; updates positions/snapshots. |

---

## 5. Acceptance criteria → code mapping

| # | Acceptance criterion | Code location |
|---|---|---|
| AC1 | Construct a portfolio from backtested strategy signals across multiple symbols, with configurable weighting (equal / risk parity / mean-variance). | `portfolio/construction.py` (`build_weights`), `portfolio/engine.py` (`PortfolioEngine.run`); CLI `portfolio build --method ...` |
| AC2 | Position sizing respects concentration caps and transaction costs are modelled realistically (bps per trade, slippage). | `portfolio/construction.py` (cap enforcement), `portfolio/engine.py` (cost deduction from capital); CLI `--concentration-cap`, `--transaction-cost-bps` |
| AC3 | Risk metrics (volatility, VaR/CVaR, Sharpe/Sortino/Calmar, max drawdown, beta, correlation, concentration, turnover) computed deterministically and stored. | `portfolio/risk.py` (all metric functions), `storage.py` `insert_portfolio_risk_metric` + `portfolio_risk_metrics` table; CLI `portfolio risk` |
| AC4 | Portfolio results persisted to DuckDB and retrievable via CLI; fully reproducible (seed, config, weight method, versions). | `storage.py` `portfolios`/`portfolio_positions`/`portfolio_snapshots` tables + CRUD; `schemas.py` `PortfolioConfig` carries `version`/`seed`; CLI `portfolio list`/`show` |
| AC5 | Risk-adjusted evaluation distinguishes statistical edge from tradable portfolio edge (Sharpe and drawdown thresholds). | `portfolio/risk.py` thresholds; CLI `portfolio show` prints Sharpe/drawdown vs thresholds from `config/research.yaml` `[portfolio]` |
| AC6 | Look-ahead safety: portfolio weights use only information available at each rebalance time (no future leakage). | `portfolio/engine.py` rebalance loop (weights from data up to rebalance date only); test in `tests/test_portfolio.py` |
| AC7 | All commands work offline with synthetic demonstration data; no provider credentials required. | `portfolio/engine.py` accepts in-memory signal frames; tests use `ResearchStore(":memory:")` + synthetic signals |

---

## 6. Testing approach

- `tests/test_portfolio.py` using pytest + `tmp_path` DuckDB (`ResearchStore(str(db))`).
- Fixtures: synthetic price/signal frames; expected weights sum to 1, respect caps, no future dates used.
- Deterministic: fixed seeds, fixed expected metric values on fixture data.
- Run with `uv run pytest tests/test_portfolio.py` and `uv run ruff check src tests`.

---

## 7. What Phase 7 deliberately does NOT do

- No live trading / broker execution (platform safety boundary).
- No new provider integration (signals come from existing backtests/storage).
- No new Python dependencies beyond numpy/pandas (already present).
- No changes to `atlas.statistics.tests`, `atlas.backtesting`, `atlas.agents`, or `atlas.knowledge` (consumed as-is).
- No `cvxpy` dependency (mean-variance uses a numpy closed-form; out of scope to add a heavy solver).
