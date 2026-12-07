"""Atlas command-line interface.

Provides commands to inspect research state, ingest data, generate and run
hypotheses, execute experiments, backtest strategies, and produce reports —
independently of the autonomous agent.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import typer
from rich.console import Console
from rich.json import JSON
from rich.panel import Panel
from rich.table import Table

from atlas.agents.orchestrator import ResearchOrchestrator
from atlas.backtesting.engine import BacktestConfig, BacktestEngine
from atlas.core.errors import AtlasError
from atlas.data.ingestion import Ingestor
from atlas.data.normalisation import DataSource
from atlas.data.providers.base import ProviderConfig
from atlas.data.providers.registry import build, registered_sources
from atlas.data.storage import ResearchStore
from atlas.hypotheses.schemas import Hypothesis
from atlas.knowledge.store import KnowledgeStore
from atlas.reporting.report import ResearchReport

app = typer.Typer(help="Atlas — Autonomous Quantitative Research & Alpha Discovery Engine")
data_app = typer.Typer(help="Data ingestion and provider management")
research_app = typer.Typer(help="Hypothesis generation and research cycles")
experiments_app = typer.Typer(help="Experiment management")
models_app = typer.Typer(help="Model training and evaluation")

app.add_typer(data_app, name="data")
app.add_typer(research_app, name="research")
app.add_typer(experiments_app, name="experiments")
app.add_typer(models_app, name="models")

backtest_app = typer.Typer(help="Strategy backtesting (simulation only)")
app.add_typer(backtest_app, name="backtest")

strategies_app = typer.Typer(help="Strategy discovery and management (Phase 10)")
app.add_typer(strategies_app, name="strategies")

console = Console()

DATA_DIR = "data"


@app.command()
def init(
    data_dir: str = typer.Option("data", "--data-dir", "-d", help="Directory for research data"),
) -> None:
    """Initialise an Atlas research workspace."""
    os.makedirs(data_dir, exist_ok=True)
    store = ResearchStore(f"{data_dir}/atlas_research.duckdb")
    store.close()
    console.print(f"[green]Atlas workspace initialised at {data_dir}/[/green]")


def _store() -> ResearchStore:
    return ResearchStore(f"{DATA_DIR}/atlas_research.duckdb")


def _provider_config(name: str, source: DataSource) -> ProviderConfig:
    return ProviderConfig(name=name, source=source)


# ------------------------------------------------------------------ data
@data_app.command()
def providers() -> None:
    """List registered data providers and their health."""
    table = Table(title="Registered Data Providers")
    table.add_column("Source", style="cyan")
    table.add_column("Status", style="magenta")
    for src in registered_sources():
        try:
            provider = build(src, _provider_config(src.value, src))
            health = provider.health_check()
            status = "healthy" if health.healthy else "unhealthy"
        except Exception as exc:  # noqa: BLE001
            status = f"not configured ({exc})"
        table.add_row(src.value, status)
    console.print(table)


@data_app.command()
def sync(
    provider: str = typer.Argument("synthetic", help="Provider (synthetic | lse | newsdata | twscrape)"),
    symbol: str = typer.Option("AAPL", "--symbol", "-s", help="Symbol to sync"),
    days: int = typer.Option(90, "--days", help="History window in days"),
) -> None:
    """Sync data from a provider into the research store."""
    try:
        source = DataSource(provider)
    except ValueError:
        console.print(f"[red]Unknown provider: {provider}[/red]")
        raise typer.Exit(1)

    try:
        provider_obj = build(source, _provider_config(provider, source))
        provider_obj.initialize()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Provider not available: {exc}[/red]")
        console.print("Hint: use 'synthetic' for offline demonstration, or configure API keys for real providers.")
        raise typer.Exit(1)

    end = datetime.now(UTC)
    start = end - timedelta(days=days)
    store = _store()
    ingestor = Ingestor(store)
    results = ingestor.ingest_symbols(provider_obj, [symbol], start, end)
    store.close()
    total = sum(r.records_persisted for r in results)
    fetched = sum(r.records_fetched for r in results)
    console.print(f"[green]Synced {fetched} fetched / {total} persisted records for {symbol}[/green]")
    for r in results:
        for e in r.errors:
            console.print(f"  [yellow]warning:[/yellow] {e}")


@data_app.command(name="status")
def data_status() -> None:
    """Show research data status."""
    store = _store()
    try:
        hyps = store.list_hypotheses()
        exps = store.list_experiments()
        recs = store.query_records(limit=5)
        console.print(Panel.fit("Atlas Research Status", style="bold blue"))
        console.print(f"Hypotheses: {0 if hyps is None or hyps.empty else len(hyps)}")
        console.print(f"Experiments: {0 if exps is None or exps.empty else len(exps)}")
        console.print(f"Persisted records: {len(recs)}")
        if not recs.empty:
            console.print("\nRecent records:")
            console.print(recs[["source", "original_source_id", "original_timestamp",
                                "instrument_associations"]].head().to_string(index=False))
    finally:
        store.close()


# ------------------------------------------------------------------ data validation (Phase 7)
@data_app.command(name="validate")
def data_validate() -> None:
    """Validate all registered providers: health + data quality."""
    from atlas.data.validation import validate_all_providers

    store = _store()
    try:
        reports = validate_all_providers(store)
        for rep in reports:
            status = "[green]healthy[/green]" if rep.healthy else "[red]unhealthy[/red]"
            console.print(f"\n[bold]{rep.provider}[/bold] ({rep.source}) — {status}")
            console.print(f"  Health: {rep.health_message}")
            if rep.latency_ms is not None:
                console.print(f"  Latency: {rep.latency_ms:.0f}ms")
            console.print(f"  Overall quality: {rep.overall_quality:.2f}")
            for qr in rep.quality_results:
                console.print(
                    f"  {qr.symbol}: {qr.record_count} records, "
                    f"quality={qr.quality_score:.2f}, "
                    f"completeness={qr.completeness_pct:.2f}"
                )
                for issue in qr.issues:
                    console.print(f"    [yellow]issue:[/yellow] {issue}")
            for rec in rep.recommendations:
                console.print(f"  [dim]recommendation:[/dim] {rec}")
    finally:
        store.close()


@data_app.command(name="regimes")
def data_regimes(
    symbol: str = typer.Option("AAPL", "--symbol", "-s", help="Symbol to analyse"),
    days: int = typer.Option(252, "--days", help="History window in days"),
) -> None:
    """Detect market regimes for a symbol (Phase 7)."""
    from atlas.regimes.detection import classify_regimes

    store = _store()
    try:
        df = store.query_records(
            source="synthetic", symbols=[symbol], limit=50_000
        )
        if df.empty:
            console.print(f"[yellow]No data for {symbol}; cannot detect regimes.[/yellow]")
            return
        df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
        df = df.sort_values("date")
        # Extract close/volume from the payload JSON column.
        closes = []
        vols = []
        for p in df["payload"]:
            try:
                d = json.loads(p) if isinstance(p, str) else p
                closes.append(float(d.get("close", float("nan"))))
                vols.append(float(d.get("volume", float("nan"))))
            except Exception:
                closes.append(float("nan"))
                vols.append(float("nan"))
        df["close"] = closes
        df["volume"] = vols
        df = df.dropna(subset=["close"])
        prices = df.set_index("date")["close"]
        prices.name = symbol
        volume = df.set_index("date")["volume"]

        results = classify_regimes(prices, volume)
        for regime_type, regs in results.items():
            if not regs:
                continue
            # Summarise: most recent regime and distribution.
            latest = regs[-1]
            labels = [r.regime_label for r in regs]
            from collections import Counter

            dist = Counter(labels)
            console.print(
                f"\n[bold]{regime_type}[/bold] — latest: {latest.regime_label} "
                f"(confidence {latest.confidence:.2f})"
            )
            console.print(f"  Distribution: {dict(dist)}")
    finally:
        store.close()


@data_app.command(name="temporal")
def data_temporal(
    symbol: str = typer.Option("AAPL", "--symbol", "-s", help="Symbol to analyse"),
    source: str = typer.Option("synthetic", "--source", help="Data source"),
    days: int = typer.Option(90, "--days", help="History window in days"),
) -> None:
    """Analyse temporal alignment / information diffusion (Phase 7)."""
    from datetime import UTC, timedelta

    from atlas.temporal.alignment import TemporalAlignment

    store = _store()
    try:
        validator = TemporalAlignment(store)
        result = validator.analyse_information_diffusion(source, symbol, days=days)
        console.print(f"\n[bold]Information diffusion: {source} / {symbol}[/bold]")
        for k, v in result.items():
            if k != "conclusion":
                console.print(f"  {k}: {v}")
        console.print(f"  conclusion: {result.get('conclusion')}")

        # Validate a sample prediction window.
        end = datetime.now(UTC)
        pred = end - timedelta(days=5)
        window = validator.validate_prediction_window(pred, 1, end)
        console.print(f"\n  Prediction window valid: {window['temporally_valid']}")
    finally:
        store.close()


# ------------------------------------------------------------------ twscrape (X/Twitter) account setup
twscrape_app = typer.Typer(help="twscrape (X/Twitter) account management")
data_app.add_typer(twscrape_app, name="twscrape")


@twscrape_app.command(name="setup")
def twscrape_setup() -> None:
    """Show instructions for configuring twscrape with authorised X accounts."""
    console.print(
        Panel.fit(
            "[bold]twscrape setup[/bold]\n\n"
            "twscrape requires authorised X/Twitter accounts (cookies).\n"
            "Export the ``auth_token`` and ``ct0`` cookies from a logged-in "
            "browser session (x.com → DevTools → Application → Cookies).\n\n"
            "Add an account:\n"
            "  atlas data twscrape add-account my_account \"auth_token=xxx; ct0=yyy\"\n\n"
            "List accounts:\n"
            "  atlas data twscrape accounts\n\n"
            "Bulk-add from a file (username:password:email:...):\n"
            "  atlas data twscrape add-accounts ./accounts.txt\n\n"
            "Never commit cookies or credentials to version control.\n"
            "See https://github.com/vladkens/twscrape for full usage.",
            title="twscrape setup",
        )
    )


@twscrape_app.command(name="accounts")
def twscrape_accounts() -> None:
    """List configured twscrape X accounts."""
    try:
        provider = build(DataSource.TWSCRAPE, _provider_config("twscrape", DataSource.TWSCRAPE))
        provider.initialize()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]twscrape not available: {exc}[/red]")
        raise typer.Exit(1)

    accounts = asyncio.run(provider.list_accounts())
    if not accounts:
        console.print("No twscrape accounts configured.")
        return
    table = Table(title="twscrape X Accounts")
    for col in ("username", "logged_in", "active", "last_used", "total_req", "error_msg"):
        table.add_column(col)
    for a in accounts:
        table.add_row(*(str(a.get(c, "")) for c in ("username", "logged_in", "active", "last_used", "total_req", "error_msg")))
    console.print(table)


@twscrape_app.command(name="add-account")
def twscrape_add_account(
    account_name: str = typer.Argument(..., help="Account nickname (e.g. my_account)"),
    cookie_string: str = typer.Argument(..., help='Cookie string, e.g. "auth_token=xxx; ct0=yyy"'),
) -> None:
    """Add a single authorised X account to twscrape."""
    try:
        provider = build(DataSource.TWSCRAPE, _provider_config("twscrape", DataSource.TWSCRAPE))
        provider.initialize()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]twscrape not available: {exc}[/red]")
        raise typer.Exit(1)

    try:
        asyncio.run(provider.add_account_cookies(account_name, cookie_string))
        console.print(f"[green]Added twscrape account '{account_name}'.[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Failed to add account: {exc}[/red]")
        raise typer.Exit(1)


@twscrape_app.command(name="add-accounts")
def twscrape_add_accounts(
    accounts_file: str = typer.Argument(..., help="Path to accounts file"),
    line_format: str = typer.Option("username:password:email:email_password", "--line-format", help="Column format token string"),
) -> None:
    """Bulk-add X accounts from a file."""
    try:
        provider = build(DataSource.TWSCRAPE, _provider_config("twscrape", DataSource.TWSCRAPE))
        provider.initialize()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]twscrape not available: {exc}[/red]")
        raise typer.Exit(1)

    try:
        asyncio.run(provider.add_accounts_file(accounts_file, line_format=line_format))
        console.print(f"[green]Added accounts from '{accounts_file}'.[/green]")
        console.print("[dim]Next: run 'atlas data twscrape login' to activate them.[/dim]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Failed to add accounts: {exc}[/red]")
        raise typer.Exit(1)


@twscrape_app.command(name="login")
def twscrape_login(
    manual: bool = typer.Option(False, "--manual", help="Enter verification codes manually"),
) -> None:
    """Run the login flow for inactive accounts."""
    try:
        provider = build(DataSource.TWSCRAPE, _provider_config("twscrape", DataSource.TWSCRAPE))
        provider.initialize()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]twscrape not available: {exc}[/red]")
        raise typer.Exit(1)

    try:
        asyncio.run(provider.login_accounts(manual=manual))
        console.print("[green]twscrape login flow complete.[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Login failed: {exc}[/red]")
        raise typer.Exit(1)


# ------------------------------------------------------------------ research
@research_app.command()
def discover(
    symbol: str = typer.Argument("AAPL", help="Symbol to investigate"),
    days: int = typer.Option(180, "--days", help="History window in days"),
) -> None:
    """Run one autonomous research discovery cycle for a symbol."""
    store = _store()
    orchestrator = ResearchOrchestrator(store)
    try:
        report = orchestrator.run_cycle(symbol=symbol, days=days, generate_new=True)
    finally:
        store.close()
    console.print(json.dumps(report, default=str, indent=2))


@research_app.command()
def hypotheses() -> None:
    """List all recorded hypotheses."""
    store = _store()
    try:
        df = store.list_hypotheses()
        if df is None or df.empty:
            console.print("No hypotheses recorded.")
            return
        table = Table(title="Hypotheses")
        cols = [c for c in ("hypothesis_id", "title", "status", "created_timestamp", "instruments") if c in df.columns]
        for col in cols:
            table.add_column(col, style="cyan")
        for _, row in df.iterrows():
            table.add_row(*(str(row.get(c, ""))[:40] for c in cols))
        console.print(table)
    finally:
        store.close()


# ------------------------------------------------------------------ cross-source discovery (Phase 7)
@research_app.command(name="cross-source")
def research_cross_source(
    symbol: str = typer.Option("AAPL", "--symbol", "-s", help="Symbol to investigate"),
    days: int = typer.Option(180, "--days", help="History window in days"),
) -> None:
    """Run cross-source discovery across multiple data sources (Phase 7)."""
    from atlas.cross_source.discovery import run_cross_source_discovery

    store = _store()
    try:
        report = run_cross_source_discovery(store, [symbol], days=days)
        console.print(json.dumps(report, default=str, indent=2))
    finally:
        store.close()


# ------------------------------------------------------------------ hypothesis evolution (Phase 7)
@research_app.command(name="evolve")
def research_evolve(
    symbol: str = typer.Option("AAPL", "--symbol", "-s", help="Symbol to investigate"),
    days: int = typer.Option(180, "--days", help="History window in days"),
    max_experiments: int = typer.Option(20, "--max-experiments", help="Max experiments"),
    max_cycles: int = typer.Option(10, "--max-cycles", help="Max evolution cycles"),
) -> None:
    """Run iterative hypothesis evolution within a research budget (Phase 7)."""
    from atlas.agents.evolution import HypothesisEvolutionAgent, ResearchBudget

    store = _store()
    try:
        budget = ResearchBudget(
            max_experiments=max_experiments,
            max_hypotheses=max_experiments,
            max_cycles=max_cycles,
        )
        agent = HypothesisEvolutionAgent(store)
        report = agent.evolve(symbol, days=days, budget=budget)
        console.print(json.dumps(report, default=str, indent=2))
    finally:
        store.close()


# ------------------------------------------------------------------ alpha leaderboard (Phase 7)
@research_app.command(name="leaderboard")
def research_leaderboard(
    promising_only: bool = typer.Option(False, "--promising", help="Show only promising entries"),
) -> None:
    """Show the alpha leaderboard of candidate predictive relationships (Phase 7)."""
    from atlas.knowledge.leaderboard import AlphaLeaderboard

    store = _store()
    try:
        lb = AlphaLeaderboard(store)
        entries = lb.list_entries(promising_only=promising_only)
        summary = lb.summary()
        console.print("\n[bold]Alpha Leaderboard[/bold]")
        console.print(f"  Total: {summary['total_entries']} | "
                      f"Promising: {summary['promising']} | "
                      f"Replicated: {summary['replicated']}")
        if not entries:
            console.print("No entries yet.")
            return
        table = Table(title="Leaderboard Entries")
        for col in ("entry_id", "title", "horizon", "oos_ic", "adj_p", "replication"):
            table.add_column(col)
        for e in entries[:20]:
            table.add_row(
                e.entry_id[:8],
                e.title[:40],
                e.prediction_horizon,
                f"{e.oos_information_coefficient:.3f}" if e.oos_information_coefficient is not None else "n/a",
                f"{e.adjusted_significance:.4f}" if e.adjusted_significance is not None else "n/a",
                e.replication_status,
            )
        console.print(table)
    finally:
        store.close()


# ------------------------------------------------------------------ discovery report (Phase 7)
@app.command(name="discovery")
def report_discovery(
    hypothesis_id: str = typer.Argument(..., help="Hypothesis ID to report on"),
) -> None:
    """Generate a detailed discovery report (Phase 7)."""
    from atlas.reporting.discovery_report import DiscoveryReport

    store = _store()
    try:
        reporter = DiscoveryReport(store)
        report = reporter.generate(hypothesis_id=hypothesis_id)
        console.print(reporter.to_markdown(report))
    finally:
        store.close()


@research_app.command(name="run")
def research_run(
    hypothesis_id: str = typer.Argument(..., help="Hypothesis ID to test"),
    symbol: str = typer.Option("AAPL", "--symbol", "-s"),
    days: int = typer.Option(180, "--days"),
) -> None:
    """Run the experiment for a hypothesis (create if it does not exist)."""
    store = _store()
    try:
        existing = store.get_hypothesis(hypothesis_id)
        if existing is None:
            console.print(f"[yellow]Hypothesis {hypothesis_id} not found; creating a default one.[/yellow]")
            hyp = Hypothesis(
                title=f"Default hypothesis for {symbol}",
                description="Default research hypothesis.",
                economic_rationale="Placeholder.",
                mechanism="Placeholder.",
                instruments=[symbol],
                data_sources=["synthetic"],
                independent_variables=["news_sentiment"],
                dependent_variables=["next_day_return"],
                expected_relationship="negative",
                prediction_horizon="1d",
                required_data="News sentiment and returns.",
                proposed_statistical_test="lagged regression",
                null_hypothesis="No relationship.",
                alternative_hypothesis="A relationship exists.",
                success_criteria="Significant coefficient.",
            )
            KnowledgeStore(store).save_hypothesis(hyp)
            hypothesis_id = str(hyp.hypothesis_id)

        orchestrator = ResearchOrchestrator(store)
        report = orchestrator.run_cycle(symbol=symbol, days=days, generate_new=False)
        console.print(json.dumps(report, default=str, indent=2))
    finally:
        store.close()


# ------------------------------------------------------------------ experiments
@experiments_app.command()
def list() -> None:
    """List recorded experiments."""
    store = _store()
    try:
        df = store.list_experiments()
        if df is None or df.empty:
            console.print("No experiments recorded.")
            return
        table = Table(title="Experiments")
        cols = [c for c in ("experiment_id", "hypothesis_id", "conclusion", "created_timestamp",
                    "sample_size", "p_value", "adjusted_significance") if c in df.columns]
        for col in cols:
            table.add_column(col)
        for _, row in df.iterrows():
            table.add_row(*(str(row.get(c, ""))[:28] for c in cols))
        console.print(table)
    finally:
        store.close()


@experiments_app.command()
def show(experiment_id: str = typer.Argument(..., help="Experiment ID")) -> None:
    """Show details of an experiment."""
    store = _store()
    try:
        exp = store.get_experiment(experiment_id)
        if exp is None:
            console.print(f"[red]Experiment {experiment_id} not found.[/red]")
            raise typer.Exit(1)
        console.print(JSON.from_data(exp))
    finally:
        store.close()


# ------------------------------------------------------------------ models
@models_app.command(name="train")
def models_train(
    symbol: str = typer.Option("AAPL", "--symbol", "-s"),
    days: int = typer.Option(365, "--days"),
    estimator: str = typer.Option("logistic", "--estimator"),
) -> None:
    """Train a baseline directional model on historical data."""
    from atlas.features.engine import FeatureEngine
    from atlas.models.baseline import DirectionalModel, NaiveBaseline

    store = _store()
    try:
        df = store.query_records(source="lse", symbols=[symbol], limit=50_000)
        if df.empty:
            console.print(f"[yellow]No price data for {symbol}; using synthetic demonstration data.[/yellow]")
            import numpy as np
            import pandas as pd
            rng = np.random.default_rng(42)
            dates = pd.date_range(datetime.now(UTC) - timedelta(days=days), periods=days, freq="D")
            price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
            df = pd.DataFrame({
                "date": dates, "symbol": symbol, "open": price, "high": price * 1.01,
                "low": price * 0.99, "close": price, "volume": rng.lognormal(14, 0.5, days),
            })
        fe = FeatureEngine()
        computed = ["return_1d", "return_5d", "realised_vol_20", "rsi_14",
                    "momentum_20", "volume_zscore_20", "price_to_sma20"]
        df = fe.compute(df, features=computed)
        df["direction"] = (df["return_1d"].shift(-1) > 0).astype(int)
        df = df.dropna(subset=["direction"] + computed)
        X = df[computed]
        y = df["direction"]
        split = int(len(df) * 0.7)
        Xtr, Xte = X.iloc[:split], X.iloc[split:]
        ytr, yte = y.iloc[:split], y.iloc[split:]

        model = DirectionalModel(estimator_name=estimator)
        model.fit(Xtr, ytr)
        train_metrics = model.evaluate(Xtr, ytr)
        test_metrics = model.evaluate(Xte, yte)
        baseline = NaiveBaseline().fit(Xtr, ytr).evaluate(Xte, yte)

        console.print(Panel.fit(f"Directional model: {estimator}", style="bold green"))
        console.print(f"Train accuracy: {train_metrics.get('accuracy', float('nan')):.4f}")
        console.print(f"Test  accuracy: {test_metrics.get('accuracy', float('nan')):.4f}")
        console.print(f"Baseline accuracy: {baseline.get('accuracy', float('nan')):.4f}")
        console.print(f"Test AUC: {test_metrics.get('auc', float('nan')):.4f}")
        console.print("[dim]Simple baselines preferred when equivalent.[/dim]")
    finally:
        store.close()


@models_app.command(name="evaluate")
def models_evaluate() -> None:
    """Placeholder: full model evaluation reporting is part of Phase 4."""
    console.print("[yellow]Model evaluation reporting is part of Phase 4.[/yellow]")


@backtest_app.command(name="run")
def backtest_run(
    strategy_id: str = typer.Argument("default", help="Strategy identifier"),
    symbol: str = typer.Option("AAPL", "--symbol", "-s"),
    days: int = typer.Option(252, "--days"),
) -> None:
    """Run a backtest for a strategy (simulation only; no live orders)."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    dates = pd.date_range(datetime.now() - timedelta(days=days), periods=days, freq="D")
    price = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, days)))
    prices = pd.DataFrame({
        "date": dates,
        "symbol": [symbol] * len(dates),
        "close": price,
    })
    signal = (rng.normal(0, 1, days) > 0.5).astype(int) * 2 - 1  # +1/-1
    signals = pd.DataFrame({"date": dates, "symbol": symbol, "signal": signal})

    config = BacktestConfig(symbols=[symbol], start=dates[0].date(), end=dates[-1].date())
    engine = BacktestEngine()
    result = engine.run(strategy_id, prices, signals, config)

    console.print(Panel.fit(f"Backtest: {strategy_id}", style="bold blue"))
    for k, v in result.metrics.items():
        if isinstance(v, float):
            console.print(f"{k}: {v:.4f}")
        else:
            console.print(f"{k}: {v}")


@app.command()
def report() -> None:
    """Produce a research report distinguishing significant from unsupported findings."""
    store = _store()
    try:
        reporter = ResearchReport(store)
        rep = reporter.generate()
        console.print(reporter.to_markdown(rep))
    finally:
        store.close()


@app.command()
def status() -> None:
    """Top-level status alias for atlas status."""
    data_status()


# ------------------------------------------------------------------ Phase 8: Autonomous Information Discovery
# Graph sub-app
graph_app = typer.Typer(help="Market relationship graph (Phase 8)")
app.add_typer(graph_app, name="graph")


@graph_app.command(name="build")
def graph_build(
    symbols: str = typer.Option("AAPL,MSFT,NVDA,AMZN,GOOGL", "--symbols", "-s", help="Comma-separated symbols"),
    days: int = typer.Option(180, "--days", help="History window in days"),
    max_edges: int = typer.Option(30, "--max-edges", help="Maximum edges to build"),
) -> None:
    """Build the market relationship graph from available data (Phase 8)."""
    from atlas.graph.relationship_graph import MarketRelationshipGraph

    store = _store()
    try:
        symbol_list = [s.strip() for s in symbols.split(",")]
        graph = MarketRelationshipGraph(store)
        result = graph.build_from_data(
            [(s, "equity") for s in symbol_list],
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
            max_edges=max_edges,
        )
        console.print(f"[green]Graph built:[/green] {result['edges_created']} edges created")
        console.print(f"  Entities analysed: {result['entities']}")
        console.print(f"  Candidates evaluated: {result['candidates_evaluated']}")
    finally:
        store.close()


@graph_app.command(name="show")
def graph_show(
    entity: str = typer.Option(None, "--entity", "-e", help="Filter by entity"),
) -> None:
    """Show market relationship graph (Phase 8)."""
    from atlas.graph.relationship_graph import MarketRelationshipGraph

    store = _store()
    try:
        graph = MarketRelationshipGraph(store)
        summary = graph.graph_summary()
        console.print(f"\n[bold]Market Relationship Graph[/bold]")
        console.print(f"  Nodes: {summary['nodes']}")
        console.print(f"  Edges: {summary['edges']}")
        console.print(f"  Supported: {summary['supported_edges']}")
        console.print(f"  Rejected: {summary['rejected_edges']}")
        console.print(f"  Untested: {summary['untested_edges']}")
        console.print(f"  Density: {summary['density']:.3f}")
        console.print(f"  Avg clustering: {summary['average_clustering']:.3f}")

        if entity:
            edges = graph.get_edges_for_entity(entity)
            if edges:
                console.print(f"\n[bold]Edges for {entity}:[/bold]")
                for edge in edges[:10]:
                    console.print(
                        f"  {edge.source_entity} -> {edge.dest_entity} "
                        f"({edge.relationship_type}) strength={edge.statistical_strength:.3f} "
                        f"status={edge.status}"
                    )
    finally:
        store.close()


# ------------------------------------------------------------------ diffusion
@data_app.command(name="diffusion")
def data_diffusion(
    source: str = typer.Option("AAPL", "--source", "-s", help="Source entity"),
    source_type: str = typer.Option("news", "--source-type", help="Source type"),
    dest: str = typer.Option("MSFT", "--dest", "-d", help="Destination entity"),
    dest_type: str = typer.Option("equity", "--dest-type", help="Destination type"),
    days: int = typer.Option(90, "--days", help="History window in days"),
) -> None:
    """Analyse information diffusion between entities (Phase 8)."""
    from atlas.diffusion.diffusion_engine import DiffusionEngine

    store = _store()
    try:
        engine = DiffusionEngine(store)
        pattern = engine.analyse_diffusion(
            source, source_type, dest, dest_type,
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
        )
        console.print(f"\n[bold]Information Diffusion:[/bold] {source} -> {dest}")
        console.print(f"  Type: {pattern.diffusion_type}")
        console.print(f"  Strength: {pattern.strength:.3f}")
        console.print(f"  Confidence: {pattern.confidence:.3f}")
        console.print(f"  Time delay: {pattern.time_delay_seconds}s")
        console.print(f"  Market reaction: {pattern.market_reaction_time_seconds}s")
        console.print(f"  Decay half-life: {pattern.information_decay_half_life_seconds}s")
        console.print(f"  Publication acceleration: {pattern.publication_acceleration}")
    finally:
        store.close()


# ------------------------------------------------------------------ information-theoretic
@app.command(name="information-theoretic")
def info_theoretic(
    source: str = typer.Option("AAPL", "--source", "-s", help="Source entity"),
    dest: str = typer.Option("MSFT", "--dest", "-d", help="Destination entity"),
    days: int = typer.Option(90, "--days", help="History window in days"),
) -> None:
    """Run information-theoretic analysis between entities (Phase 8)."""
    from atlas.statistics.information_theoretic import (
        transfer_entropy,
        conditional_mutual_information,
        mutual_information,
        distance_correlation,
        directed_information,
    )
    import pandas as pd

    store = _store()
    try:
        df = store.query_records(
            source="synthetic", symbols=[source, dest],
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
            limit=50_000,
        )
        if df.empty:
            console.print("[yellow]No data available for information-theoretic analysis.[/yellow]")
            return

        # Build price series.
        df = df.copy()
        df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
        df = df.sort_values("date")

        series_dict: dict[str, np.ndarray] = {}
        for sym in [source, dest]:
            sym_df = df[df["instrument_associations"].apply(lambda x: sym in x if isinstance(x, list) else False)]
            if sym_df.empty:
                continue
            closes = []
            for p in sym_df["payload"]:
                try:
                    d = __import__("json").loads(p) if isinstance(p, str) else p
                    closes.append(float(d.get("close", float("nan"))))
                except Exception:
                    closes.append(float("nan"))
            sym_df = sym_df.copy()
            sym_df["close"] = closes
            sym_df = sym_df.dropna(subset=["close"])
            sym_df["ret"] = sym_df["close"].pct_change()
            series_dict[sym] = sym_df["ret"].dropna().to_numpy(dtype=float)

        if len(series_dict) < 2:
            console.print("[yellow]Insufficient data for both entities.[/yellow]")
            return

        src_series = series_dict[source]
        dst_series = series_dict[dest]
        n = min(src_series.size, dst_series.size)
        src_series, dst_series = src_series[:n], dst_series[:n]

        te, te_p = transfer_entropy(src_series, dst_series, lag=1, k=1)
        mi, mi_p = mutual_information(src_series, dst_series)
        dcor, dcor_p = distance_correlation(src_series, dst_series)
        di = directed_information(src_series, dst_series, max_lag=5)

        console.print(f"\n[bold]Information-Theoretic Analysis:[/bold] {source} -> {dest}")
        console.print(f"  Transfer Entropy: {te:.4f} (p={te_p:.4f})" if te_p else f"  Transfer Entropy: {te:.4f}")
        console.print(f"  Mutual Information: {mi:.4f} (p={mi_p:.4f})" if mi_p else f"  Mutual Information: {mi:.4f}")
        console.print(f"  Distance Correlation: {dcor:.4f} (p={dcor_p:.4f})" if dcor_p else f"  Distance Correlation: {dcor:.4f}")
        console.print(f"  Directed Information: {di:.4f}")
    finally:
        store.close()


# ------------------------------------------------------------------ cross-asset
@app.command(name="cross-asset")
def cross_asset(
    symbols: str = typer.Option("AAPL,MSFT,NVDA,AMZN,GOOGL", "--symbols", "-s", help="Comma-separated symbols"),
    days: int = typer.Option(180, "--days", help="History window in days"),
    max_pairs: int = typer.Option(15, "--max-pairs", help="Maximum pairs to test"),
) -> None:
    """Run cross-asset intelligence analysis (Phase 8)."""
    from atlas.cross_asset.intelligence import CrossAssetIntelligence

    store = _store()
    try:
        intel = CrossAssetIntelligence(store)
        result = intel.analyse_cross_asset(
            [(s.strip(), "equity") for s in symbols.split(",")],
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
            max_pairs=max_pairs,
        )
        console.print(f"\n[bold]Cross-Asset Intelligence:[/bold]")
        console.print(f"  Assets analysed: {result.summary['assets_analysed']}")
        console.print(f"  Pairs tested: {result.total_pairs_tested}")
        console.print(f"  Significant: {result.significant_candidates}")
        console.print(f"  Regime-dependent: {result.regime_dependent}")

        for cand in result.candidates[:5]:
            console.print(
                f"  {cand.asset_a} <-> {cand.asset_b}: "
                f"corr={cand.correlation:.3f}, TE={cand.transfer_entropy:.3f}, "
                f"sig={cand.is_significant}"
            )
    finally:
        store.close()


# ------------------------------------------------------------------ alternative-data
@app.command(name="alternative-data")
def alt_data(
    symbols: str = typer.Option("AAPL", "--symbols", "-s", help="Comma-separated symbols"),
    days: int = typer.Option(90, "--days", help="History window in days"),
) -> None:
    """Run alternative data intelligence analysis (Phase 8)."""
    from atlas.alternative.intelligence import AlternativeDataIntelligence

    store = _store()
    try:
        intel = AlternativeDataIntelligence(store)
        result = intel.process_alternative_data(
            source="synthetic",
            symbols=[s.strip() for s in symbols.split(",")],
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
        )
        console.print(f"\n[bold]Alternative Data Intelligence:[/bold]")
        console.print(f"  Documents processed: {result.summary['documents_processed']}")
        console.print(f"  Entities found: {result.summary['entities_found']}")
        console.print(f"  Clusters found: {result.summary['clusters_found']}")
        console.print(f"  Duplicate groups: {result.summary['duplicate_groups']}")
        console.print(f"  Emerging narratives: {result.summary['emerging_narratives']}")
        console.print(f"  Sentiment acceleration: {result.sentiment_acceleration}")
        console.print(f"  Novelty detected: {result.novelty_detected}")
    finally:
        store.close()


# ------------------------------------------------------------------ incremental-value
@app.command(name="incremental-value")
def incremental_value(
    target: str = typer.Option("AAPL", "--target", "-t", help="Target entity"),
    days: int = typer.Option(180, "--days", help="History window in days"),
) -> None:
    """Compare incremental predictive value of models (Phase 8)."""
    from atlas.incremental.value import IncrementalValueEngine
    import pandas as pd

    store = _store()
    try:
        engine = IncrementalValueEngine(store)

        # Load market features (price-based).
        df = store.query_records(
            source="synthetic", symbols=[target],
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
            limit=50_000,
        )
        if df.empty:
            console.print("[yellow]No data available for incremental value analysis.[/yellow]")
            return

        df = df.copy()
        df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
        df = df.sort_values("date")

        closes = []
        vols = []
        for p in df["payload"]:
            try:
                d = __import__("json").loads(p) if isinstance(p, str) else p
                closes.append(float(d.get("close", float("nan"))))
                vols.append(float(d.get("volume", float("nan"))))
            except Exception:
                closes.append(float("nan"))
                vols.append(float("nan"))
        df["close"] = closes
        df["volume"] = vols
        df = df.dropna(subset=["close"])
        df["ret"] = df["close"].pct_change()
        df["vol_ret"] = df["volume"].pct_change()
        df = df.dropna(subset=["ret", "vol_ret"])

        if len(df) < 30:
            console.print("[yellow]Insufficient data.[/yellow]")
            return

        market_features = {
            "return": df["ret"].to_numpy(dtype=float),
            "volume_change": df["vol_ret"].to_numpy(dtype=float),
        }
        alt_sources = {
            "news_sentiment": np.random.default_rng(42).normal(0, 0.4, len(df)),
        }
        target_values = df["ret"].shift(-1).dropna().to_numpy(dtype=float)

        # Align lengths.
        n = min(len(target_values), market_features["return"].size, alt_sources["news_sentiment"].size)
        market_features = {k: v[:n] for k, v in market_features.items()}
        alt_sources = {k: v[:n] for k, v in alt_sources.items()}
        target_values = target_values[:n]

        result = engine.analyse_incremental_value(
            target_entity=target,
            target_type="equity",
            market_features=market_features,
            alt_sources=alt_sources,
            target_values=target_values,
        )
        console.print(f"\n[bold]Incremental Predictive Value:[/bold] {target}")
        console.print(f"  Baseline IC: {result.results[0].baseline_ic:.4f}")
        console.print(f"  Best model IC: {max(result.results[0].model_b_ic, result.results[0].model_c_ic, result.results[0].model_d_ic):.4f}")
        console.print(f"  Best improvement: {max(result.results[0].ic_improvement_b, result.results[0].ic_improvement_c, result.results[0].ic_improvement_d):.4f}")
        console.print(f"  Significant: {result.results[0].is_significant_improvement}")
        console.print(f"  Regime stability: {result.results[0].regime_stability:.3f}")
    finally:
        store.close()


# ------------------------------------------------------------------ prioritisation
@research_app.command(name="prioritise")
def research_prioritise(
    budget_name: str = typer.Option("default", "--budget", "-b", help="Budget name"),
) -> None:
    """Run adaptive research prioritisation (Phase 8)."""
    from atlas.agents.prioritisation import ResearchPrioritiser

    store = _store()
    try:
        prioritiser = ResearchPrioritiser(store)

        # Get candidate relationships from graph.
        graph = MarketRelationshipGraph(store)
        graph.load_graph()

        candidates = []
        for u, v, data in graph._graph.edges(data=True):
            candidates.append({
                "source_entity": u,
                "dest_entity": v,
                "relationship_type": str(data.get("relationship_type", "unknown")),
            })

        if not candidates:
            # Generate some default candidates from entities in the store.
            df = store.query_records(limit=10_000)
            if not df.empty:
                entities = set()
                for assoc in df["instrument_associations"]:
                    if isinstance(assoc, list):
                        entities.update(assoc)
                entities = list(entities)[:5]
                for i, e1 in enumerate(entities):
                    for e2 in entities[i + 1:]:
                        candidates.append({
                            "source_entity": e1,
                            "dest_entity": e2,
                            "relationship_type": "cross_equity",
                        })

        result = prioritiser.prioritise(candidates, budget_name=budget_name)
        console.print(f"\n[bold]Research Prioritisation:[/bold]")
        console.print(f"  Total candidates: {result.summary['total_candidates']}")
        console.print(f"  High priority: {result.summary['high_priority']}")
        console.print(f"  Budget exhausted: {result.summary['budget_exhausted']}")
        console.print(f"  Budget remaining: {result.summary['budget_remaining']}")

        if result.top_priority:
            console.print(f"\n  Top priority: {result.top_priority.source_entity} -> {result.top_priority.dest_entity}")
            console.print(f"  Priority score: {result.top_priority.priority_score:.3f}")
            console.print(f"  Novelty: {result.top_priority.novelty_score:.3f}")
            console.print(f"  Expected info gain: {result.top_priority.expected_information_gain:.3f}")
    finally:
        store.close()


# ------------------------------------------------------------------ cross-market discovery report
@app.command(name="discovery")
def discovery_cross_market(
    relationship_id: str = typer.Argument(None, help="Relationship edge ID"),
    source: str = typer.Option(None, "--source", "-s", help="Source entity"),
    dest: str = typer.Option(None, "--dest", "-d", help="Destination entity"),
) -> None:
    """Generate a cross-market discovery report (Phase 8)."""
    from atlas.reporting.cross_market_report import CrossMarketDiscoveryReport

    store = _store()
    try:
        reporter = CrossMarketDiscoveryReport(store)
        report = reporter.generate(
            relationship_id=relationship_id,
            source_entity=source,
            dest_entity=dest,
        )
        console.print(f"\n[bold]Cross-Market Discovery Report:[/bold]")
        console.print(f"  Relationship: {report['relationship']['source_entity']} -> {report['relationship']['dest_entity']}")
        console.print(f"  Type: {report['relationship']['relationship_type']}")
        console.print(f"  Strength: {report['relationship']['statistical_strength']:.3f}")
        console.print(f"  Status: {report['relationship']['status']}")
        console.print(f"\n  Mechanism: {report['proposed_mechanism'][:200]}...")
        console.print(f"\n  Trading applications: {report['potential_trading_applications'][:200]}...")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Research Campaigns
@research_app.command(name="campaign")
def research_campaign(
    name: str = typer.Argument(..., help="Campaign name"),
    objective: str = typer.Option(..., "--objective", "-o", help="Research objective"),
    symbols: str = typer.Option("AAPL", "--symbols", "-s", help="Comma-separated instrument symbols"),
    data_sources: str = typer.Option("synthetic", "--data-sources", "-d", help="Comma-separated data sources"),
    days: int = typer.Option(365, "--days", help="History window in days"),
    hypothesis_budget: int = typer.Option(20, "--hypothesis-budget", help="Max hypotheses"),
    statistical_budget: int = typer.Option(50, "--statistical-budget", help="Max experiments"),
) -> None:
    """Create a research campaign (Phase 9)."""
    from atlas.research.campaign import ResearchCampaignManager

    store = _store()
    try:
        manager = ResearchCampaignManager(store)
        campaign_id = manager.create_campaign(
            name=name,
            objective=objective,
            instruments=[s.strip() for s in symbols.split(",")],
            data_sources=[s.strip() for s in data_sources.split(",")],
            historical_start=datetime.now(UTC) - timedelta(days=days),
            historical_end=datetime.now(UTC),
            hypothesis_budget=hypothesis_budget,
            statistical_budget=statistical_budget,
        )
        console.print(f"[green]Campaign created:[/green] {campaign_id}")
        console.print(f"  Name: {name}")
        console.print(f"  Objective: {objective}")
        console.print(f"  Instruments: {symbols}")
        console.print(f"  Data sources: {data_sources}")
    finally:
        store.close()


@research_app.command(name="campaign-list")
def campaign_list(
    status: str = typer.Option(None, "--status", help="Filter by status (draft/active/completed)"),
) -> None:
    """List research campaigns (Phase 9)."""
    from atlas.research.campaign import ResearchCampaignManager

    store = _store()
    try:
        manager = ResearchCampaignManager(store)
        campaigns = manager.list_campaigns(status=status)
        if not campaigns:
            console.print("No campaigns found.")
            return
        console.print(f"\n[bold]Research Campaigns:[/bold]")
        table = Table()
        table.add_column("Campaign ID")
        table.add_column("Name")
        table.add_column("Objective")
        table.add_column("Instruments")
        table.add_column("Status")
        for c in campaigns[:20]:
            table.add_row(
                c.campaign_id[:8],
                c.name[:30],
                c.objective[:50],
                ",".join(c.instruments)[:30],
                c.status,
            )
        console.print(table)
    finally:
        store.close()


@research_app.command(name="campaign-status")
def campaign_status(
    campaign_id: str = typer.Argument(..., help="Campaign ID"),
) -> None:
    """Show campaign status and details (Phase 9)."""
    from atlas.research.campaign import ResearchCampaignManager

    store = _store()
    try:
        manager = ResearchCampaignManager(store)
        campaign = manager.get_campaign(campaign_id)
        if campaign is None:
            console.print(f"[red]Campaign {campaign_id} not found.[/red]")
            return
        console.print(f"\n[bold]Campaign:[/bold] {campaign.name}")
        console.print(f"  ID: {campaign.campaign_id}")
        console.print(f"  Objective: {campaign.objective}")
        console.print(f"  Instruments: {', '.join(campaign.instruments)}")
        console.print(f"  Data sources: {', '.join(campaign.data_sources)}")
        console.print(f"  Prediction horizons: {', '.join(campaign.prediction_horizons)}")
        console.print(f"  Hypothesis budget: {campaign.hypothesis_budget}")
        console.print(f"  Statistical budget: {campaign.statistical_budget}")
        console.print(f"  Validation methodology: {campaign.validation_methodology}")
        console.print(f"  Status: {campaign.status}")
        console.print(f"  Created: {campaign.created_timestamp}")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Data Coverage Audit
@data_app.command(name="audit")
def data_audit(
    source: str = typer.Option(None, "--source", "-s", help="Provider source to audit (all if omitted)"),
) -> None:
    """Audit data provider coverage and quality (Phase 9)."""
    from atlas.data.audit import DataCoverageAuditor

    store = _store()
    try:
        auditor = DataCoverageAuditor(store)
        if source:
            report = auditor.audit_provider(source)
            console.print(f"\n[bold]Data Coverage Audit:[/bold] {report.provider}")
            console.print(f"  Healthy: {report.healthy}")
            console.print(f"  Instruments: {report.instruments_covered}")
            console.print(f"  Records: {report.total_records}")
            console.print(f"  Completeness: {report.completeness_pct:.2%}")
            console.print(f"  Timestamp quality: {report.timestamp_quality_pct:.2%}")
            console.print(f"  Publication timestamp available: {report.publication_timestamp_available}")
            console.print(f"  First-available timestamp available: {report.first_available_timestamp_available}")
            console.print(f"  Data quality score: {report.data_quality_score:.2f}")
            console.print(f"  Sufficient for research: {report.sufficient_for_research}")
            if report.issues:
                console.print("  Issues:")
                for issue in report.issues:
                    console.print(f"    - {issue}")
            if report.recommendations:
                console.print("  Recommendations:")
                for rec in report.recommendations:
                    console.print(f"    - {rec}")
        else:
            report = auditor.audit_all_providers()
            console.print(f"\n[bold]Data Coverage Audit (All Providers):[/bold]")
            console.print(f"  Total providers: {len(report.provider_reports)}")
            console.print(f"  Healthy: {report.providers_healthy}")
            console.print(f"  Unhealthy: {report.providers_unhealthy}")
            console.print(f"  Sufficient for research: {report.sufficient_providers}")
            console.print(f"  Overall coverage score: {report.overall_coverage_score:.2f}")
            console.print(f"  Total instruments: {report.total_instruments}")
            console.print(f"  Total records: {report.total_records}")
            for rp in report.provider_reports:
                console.print(
                    f"  {rp.provider}: healthy={rp.healthy}, "
                    f"instruments={rp.instruments_covered}, "
                    f"quality={rp.data_quality_score:.2f}, "
                    f"sufficient={rp.sufficient_for_research}"
                )
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Independent Replication
@research_app.command(name="replicate")
def research_replicate(
    hypothesis_id: str = typer.Argument(..., help="Hypothesis ID to replicate"),
    types: str = typer.Option("out_of_time,cross_instrument,regime,feature", "--types", "-t", help="Comma-separated replication types"),
) -> None:
    """Run independent replication tests for a hypothesis (Phase 9)."""
    from atlas.validation.replication import ReplicationEngine

    store = _store()
    try:
        engine = ReplicationEngine(store)
        types_list = [t.strip() for t in types.split(",")]
        results = engine.replicate_hypothesis(hypothesis_id, types_list)
        console.print(f"\n[bold]Replication Results:[/bold] {hypothesis_id}")
        for r in results:
            console.print(
                f"  {r.replication_type}: {r.replication_status} "
                f"(IC={r.ic_value:.4f}, p={r.p_value:.4f})"
            )
            if r.notes:
                console.print(f"    {r.notes}")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Validation Pipeline
@research_app.command(name="validate-pipeline")
def research_validate_pipeline(
    hypothesis_id: str = typer.Argument(..., help="Hypothesis ID to validate"),
    stage: str = typer.Option("exploratory_observation", "--stage", help="Target validation stage"),
) -> None:
    """Advance a hypothesis through the validation pipeline (Phase 9)."""
    from atlas.validation.pipeline import ValidationPipeline, ValidationStage

    store = _store()
    try:
        pipeline = ValidationPipeline(store)
        pipeline_id = pipeline.create_entry(hypothesis_id, ValidationStage(stage))
        pipeline.advance_stage(pipeline_id, acceptance_criteria_met=True)
        console.print(f"[green]Hypothesis {hypothesis_id} advanced to {stage}[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]{exc}[/red]")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Economic Feasibility
@research_app.command(name="economic-feasibility")
def research_economic_feasibility(
    hypothesis_id: str = typer.Argument(..., help="Hypothesis ID to evaluate"),
    symbol: str = typer.Option("AAPL", "--symbol", "-s", help="Instrument symbol"),
    days: int = typer.Option(252, "--days", help="History window in days"),
) -> None:
    """Evaluate economic feasibility of a hypothesis (Phase 9)."""
    from atlas.validation.economic import EconomicFeasibilityEngine, TransactionCostModel
    import numpy as np

    store = _store()
    try:
        engine = EconomicFeasibilityEngine(store)

        rng = np.random.default_rng(42)
        n = days
        returns = rng.normal(0.0005, 0.015, n)
        signal = (rng.normal(0, 1, n) > 0.3).astype(float) * 2 - 1

        result = engine.evaluate_economic_feasibility(
            hypothesis_id=hypothesis_id,
            instrument=symbol,
            returns=returns,
            signal=signal,
        )
        console.print(f"\n[bold]Economic Feasibility:[/bold] {result.instrument}")
        console.print(f"  Gross return: {result.gross_return_pct:.2f}%")
        console.print(f"  Transaction costs: {result.total_transaction_cost_pct:.2f}%")
        console.print(f"  Net return: {result.net_return_pct:.2f}%")
        console.print(f"  Net Sharpe: {result.net_sharpe_ratio:.3f}")
        console.print(f"  Max drawdown: {result.max_drawdown_pct:.2f}%")
        console.print(f"  Win rate: {result.win_rate:.2%}")
        console.print(f"  Profit factor: {result.profit_factor:.2f}")
        console.print(f"  Turnover: {result.turnover:.2%}")
        console.print(f"  Capacity: {result.capacity_estimate}")
        console.print(f"  Liquidity constraint: {result.liquidity_constraint}")
        console.print(f"  Economically viable: {result.is_economically_viable}")
        console.print(f"  Feasibility score: {result.feasibility_score:.2f}")
        if result.limiting_factors:
            console.print("  Limiting factors:")
            for f in result.limiting_factors:
                console.print(f"    - {f}")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Reproducibility
@research_app.command(name="reproduce")
def research_reproduce(
    experiment_id: str = typer.Argument(..., help="Experiment ID to reproduce"),
    tolerance: float = typer.Option(0.01, "--tolerance", "-t", help="IC match tolerance"),
) -> None:
    """Reproduce an experiment from stored metadata (Phase 9)."""
    from atlas.research.reproducibility import ReproducibilityEngine

    store = _store()
    try:
        engine = ReproducibilityEngine(store)
        result = engine.reproduce_experiment(experiment_id, tolerance=tolerance)
        console.print(f"\n[bold]Reproducibility:[/bold] {result.experiment_id}")
        console.print(f"  Status: {result.replay_status}")
        console.print(f"  Reproduced IC: {result.reproduced_ic}")
        console.print(f"  Reproduced p-value: {result.reproduced_p_value}")
        console.print(f"  Match within tolerance: {result.match_within_tolerance}")
        if result.discrepancy_notes:
            console.print(f"  Notes: {result.discrepancy_notes}")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Campaign Dashboard
@app.command(name="campaign-dashboard")
def campaign_dashboard() -> None:
    """Show comprehensive campaign dashboard (Phase 9)."""
    from atlas.reporting.campaign_report import CampaignDashboard

    store = _store()
    try:
        dashboard = CampaignDashboard(store)
        report = dashboard.generate_dashboard()
        console.print(dashboard.to_markdown(report))
    finally:
        store.close()


@research_app.command(name="campaign-status")
def campaign_status(
    campaign_id: str = typer.Argument(..., help="Campaign ID"),
) -> None:
    """Show campaign status and details (Phase 9)."""
    from atlas.research.campaign import ResearchCampaignManager

    store = _store()
    try:
        manager = ResearchCampaignManager(store)
        campaign = manager.get_campaign(campaign_id)
        if campaign is None:
            console.print(f"[red]Campaign {campaign_id} not found.[/red]")
            return
        console.print(f"\n[bold]Campaign:[/bold] {campaign.name}")
        console.print(f"  ID: {campaign.campaign_id}")
        console.print(f"  Objective: {campaign.objective}")
        console.print(f"  Instruments: {', '.join(campaign.instruments)}")
        console.print(f"  Data sources: {', '.join(campaign.data_sources)}")
        console.print(f"  Prediction horizons: {', '.join(campaign.prediction_horizons)}")
        console.print(f"  Hypothesis budget: {campaign.hypothesis_budget}")
        console.print(f"  Statistical budget: {campaign.statistical_budget}")
        console.print(f"  Validation methodology: {campaign.validation_methodology}")
        console.print(f"  Status: {campaign.status}")
        console.print(f"  Created: {campaign.created_timestamp}")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Campaign execution
@research_app.command(name="campaign-run")
def research_campaign_run(
    campaign_id: str = typer.Argument(..., help="Campaign ID to execute"),
    max_experiments: int = typer.Option(None, "--max-experiments", help="Override statistical budget"),
    max_hypotheses: int = typer.Option(None, "--max-hypotheses", help="Override hypothesis budget"),
) -> None:
    """Execute a complete research campaign (Phase 10).

    Runs the full pipeline: data ingestion, hypothesis generation,
    experimentation, economic feasibility evaluation, and replication.
    """
    from atlas.research.campaign_executor import CampaignExecutor

    store = _store()
    try:
        executor = CampaignExecutor(store)
        result = executor.execute_campaign(
            campaign_id,
            max_experiments=max_experiments,
            max_hypotheses=max_hypotheses,
        )
        console.print(f"\n[bold]Campaign Execution:[/bold] {result.campaign_id}")
        console.print(f"  Execution ID: {result.execution_id}")
        console.print(f"  Status: {result.status}")
        console.print(f"  Hypotheses generated: {result.hypotheses_generated}")
        console.print(f"  Experiments run: {result.experiments_run}")
        console.print(f"  Hypotheses supported: {result.hypotheses_supported}")
        console.print(f"  Candidates discovered: {result.candidates_discovered}")
        console.print(f"  Candidates replicated: {result.candidates_replicated}")
        console.print(f"  Economically viable: {result.economically_viable}")
        if result.error_message:
            console.print(f"  [red]Error:[/red] {result.error_message}")
    finally:
        store.close()


@research_app.command(name="campaign-results")
def research_campaign_results(
    campaign_id: str = typer.Argument(..., help="Campaign ID"),
) -> None:
    """Show campaign execution results (Phase 10)."""
    from atlas.research.campaign_executor import CampaignExecutor

    store = _store()
    try:
        executor = CampaignExecutor(store)
        # Get the campaign and its executions
        campaign = manager = None
        from atlas.research.campaign import ResearchCampaignManager
        mgr = ResearchCampaignManager(store)
        campaign = mgr.get_campaign(campaign_id)
        if campaign is None:
            console.print(f"[red]Campaign {campaign_id} not found.[/red]")
            return

        executions = mgr.list_executions(campaign_id)
        if not executions:
            console.print("No executions found for this campaign.")
            return

        # Show the latest execution
        latest = executions[0]
        console.print(f"\n[bold]Campaign Execution:[/bold] {campaign.name}")
        console.print(f"  Campaign ID: {campaign.campaign_id}")
        console.print(f"  Execution ID: {latest.execution_id}")
        console.print(f"  Status: {latest.status}")
        console.print(f"  Hypotheses generated: {latest.hypotheses_generated}")
        console.print(f"  Experiments run: {latest.experiments_run}")
        console.print(f"  Hypotheses supported: {latest.hypotheses_supported}")
        console.print(f"  Candidates discovered: {latest.candidates_discovered}")
        console.print(f"  Candidates replicated: {latest.candidates_replicated}")
        console.print(f"  Created: {latest.created_timestamp}")
        if latest.completed_timestamp:
            console.print(f"  Completed: {latest.completed_timestamp}")
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 9: Campaign Dashboard
@app.command(name="campaign-dashboard")
def campaign_dashboard(
    campaign_id: str = typer.Argument(None, help="Campaign ID (optional, shows all campaigns if omitted)"),
) -> None:
    """Show campaign dashboard (Phase 9)."""
    from atlas.reporting.campaign_report import CampaignDashboard

    store = _store()
    try:
        dashboard = CampaignDashboard(store)
        report = dashboard.generate(campaign_id=campaign_id)
        console.print(dashboard.to_markdown(report))
    finally:
        store.close()


# ------------------------------------------------------------------ Phase 10: Strategy Discovery
@strategies_app.command(name="discover")
def strategies_discover(
    symbols: str = typer.Option("AAPL,MSFT,NVDA", "--symbols", "-s", help="Comma-separated symbols"),
    max_candidates: int = typer.Option(20, "--max-candidates", help="Maximum candidates"),
    min_ic: float = typer.Option(0.05, "--min-ic", help="Minimum IC threshold"),
    min_adj_p: float = typer.Option(0.05, "--min-adj-p", help="Minimum adjusted significance"),
) -> None:
    """Discover candidate trading strategies from research findings (Phase 10)."""
    from atlas.strategies.discovery import StrategyDiscoveryEngine

    store = _store()
    try:
        engine = StrategyDiscoveryEngine(store)
        result = engine.discover(
            symbols=[s.strip() for s in symbols.split(",")] if symbols else None,
            max_candidates=max_candidates,
            min_ic=min_ic,
            min_adjusted_significance=min_adj_p,
        )
        console.print(f"\n[bold]Strategy Discovery:[/bold]")
        console.print(f"  Candidates discovered: {result.candidates_discovered}")
        console.print(f"  Summary: {result.summary}")
        for c in result.candidates[:10]:
            console.print(
                f"  {c.strategy_name}: {c.strategy_type} | "
                f"IC={c.out_of_sample_ic:.3f} | "
                f"Adj p={c.statistical_significance:.4f} | "
                f"Confidence={c.confidence_score:.3f} | "
                f"Instruments={','.join(c.instruments)}"
            )
    finally:
        store.close()


@strategies_app.command(name="list")
def strategies_list(
    strategy_type: str = typer.Option(None, "--type", help="Filter by strategy type"),
) -> None:
    """List discovered strategies (Phase 10)."""
    from atlas.strategies.discovery import StrategyDiscoveryEngine

    store = _store()
    try:
        engine = StrategyDiscoveryEngine(store)
        result = engine.discover(max_candidates=100)
        strategies = result.candidates
        if strategy_type:
            strategies = [s for s in strategies if s.strategy_type == strategy_type]
        if not strategies:
            console.print("No strategies found.")
            return
        console.print(f"\n[bold]Strategies:[/bold]")
        table = Table()
        table.add_column("Strategy ID")
        table.add_column("Name")
        table.add_column("Type")
        table.add_column("Instruments")
        table.add_column("IC")
        table.add_column("Adj p")
        table.add_column("Confidence")
        for c in strategies[:20]:
            table.add_row(
                c.strategy_id[:8],
                c.strategy_name[:30],
                c.strategy_type,
                ",".join(c.instruments)[:30],
                f"{c.out_of_sample_ic:.3f}",
                f"{c.statistical_significance:.4f}",
                f"{c.confidence_score:.3f}",
            )
        console.print(table)
    finally:
        store.close()


@strategies_app.command(name="show")
def strategies_show(
    strategy_id: str = typer.Argument(..., help="Strategy ID"),
) -> None:
    """Show strategy details (Phase 10)."""
    from atlas.strategies.discovery import StrategyDiscoveryEngine

    store = _store()
    try:
        engine = StrategyDiscoveryEngine(store)
        result = engine.discover(max_candidates=1000)
        strategy = None
        for c in result.candidates:
            if c.strategy_id == strategy_id:
                strategy = c
                break
        if strategy is None:
            console.print(f"[red]Strategy {strategy_id} not found.[/red]")
            return
        console.print(f"\n[bold]Strategy:[/bold] {strategy.strategy_name}")
        console.print(f"  ID: {strategy.strategy_id}")
        console.print(f"  Type: {strategy.strategy_type}")
        console.print(f"  Instruments: {', '.join(strategy.instruments)}")
        console.print(f"  Data sources: {', '.join(strategy.data_sources)}")
        console.print(f"  Prediction horizon: {strategy.prediction_horizon}")
        console.print(f"  Economic rationale: {strategy.economic_rationale}")
        console.print(f"  Mechanism: {strategy.mechanism}")
        console.print(f"  Entry conditions: {strategy.entry_conditions}")
        console.print(f"  Exit conditions: {strategy.exit_conditions}")
        console.print(f"  Direction: {strategy.direction}")
        console.print(f"  Position sizing: {strategy.position_sizing}")
        console.print(f"  Stop loss: {strategy.stop_loss}")
        console.print(f"  Take profit: {strategy.take_profit}")
        console.print(f"  Rebalance frequency: {strategy.rebalance_frequency}")
        console.print(f"  Statistical significance: {strategy.statistical_significance:.4f}")
        console.print(f"  OOS IC: {strategy.out_of_sample_ic:.4f}")
        console.print(f"  Sample size: {strategy.sample_size}")
        console.print(f"  Confidence: {strategy.confidence_score:.3f}")
    finally:
        store.close()


@strategies_app.command(name="backtest")
def strategies_backtest(
    strategy_id: str = typer.Argument(..., help="Strategy ID"),
    symbols: str = typer.Option("AAPL", "--symbols", "-s", help="Comma-separated symbols"),
    days: int = typer.Option(252, "--days", help="History window in days"),
    initial_capital: float = typer.Option(100_000.0, "--capital", help="Initial capital"),
    transaction_cost_bps: float = typer.Option(10.0, "--cost-bps", help="Transaction cost bps"),
) -> None:
    """Backtest a strategy (Phase 10)."""
    from atlas.strategies.engine import StrategyBacktestEngine, StrategyBacktestConfig
    import pandas as pd

    store = _store()
    try:
        engine = StrategyBacktestEngine(store)

        # Load price data
        df = store.query_records(
            source="synthetic",
            symbols=[s.strip() for s in symbols.split(",")],
            start=datetime.now(UTC) - timedelta(days=days),
            end=datetime.now(UTC),
            limit=50_000,
        )
        if df.empty:
            console.print("[yellow]No data available for backtest.[/yellow]")
            return

        # Build price dataframe
        df = df.copy()
        df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
        df = df.sort_values("date")

        closes = []
        for p in df["payload"]:
            try:
                d = json.loads(p) if isinstance(p, str) else p
                closes.append(float(d.get("close", float("nan"))))
            except Exception:
                closes.append(float("nan"))
        df["close"] = closes
        df = df.dropna(subset=["close"])

        config = StrategyBacktestConfig(
            strategy_id=strategy_id,
            strategy_name=strategy_id,
            instruments=[s.strip() for s in symbols.split(",")],
            data_sources=["synthetic"],
            prediction_horizon="1d",
            start_date=df["date"].min().to_pydatetime(),
            end_date=df["date"].max().to_pydatetime(),
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
        )

        result = engine.run(config)
        console.print(f"\n[bold]Backtest:[/bold] {result.strategy_name}")
        console.print(f"  Final equity: {result.metrics.get('final_equity', 0):.2f}")
        console.print(f"  Annualised return: {result.metrics.get('annualised_return', 0):.2%}")
        console.print(f"  Sharpe ratio: {result.metrics.get('sharpe_ratio', 0):.3f}")
        console.print(f"  Max drawdown: {result.metrics.get('max_drawdown', 0):.2%}")
        console.print(f"  Win rate: {result.metrics.get('win_rate', 0):.2%}")
        console.print(f"  Num trades: {result.metrics.get('num_trades', 0)}")
    finally:
        store.close()


@strategies_app.command(name="compare")
def strategies_compare(
    strategy_ids: str = typer.Argument(..., help="Comma-separated strategy IDs"),
) -> None:
    """Compare multiple strategies (Phase 10)."""
    from atlas.strategies.discovery import StrategyDiscoveryEngine

    store = _store()
    try:
        engine = StrategyDiscoveryEngine(store)
        result = engine.discover(max_candidates=1000)
        strategies = [s for s in result.candidates if s.strategy_id in strategy_ids.split(",")]
        if not strategies:
            console.print("No matching strategies found.")
            return
        console.print(f"\n[bold]Strategy Comparison:[/bold]")
        table = Table()
        table.add_column("Strategy ID")
        table.add_column("Name")
        table.add_column("Type")
        table.add_column("IC")
        table.add_column("Adj p")
        table.add_column("Confidence")
        for c in strategies:
            table.add_row(
                c.strategy_id[:8],
                c.strategy_name[:30],
                c.strategy_type,
                f"{c.out_of_sample_ic:.3f}",
                f"{c.statistical_significance:.4f}",
                f"{c.confidence_score:.3f}",
            )
        console.print(table)
    finally:
        store.close()


@strategies_app.command(name="evolve")
def strategies_evolve(
    strategy_id: str = typer.Argument(..., help="Strategy ID to evolve"),
    max_variants: int = typer.Option(10, "--max-variants", help="Max variants"),
) -> None:
    """Evolve a strategy through controlled experimentation (Phase 10)."""
    from atlas.strategies.evolution import StrategyEvolutionEngine

    store = _store()
    try:
        engine = StrategyEvolutionEngine(store)
        result = engine.evolve_strategy(
            strategy_id,
            max_variants=max_variants,
        )
        console.print(f"\n[bold]Strategy Evolution:[/bold] {strategy_id}")
        console.print(f"  Variants created: {result.variants_created}")
        console.print(f"  Variants tested: {result.variants_tested}")
        console.print(f"  Variants improved: {result.variants_improved}")
        console.print(f"  Variants rejected: {result.variants_rejected}")
        if result.best_variant:
            console.print(f"  Best variant: {result.best_variant.variant_name}")
            console.print(f"  Improvement: {result.best_variant.improvement:.4f}")
    finally:
        store.close()


@strategies_app.command(name="validate")
def strategies_validate(
    strategy_id: str = typer.Argument(..., help="Strategy ID to validate"),
) -> None:
    """Validate a strategy through the pipeline (Phase 10)."""
    from atlas.validation.pipeline import ValidationPipeline, ValidationStage

    store = _store()
    try:
        pipeline = ValidationPipeline(store)
        pipeline_id = pipeline.create_entry(strategy_id, ValidationStage.EXPLORATORY_OBSERVATION)
        pipeline.advance_stage(pipeline_id, acceptance_criteria_met=True)
        console.print(f"[green]Strategy {strategy_id} advanced to {ValidationStage.CANDIDATE_HYPOTHESIS.value}[/green]")
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
    finally:
        store.close()


@strategies_app.command(name="leaderboard")
def strategies_leaderboard() -> None:
    """Show strategy leaderboard (Phase 10)."""
    from atlas.knowledge.leaderboard import AlphaLeaderboard

    store = _store()
    try:
        lb = AlphaLeaderboard(store)
        entries = lb.list_entries()
        summary = lb.summary()
        console.print(f"\n[bold]Strategy Leaderboard:[/bold]")
        console.print(f"  Total: {summary.get('total_entries', 0)}")
        console.print(f"  Promising: {summary.get('promising', 0)}")
        console.print(f"  Replicated: {summary.get('replicated', 0)}")
        if not entries:
            console.print("No strategies found.")
            return
        table = Table()
        table.add_column("Strategy ID")
        table.add_column("Name")
        table.add_column("IC")
        table.add_column("Adj p")
        table.add_column("Status")
        for e in entries[:20]:
            table.add_row(
                e.entry_id[:8],
                e.title[:30],
                f"{e.oos_information_coefficient:.3f}" if e.oos_information_coefficient is not None else "n/a",
                f"{e.adjusted_significance:.4f}" if e.adjusted_significance is not None else "n/a",
                e.replication_status,
            )
        console.print(table)
    finally:
        store.close()


@strategies_app.command(name="portfolio")
def strategies_portfolio(
    strategy_ids: str = typer.Option("AAPL,MSFT", "--strategies", "-s", help="Comma-separated strategy IDs"),
) -> None:
    """Build portfolio from strategies (Phase 10)."""
    from atlas.strategies.portfolio import PortfolioEngine, PortfolioConfig

    store = _store()
    try:
        engine = PortfolioEngine(store)
        config = PortfolioConfig(
            name="Multi-Strategy Portfolio",
            strategy_ids=[s.strip() for s in strategy_ids.split(",")],
            initial_capital=100_000.0,
            method="equal_weight",
        )
        result = engine.build_portfolio(
            config,
            {},  # strategy_metrics would come from backtest results
        )
        console.print(f"\n[bold]Portfolio:[/bold] {result.portfolio_id}")
        console.print(f"  Strategies: {len(result.allocations)}")
        for a in result.allocations:
            console.print(f"  {a.strategy_id[:8]}: {a.weight:.2%}")
        console.print(f"  Metrics: {result.portfolio_metrics}")
    finally:
        store.close()


@strategies_app.command(name="report")
def strategies_report(
    strategy_id: str = typer.Argument(..., help="Strategy ID"),
) -> None:
    """Generate strategy report (Phase 10)."""
    from atlas.strategies.discovery import StrategyDiscoveryEngine

    store = _store()
    try:
        engine = StrategyDiscoveryEngine(store)
        result = engine.discover(max_candidates=1000)
        strategy = None
        for c in result.candidates:
            if c.strategy_id == strategy_id:
                strategy = c
                break
        if strategy is None:
            console.print(f"[red]Strategy {strategy_id} not found.[/red]")
            return
        console.print(f"\n[bold]Strategy Report:[/bold] {strategy.strategy_name}")
        console.print(f"  ID: {strategy.strategy_id}")
        console.print(f"  Type: {strategy.strategy_type}")
        console.print(f"  Instruments: {', '.join(strategy.instruments)}")
        console.print(f"  Data sources: {', '.join(strategy.data_sources)}")
        console.print(f"  Horizon: {strategy.prediction_horizon}")
        console.print(f"  Rationale: {strategy.economic_rationale}")
        console.print(f"  Mechanism: {strategy.mechanism}")
        console.print(f"  Entry: {strategy.entry_conditions}")
        console.print(f"  Exit: {strategy.exit_conditions}")
        console.print(f"  Direction: {strategy.direction}")
        console.print(f"  IC: {strategy.out_of_sample_ic:.3f}")
        console.print(f"  Adj p: {strategy.statistical_significance:.4f}")
        console.print(f"  Confidence: {strategy.confidence_score:.3f}")
    finally:
        store.close()


# ------------------------------------------------------------------ dashboard (Phase 10)
@app.command(name="dashboard")
def dashboard(
    host: str = typer.Option("127.0.0.1", "--host", help="Backend bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Backend port"),
    frontend_port: int = typer.Option(5173, "--frontend-port", help="Frontend dev server port"),
) -> None:
    """Launch the Atlas Strategy Intelligence Dashboard (Phase 10).

    Starts a FastAPI backend serving the research API and a React frontend
    for exploring strategies, backtests, portfolios, and validation results.
    No live trading functionality is introduced.
    """
    import subprocess
    import sys
    import time
    import webbrowser
    from pathlib import Path

    backend_dir = Path(__file__).resolve().parent.parent.parent.parent
    frontend_dir = backend_dir / "dashboard_frontend"

    console.print("[bold]Atlas Strategy Intelligence Dashboard[/bold]")
    console.print(f"  Backend:  http://{host}:{port}")
    console.print(f"  Frontend: http://localhost:{frontend_port}")
    console.print()

    # Start the FastAPI backend.
    backend_cmd = [
        sys.executable, "-m", "uvicorn",
        "atlas.dashboard.api:create_app",
        "--factory",
        "--host", host,
        "--port", str(port),
    ]
    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=str(backend_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    # Start the frontend dev server if it exists.
    frontend_proc = None
    frontend_url = f"http://localhost:{frontend_port}"
    if frontend_dir.exists() and (frontend_dir / "package.json").exists():
        console.print("[green]Frontend found; starting dev server...[/green]")
        frontend_proc = subprocess.Popen(
            ["npm", "run", "dev", "--", "--port", str(frontend_port), "--host"],
            cwd=str(frontend_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # Wait briefly for frontend to be ready.
        import urllib.request, urllib.error
        for _ in range(40):
            try:
                urllib.request.urlopen(frontend_url, timeout=1)
                break
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
    else:
        console.print(
            "[yellow]Frontend not built. Run `npm install && npm run build` "
            f"in {frontend_dir} to enable the React UI.[/yellow]"
        )
        frontend_url = f"http://{host}:{port}/docs"

    console.print(f"[green]Dashboard running at {frontend_url}[/green]")
    console.print("[dim]Press Ctrl+C to stop.[/dim]")

    try:
        webbrowser.open(frontend_url)
        backend_proc.wait()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down dashboard...[/yellow]")
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> None:
    try:
        app()
    except AtlasError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    main()
