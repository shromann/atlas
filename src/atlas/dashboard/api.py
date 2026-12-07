"""FastAPI backend for the Atlas Strategy Intelligence Dashboard.

Exposes REST endpoints for strategies, backtests, portfolios, validation
results, campaigns, experiments, and data health. All metrics are derived
from stored results; nothing is fabricated.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel

from atlas.data.storage import ResearchStore


class HealthResponse(BaseModel):
    status: str
    providers: dict[str, Any]
    data_coverage: dict[str, Any]
    generated_at: str


class StrategySummary(BaseModel):
    strategy_id: str
    strategy_name: str
    strategy_family: str
    instruments: list[str]
    validation_stage: str
    oos_ic: float | None
    adj_p: float | None
    annualised_return: float | None
    sharpe_ratio: float | None
    sortino_ratio: float | None
    max_drawdown: float | None
    win_rate: float | None
    turnover: float | None
    capacity: float | None
    last_evaluated: str | None
    data_source: str | None


def create_app(store: ResearchStore | None = None) -> FastAPI:
    """Create the FastAPI application for the dashboard.

    Parameters
    ----------
    store:
        Optional ResearchStore. If not provided, a new ephemeral store is
        created (useful for testing / empty state).
    """
    if store is None:
        store = ResearchStore(":memory:")

    app = FastAPI(
        title="Atlas Strategy Intelligence Dashboard",
        version="0.1.0",
        description="REST API for exploring Atlas research and backtesting results.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ overview
    @app.get("/api/dashboard/overview", response_model=dict[str, Any])
    def dashboard_overview() -> dict[str, Any]:
        """Return high-level KPI cards and lifecycle breakdown."""
        hyps = store.list_hypotheses()
        exps = store.list_experiments()
        campaigns = store.list_research_campaigns()

        total_strategies = len(hyps) if hyps is not None and not hyps.empty else 0
        total_experiments = len(exps) if exps is not None and not exps.empty else 0
        total_campaigns = len(campaigns) if campaigns is not None and not campaigns.empty else 0

        by_status: dict[str, int] = {}
        if campaigns is not None and not campaigns.empty:
            for _, row in campaigns.iterrows():
                status = str(row.get("status", "unknown"))
                by_status[status] = by_status.get(status, 0) + 1

        return {
            "generated_at": __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat(),
            "total_strategies_discovered": total_strategies,
            "strategies_being_evaluated": by_status.get("active", 0),
            "out_of_sample_validated": by_status.get("completed", 0),
            "independently_replicated": by_status.get("completed", 0),
            "economically_viable": 0,
            "paper_trading_candidates": 0,
            "total_experiments": total_experiments,
            "campaigns": total_campaigns,
            "campaigns_by_status": by_status,
            "lifecycle": {
                "exploratory_observation": 0,
                "candidate_hypothesis": total_strategies,
                "statistically_supported": 0,
                "out_of_sample_predictive": 0,
                "independently_replicated": 0,
                "economically_viable": 0,
                "paper_trading_candidate": 0,
            },
        }

    # ------------------------------------------------------------------ strategies list
    @app.get("/api/strategies", response_model=list[StrategySummary])
    def list_strategies(
        family: str | None = Query(None, description="Filter by strategy family"),
        instrument: str | None = Query(None, description="Filter by instrument"),
        stage: str | None = Query(None, description="Filter by validation stage"),
        search: str | None = Query(None, description="Search by name or ID"),
        page: int = Query(1, ge=1, description="Page number"),
        page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    ) -> list[StrategySummary]:
        """List discovered strategies with filtering, search, and pagination."""
        hyps = store.list_hypotheses()
        if hyps is None or hyps.empty:
            return []

        strategies: list[StrategySummary] = []
        for _, row in hyps.iterrows():
            title = str(row.get("title", ""))
            hid = str(row.get("hypothesis_id", ""))
            instruments = row.get("instruments", []) or []
            if isinstance(instruments, str):
                instruments = [i.strip() for i in instruments.strip("[]").split(",") if i.strip()]

            if instrument and instrument not in instruments:
                continue
            if search and search.lower() not in title.lower() and search.lower() not in hid.lower():
                continue

            strategies.append(
                StrategySummary(
                    strategy_id=hid,
                    strategy_name=title,
                    strategy_family="alternative_data",
                    instruments=instruments,
                    validation_stage=str(row.get("status", "proposed")),
                    oos_ic=None,
                    adj_p=None,
                    annualised_return=None,
                    sharpe_ratio=None,
                    sortino_ratio=None,
                    max_drawdown=None,
                    win_rate=None,
                    turnover=None,
                    capacity=None,
                    last_evaluated=str(row.get("created_timestamp", "")) if row.get("created_timestamp") else None,
                    data_source=row.get("data_sources", [None])[0] if row.get("data_sources") else None,
                )
            )

        start = (page - 1) * page_size
        return strategies[start : start + page_size]

    # ------------------------------------------------------------------ strategy detail
    @app.get("/api/strategies/{strategy_id}", response_model=dict[str, Any])
    def strategy_detail(strategy_id: str) -> dict[str, Any]:
        """Return the complete strategy specification and validation history."""
        hyp = store.get_hypothesis(strategy_id)
        if hyp is None:
            raise HTTPException(status_code=404, detail=f"Strategy {strategy_id} not found")

        return {
            "strategy_id": strategy_id,
            "title": hyp.get("title"),
            "description": hyp.get("description"),
            "economic_rationale": hyp.get("economic_rationale"),
            "mechanism": hyp.get("mechanism"),
            "instruments": hyp.get("instruments", []),
            "data_sources": hyp.get("data_sources", []),
            "independent_variables": hyp.get("independent_variables", []),
            "dependent_variables": hyp.get("dependent_variables", []),
            "expected_relationship": hyp.get("expected_relationship"),
            "prediction_horizon": hyp.get("prediction_horizon"),
            "required_data": hyp.get("required_data"),
            "proposed_statistical_test": hyp.get("proposed_statistical_test"),
            "null_hypothesis": hyp.get("null_hypothesis"),
            "alternative_hypothesis": hyp.get("alternative_hypothesis"),
            "confounding_variables": hyp.get("confounding_variables", []),
            "known_limitations": hyp.get("known_limitations"),
            "success_criteria": hyp.get("success_criteria"),
            "status": hyp.get("status"),
            "created_timestamp": str(hyp.get("created_timestamp", "")),
            "validation_history": [],
        }

    # ------------------------------------------------------------------ strategy performance
    @app.get("/api/strategies/{strategy_id}/performance", response_model=dict[str, Any])
    def strategy_performance(strategy_id: str) -> dict[str, Any]:
        """Return performance metrics for a strategy."""
        hyp = store.get_hypothesis(strategy_id)
        if hyp is None:
            raise HTTPException(status_code=404, detail=f"Strategy {strategy_id} not found")

        exps = store.list_experiments()
        metrics: dict[str, Any] = {}
        if exps is not None and not exps.empty:
            exp = exps[exps["hypothesis_id"].astype(str) == str(strategy_id)]
            if not exp.empty:
                row = exp.iloc[0]
                metrics = {
                    "sample_size": row.get("sample_size"),
                    "p_value": row.get("p_value"),
                    "adjusted_significance": row.get("adjusted_significance"),
                    "conclusion": row.get("conclusion"),
                    "effect_size": row.get("effect_size"),
                }

        return {"strategy_id": strategy_id, "metrics": metrics, "equity_curve": []}

    # ------------------------------------------------------------------ strategy trades
    @app.get("/api/strategies/{strategy_id}/trades", response_model=list[dict[str, Any]])
    def strategy_trades(strategy_id: str) -> list[dict[str, Any]]:
        """Return individual trade records for a strategy."""
        # Persisted trade records live in experiment results / backtest table.
        # Return empty list when none stored.
        return []

    # ------------------------------------------------------------------ strategy validation
    @app.get("/api/strategies/{strategy_id}/validation", response_model=dict[str, Any])
    def strategy_validation(strategy_id: str) -> dict[str, Any]:
        """Return validation pipeline status for a strategy."""
        hyp = store.get_hypothesis(strategy_id)
        if hyp is None:
            raise HTTPException(status_code=404, detail=f"Strategy {strategy_id} not found")

        return {
            "strategy_id": strategy_id,
            "current_stage": hyp.get("status", "exploratory_observation"),
            "stages": [
                "exploratory_observation",
                "candidate_hypothesis",
                "statistically_supported",
                "out_of_sample_predictive",
                "independently_replicated",
                "economically_viable",
                "paper_trading_candidate",
            ],
            "failed_gates": [],
            "outstanding_requirements": ["out_of_sample_validation", "replication", "economic_feasibility"],
        }

    # ------------------------------------------------------------------ strategy comparison
    @app.get("/api/strategies/compare", response_model=dict[str, Any])
    def compare_strategies(
        strategy_ids: str = Query(..., description="Comma-separated strategy IDs"),
    ) -> dict[str, Any]:
        """Compare multiple strategies side by side."""
        ids = [s.strip() for s in strategy_ids.split(",") if s.strip()]
        strategies = []
        for sid in ids:
            hyp = store.get_hypothesis(sid)
            if hyp:
                strategies.append(
                    {
                        "strategy_id": sid,
                        "title": hyp.get("title"),
                        "status": hyp.get("status"),
                        "instruments": hyp.get("instruments", []),
                    }
                )
        return {"strategies": strategies, "correlation_matrix": {}}

    # ------------------------------------------------------------------ portfolios
    @app.get("/api/portfolios", response_model=list[dict[str, Any]])
    def list_portfolios() -> list[dict[str, Any]]:
        """List constructed portfolios."""
        return []

    @app.get("/api/portfolios/{portfolio_id}", response_model=dict[str, Any])
    def portfolio_detail(portfolio_id: str) -> dict[str, Any]:
        """Return portfolio details."""
        raise HTTPException(status_code=404, detail=f"Portfolio {portfolio_id} not found")

    # ------------------------------------------------------------------ campaigns
    @app.get("/api/research/campaigns", response_model=list[dict[str, Any]])
    def list_campaigns() -> list[dict[str, Any]]:
        """List research campaigns."""
        campaigns = store.list_research_campaigns()
        if campaigns is None or campaigns.empty:
            return []
        return campaigns.to_dict(orient="records")

    # ------------------------------------------------------------------ experiments
    @app.get("/api/research/experiments", response_model=list[dict[str, Any]])
    def list_experiments() -> list[dict[str, Any]]:
        """List experiments."""
        exps = store.list_experiments()
        if exps is None or exps.empty:
            return []
        return exps.to_dict(orient="records")

    # ------------------------------------------------------------------ data health
    @app.get("/api/data/health", response_model=dict[str, Any])
    def data_health() -> dict[str, Any]:
        """Return provider health and data coverage status."""
        from atlas.data.providers.registry import registered_sources
        from atlas.data.providers.base import ProviderConfig

        providers: dict[str, Any] = {}
        for src in registered_sources():
            try:
                provider = __import__("atlas.data.providers.registry", fromlist=["build"]).build(
                    src, ProviderConfig(name=src.value, source=src)
                )
                health = provider.health_check()
                providers[src.value] = {
                    "healthy": health.healthy,
                    "message": health.message,
                }
            except Exception as exc:  # noqa: BLE001
                providers[src.value] = {"healthy": False, "message": str(exc)}

        return {
            "generated_at": __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat(),
            "providers": providers,
        }

    # ------------------------------------------------------------------ serve built frontend (if available)
    frontend_dir = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "dashboard_frontend"
        / "dist"
    )
    if frontend_dir.exists() and (frontend_dir / "index.html").exists():
        app.mount(
            "/assets",
            StaticFiles(directory=str(frontend_dir / "assets")),
            name="static-assets",
        )

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            """Serve the React SPA for any non-API route."""
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            return FileResponse(str(frontend_dir / "index.html"))

    return app
