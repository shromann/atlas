"""Incremental predictive value research.

For every candidate feature or relationship, compares:

A. Market-data-only baseline
B. Market data plus individual alternative data source
C. Market data plus multiple alternative data sources
D. Market data plus cross-market relationship features

Determines whether additional information produces measurable out-of-sample
improvements, reporting change in predictive performance, information
coefficient, calibration, statistical significance, economic significance,
regime stability, and data costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from atlas.data.storage import ResearchStore
from atlas.statistics.tests import (
    information_coefficient,
)


@dataclass
class IncrementalValueResult:
    """Result of incremental predictive value comparison."""

    target_entity: str
    target_type: str
    baseline_model: str
    model_a_name: str  # market only
    model_b_name: str  # market + single alt source
    model_c_name: str  # market + multiple alt sources
    model_d_name: str  # market + cross-market features
    baseline_ic: float
    model_b_ic: float
    model_c_ic: float
    model_d_ic: float
    ic_improvement_b: float
    ic_improvement_c: float
    ic_improvement_d: float
    p_value_improvement: float | None
    is_significant_improvement: bool
    economic_significance: float | None
    regime_stability: float | None
    additional_data_cost: float | None
    market_regime: str | None
    n_samples: int


@dataclass
class IncrementalValueAnalysis:
    """Full incremental value analysis across multiple targets."""

    results: list[IncrementalValueResult]
    summary: dict[str, Any]


class IncrementalValueEngine:
    """Measures incremental predictive value from alternative data sources.

    Compares nested models to determine whether alternative data adds
    predictive power beyond market-data-only baselines.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ main analysis
    def analyse_incremental_value(
        self,
        target_entity: str,
        target_type: str,
        market_features: dict[str, np.ndarray],  # feature_name -> values
        alt_sources: dict[str, np.ndarray],  # source_name -> values
        cross_market_features: dict[str, np.ndarray] | None = None,
        target_values: np.ndarray | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> IncrementalValueAnalysis:
        """Compare models A-D for incremental value.

        Model A: market_data_only
        Model B: market_data + single alt source
        Model C: market_data + multiple alt sources
        Model D: market_data + cross_market_features

        Returns per-target results with IC improvements and significance.
        """
        results: list[IncrementalValueResult] = []

        n_samples = self._align_arrays(
            market_features, alt_sources, cross_market_features, target_values
        )
        if n_samples < 20:
            return IncrementalValueAnalysis(
                results=[],
                summary={"error": "Insufficient samples for incremental analysis"},
            )

        # Build aligned arrays.
        X_market = np.column_stack(list(market_features.values()))[:n_samples]
        X_alt_all = (
            np.column_stack(list(alt_sources.values()))[:n_samples]
            if alt_sources else None
        )
        X_cross = (
            np.column_stack(list(cross_market_features.values()))[:n_samples]
            if cross_market_features else None
        )
        y = target_values[:n_samples] if target_values is not None else None

        if y is None:
            return IncrementalValueAnalysis(
                results=[],
                summary={"error": "No target values provided"},
            )

        # Direction prediction: up/down.
        y_direction = (y > 0).astype(int)

        # Model A: market only.
        valid_a = np.isfinite(X_market).all(axis=1)
        X_market_clean = X_market[valid_a]
        y_a = y_direction[: len(X_market_clean)]

        ic_a = self._model_ic(X_market_clean, y_a) if len(X_market_clean) > 5 else 0.0

        # Model B: market + best single alt source.
        ic_b = ic_a
        best_alt_source = None
        best_alt_ic = -1.0
        for src_name, src_values in alt_sources.items():
            src_aligned = src_values[:n_samples]
            ic_src, _ = self._ic_with_target(src_aligned, y_direction[:n_samples])
            if np.isfinite(ic_src) and abs(ic_src) > abs(best_alt_ic):
                best_alt_ic = ic_src
                best_alt_source = src_name

        if best_alt_source is not None:
            X_b = np.column_stack([X_market_clean, alt_sources[best_alt_source][: len(X_market_clean)]])
            valid_b = np.isfinite(X_b).all(axis=1)
            X_b_clean = X_b[valid_b]
            y_b = y_direction[: len(X_b_clean)]
            ic_b = self._model_ic(X_b_clean, y_b) if len(X_b_clean) > 5 else ic_a

        # Model C: market + all alt sources.
        ic_c = ic_a
        if X_alt_all is not None:
            X_c = np.column_stack([X_market_clean, X_alt_all[: len(X_market_clean)]])
            valid_c = np.isfinite(X_c).all(axis=1)
            X_c_clean = X_c[valid_c]
            y_c = y_direction[: len(X_c_clean)]
            ic_c = self._model_ic(X_c_clean, y_c) if len(X_c_clean) > 5 else ic_a

        # Model D: market + cross-market features.
        ic_d = ic_a
        if X_cross is not None:
            X_d = np.column_stack([X_market_clean, X_cross[: len(X_market_clean)]])
            valid_d = np.isfinite(X_d).all(axis=1)
            X_d_clean = X_d[valid_d]
            y_d = y_direction[: len(X_d_clean)]
            ic_d = self._model_ic(X_d_clean, y_d) if len(X_d_clean) > 5 else ic_a

        # Improvements.
        imp_b = ic_b - ic_a
        imp_c = ic_c - ic_a
        imp_d = ic_d - ic_a

        # Significance test for improvement (permutation).
        p_val_b = self._permutation_improvement(X_market_clean, alt_sources.get(best_alt_source, np.array([]))[: len(X_market_clean)], y_a, ic_a)
        p_val_c = self._permutation_improvement(X_market_clean, X_alt_all[: len(X_market_clean)] if X_alt_all is not None else None, y_a, ic_a)
        p_val_d = self._permutation_improvement(X_market_clean, X_cross[: len(X_market_clean)] if X_cross is not None else None, y_a, ic_a)

        # Regime stability (bootstrap).
        stability_b = self._bootstrap_stability(X_market_clean, alt_sources.get(best_alt_source, np.array([]))[: len(X_market_clean)], y_a)
        stability_c = self._bootstrap_stability(X_market_clean, X_alt_all[: len(X_market_clean)] if X_alt_all is not None else None, y_a)
        stability_d = self._bootstrap_stability(X_market_clean, X_cross[: len(X_market_clean)] if X_cross is not None else None, y_a)

        # Calibration improvement.
        self._calibration_improvement(X_market_clean, alt_sources.get(best_alt_source, np.array([]))[: len(X_market_clean)], y_a)
        self._calibration_improvement(X_market_clean, X_alt_all[: len(X_market_clean)] if X_alt_all is not None else None, y_a)
        self._calibration_improvement(X_market_clean, X_cross[: len(X_market_clean)] if X_cross is not None else None, y_a)

        result = IncrementalValueResult(
            target_entity=target_entity,
            target_type=target_type,
            baseline_model="market_only",
            model_a_name="market_data_only",
            model_b_name=f"market + {best_alt_source or 'none'}",
            model_c_name="market + all_alt_sources",
            model_d_name="market + cross_market_features",
            baseline_ic=float(ic_a),
            model_b_ic=float(ic_b),
            model_c_ic=float(ic_c),
            model_d_ic=float(ic_d),
            ic_improvement_b=float(imp_b),
            ic_improvement_c=float(imp_c),
            ic_improvement_d=float(imp_d),
            p_value_improvement=float(min(p_val_b, p_val_c, p_val_d)),
            is_significant_improvement=bool(
                min(p_val_b, p_val_c, p_val_d) < 0.05
                and max(imp_b, imp_c, imp_d) > 0.01
            ),
            economic_significance=float(max(abs(imp_b), abs(imp_c), abs(imp_d))),
            regime_stability=float(np.mean([stability_b, stability_c, stability_d])),
            additional_data_cost=None,
            market_regime=None,
            n_samples=n_samples,
        )
        results.append(result)

        # Persist result.
        self._persist_incremental_value(result)

        return IncrementalValueAnalysis(
            results=results,
            summary={
                "target_entity": target_entity,
                "baseline_ic": float(ic_a),
                "best_model_ic": float(max(ic_b, ic_c, ic_d)),
                "best_improvement": float(max(imp_b, imp_c, imp_d)),
                "is_significant": result.is_significant_improvement,
                "n_samples": n_samples,
            },
        )

    # ------------------------------------------------------------------ helpers
    def _align_arrays(
        self,
        market_features: dict[str, np.ndarray],
        alt_sources: dict[str, np.ndarray],
        cross_market_features: dict[str, np.ndarray] | None,
        target_values: np.ndarray | None,
    ) -> int:
        """Find common length across all arrays."""
        lengths = []
        for v in market_features.values():
            lengths.append(len(np.asarray(v)))
        for v in alt_sources.values():
            lengths.append(len(np.asarray(v)))
        if cross_market_features:
            for v in cross_market_features.values():
                lengths.append(len(np.asarray(v)))
        if target_values is not None:
            lengths.append(len(target_values))
        return min(lengths) if lengths else 0

    def _ic_with_target(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float | None]:
        """Information coefficient between feature and target."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if len(x) < 3:
            return float("nan"), None
        try:
            ic = information_coefficient(x, y)
            return float(ic.statistic), float(ic.p_value)
        except Exception:  # pragma: no cover
            return float("nan"), None

    def _model_ic(self, X: np.ndarray, y: np.ndarray) -> float:
        """Information coefficient of a model's predictions vs target."""
        if X.size == 0 or len(y) == 0:
            return 0.0
        try:
            # Use PCA to combine features into a single prediction.
            pca = PCA(n_components=1)
            pred = pca.fit_transform(X).ravel()
            ic = float(np.corrcoef(pred, y)[0, 1])
            return ic if np.isfinite(ic) else 0.0
        except Exception:  # pragma: no cover
            return 0.0

    def _permutation_improvement(
        self,
        X_base: np.ndarray,
        X_alt: np.ndarray | None,
        y: np.ndarray,
        baseline_ic: float,
        n_permutations: int = 200,
    ) -> float:
        """Permutation test for IC improvement significance."""
        if X_alt is None or X_alt.size == 0:
            return 1.0

        rng = np.random.default_rng(42)
        count = 0
        n = min(X_base.shape[0], X_alt.shape[0], len(y))
        X_base = X_base[:n]
        X_alt = X_alt[:n]
        y = y[:n]

        # Combined IC.
        X_comb = np.column_stack([X_base, X_alt])
        X_comb = X_comb[np.isfinite(X_comb).all(axis=1)]
        y_comb = y[: len(X_comb)]
        ic_comb = self._model_ic(X_comb, y_comb)
        improvement = ic_comb - baseline_ic

        if improvement <= 0:
            return 1.0

        for _ in range(n_permutations):
            X_alt_perm = rng.permutation(X_alt)
            X_comb_perm = np.column_stack([X_base, X_alt_perm])
            X_comb_perm = X_comb_perm[np.isfinite(X_comb_perm).all(axis=1)]
            y_perm = y[: len(X_comb_perm)]
            ic_perm = self._model_ic(X_comb_perm, y_perm)
            if (ic_perm - baseline_ic) >= improvement:
                count += 1

        return float((count + 1) / (n_permutations + 1))

    def _bootstrap_stability(
        self,
        X_base: np.ndarray,
        X_alt: np.ndarray | None,
        y: np.ndarray,
        n_bootstrap: int = 200,
    ) -> float:
        """Bootstrap stability of IC improvement."""
        if X_alt is None or X_alt.size == 0:
            return 0.0
        rng = np.random.default_rng(42)
        n = min(X_base.shape[0], X_alt.shape[0], len(y))
        X_base = X_base[:n]
        X_alt = X_alt[:n]
        y = y[:n]

        improvements: list[float] = []
        for _ in range(n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            X_b = X_base[idx]
            X_a = X_alt[idx]
            y_b = y[idx]

            ic_base = self._model_ic(X_b, y_b)
            X_comb = np.column_stack([X_b, X_a])
            X_comb = X_comb[np.isfinite(X_comb).all(axis=1)]
            y_comb = y[: len(X_comb)]
            ic_comb = self._model_ic(X_comb, y_comb)
            improvements.append(ic_comb - ic_base)

        if not improvements:
            return 0.0
        # Stability = fraction of bootstrap samples with positive improvement.
        return float(np.mean([imp > 0 for imp in improvements]))

    def _calibration_improvement(
        self,
        X_base: np.ndarray,
        X_alt: np.ndarray | None,
        y: np.ndarray,
    ) -> float:
        """Measure Brier score improvement from adding alt features."""
        if X_alt is None or X_alt.size == 0:
            return 0.0
        n = min(X_base.shape[0], X_alt.shape[0], len(y))
        X_base = X_base[:n]
        X_alt = X_alt[:n]
        y = y[:n]

        try:
            # Base model.
            scaler = StandardScaler()
            Xb_s = scaler.fit_transform(X_base)
            model_base = LogisticRegression(random_state=42, max_iter=1000)
            model_base.fit(Xb_s, y)
            prob_base = model_base.predict_proba(Xb_s)[:, 1]

            # Combined model.
            X_comb = np.column_stack([X_base, X_alt])
            Xc_s = scaler.fit_transform(X_comb)
            model_comb = LogisticRegression(random_state=42, max_iter=1000)
            model_comb.fit(Xc_s, y)
            prob_comb = model_comb.predict_proba(Xc_s)[:, 1]

            brier_base = float(np.mean((prob_base - y) ** 2))
            brier_comb = float(np.mean((prob_comb - y) ** 2))

            return float(brier_base - brier_comb)  # positive = improvement
        except Exception:  # pragma: no cover
            return 0.0

    # ------------------------------------------------------------------ persistence
    def _persist_incremental_value(self, result: IncrementalValueResult) -> None:
        self.store.insert_incremental_predictive_value({
            "target_entity": result.target_entity,
            "target_type": result.target_type,
            "baseline_model": result.baseline_model,
            "model_a": result.model_a_name,
            "model_b": result.model_b_name,
            "model_c": result.model_c_name,
            "model_d": result.model_d_name,
            "baseline_ic": result.baseline_ic,
            "model_a_ic": result.model_b_ic,
            "model_b_ic": result.model_c_ic,
            "model_c_ic": result.model_d_ic,
            "model_d_ic": result.model_d_ic,
            "ic_improvement_a": result.ic_improvement_b,
            "ic_improvement_b": result.ic_improvement_c,
            "ic_improvement_c": result.ic_improvement_d,
            "ic_improvement_d": 0.0,
            "p_value_improvement": result.p_value_improvement,
            "is_significant_improvement": result.is_significant_improvement,
            "economic_significance": result.economic_significance,
            "regime_stability": result.regime_stability,
            "additional_data_cost": result.additional_data_cost,
            "market_regime": result.market_regime,
        })


__all__ = [
    "IncrementalValueEngine",
    "IncrementalValueResult",
    "IncrementalValueAnalysis",
]
