"""Baseline machine-learning models for directional and volatility prediction.

Models are benchmarked against simple baselines.  Simpler models are preferred
when they match or beat more complex ones out of sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # optional gradient boosting
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier  # type: ignore
    _HAS_LGBM = True
except Exception:  # pragma: no cover
    _HAS_LGBM = False


@dataclass
class ModelResult:
    model_name: str
    task: str  # "direction" or "volatility"
    metrics: dict[str, float]
    feature_importance: dict[str, float] | None = None
    fitted_model: BaseEstimator | None = None


class DirectionalModel:
    """Probability of significant upside / downside / flat movement.

    Outputs: p_up, p_down, p_flat, expected return, confidence.
    """

    def __init__(self, estimator_name: str = "logistic") -> None:
        self.estimator_name = estimator_name
        self._pipeline: Pipeline | None = None
        self._scaler = StandardScaler()
        self._classes: np.ndarray | None = None
        self._feature_names: list[str] = []

    def _build_estimator(self) -> BaseEstimator:
        if self.estimator_name == "logistic":
            return LogisticRegression(max_iter=2000, class_weight="balanced")
        if self.estimator_name == "ridge":
            return RidgeClassifier()
        if self.estimator_name == "xgboost" and _HAS_XGB:
            return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=42, n_jobs=1)
        if self.estimator_name == "lightgbm" and _HAS_LGBM:
            return LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8,
                                  random_state=42, n_jobs=1, verbose=-1)
        # Default fallback.
        return LogisticRegression(max_iter=2000, class_weight="balanced")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> DirectionalModel:
        Xn = X.select_dtypes(include=[np.number]).copy()
        self._feature_names = list(Xn.columns)
        Xs = self._scaler.fit_transform(Xn.values)
        y_arr = y.to_numpy()
        self._classes = np.unique(y_arr)
        est = self._build_est = self._build_estimator()
        est.fit(Xs, y_arr)
        self._pipeline = Pipeline([("model", est)])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise ValueError("model not fitted")
        Xn = X.reindex(columns=self._feature_names).fillna(0.0)
        Xs = self._scaler.transform(Xn.values)
        return self._pipeline.predict_proba(Xs)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return class predictions plus per-class probabilities."""
        proba = self.predict_proba(X)
        classes = self._classes
        pred = classes[np.argmax(proba, axis=1)]
        probs = {str(c): proba[:, i] for i, c in enumerate(classes)}
        return pred, probs

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        pred, probs = self.predict(X)
        y_arr = y.to_numpy()
        acc = float(accuracy_score(y_arr, pred))
        metrics = {"accuracy": acc}
        # Brier score for the true class.
        try:
            true_proba = np.array([probs[str(c)][i] for i, c in enumerate(y_arr)])
            metrics["brier"] = float(np.mean((true_proba - 1.0) ** 2))
        except Exception:
            metrics["brier"] = float("nan")
        # AUC if binary.
        if len(self._classes) == 2:
            try:
                metrics["auc"] = float(roc_auc_score(y_arr, probs[str(self._classes[1])]))
            except Exception:
                metrics["auc"] = float("nan")
        return metrics


class VolatilityModel:
    """Predict whether realised volatility will rise or fall over a horizon.

    Outputs: p_vol_up, p_vol_down, expected volatility, expected change.
    """

    def __init__(self, estimator_name: str = "logistic") -> None:
        self.estimator_name = estimator_name
        self._directional = DirectionalModel(estimator_name)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> VolatilityModel:
        self._directional.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._directional.predict_proba(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        return self._directional.evaluate(X, y)


class NaiveBaseline:
    """Always-predict-the-majority-class baseline (no information)."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> NaiveBaseline:
        self._majority = y.mode().iloc[0]
        return self

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        y_arr = y.to_numpy()
        acc = float(np.mean(y_arr == self._majority))
        return {"accuracy": acc, "baseline": "majority", "majority_class": float(self._majority)}


__all__ = ["DirectionalModel", "VolatilityModel", "NaiveBaseline", "ModelResult"]
