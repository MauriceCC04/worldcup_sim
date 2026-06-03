from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone


class WeightedGoalEnsemble(BaseEstimator, RegressorMixin):
    """Weighted soft-voting ensemble for expected-goals regressors.

    Each base estimator must implement ``predict(X)`` and return non-negative
    expected goals. The ensemble averages predicted lambdas, then applies a
    simple calibration multiplier learned on validation / out-of-fold data.
    """

    def __init__(
        self,
        estimators: Sequence[tuple[str, object]],
        weights: Sequence[float] | None = None,
        lambda_multiplier: float = 1.0,
        clip_min: float = 0.03,
        clip_max: float = 6.0,
    ) -> None:
        self.estimators = list(estimators)
        self.weights = None if weights is None else list(weights)
        self.lambda_multiplier = float(lambda_multiplier)
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)

    def fit(self, X: pd.DataFrame, y: Iterable[float], sample_weight: Iterable[float] | None = None):
        fitted: List[tuple[str, object]] = []
        for name, estimator in self.estimators:
            est = clone(estimator)
            try:
                if sample_weight is not None:
                    est.fit(X, y, **_fit_params_for_sample_weight(est, sample_weight))
                else:
                    est.fit(X, y)
            except TypeError:
                est.fit(X, y)
            fitted.append((name, est))
        self.estimators_ = fitted
        self.weights_ = _normalize_weights(self.weights, len(fitted))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        estimators = getattr(self, "estimators_", self.estimators)
        weights = getattr(self, "weights_", _normalize_weights(self.weights, len(estimators)))
        preds = []
        for _, estimator in estimators:
            p = np.asarray(estimator.predict(X), dtype=float)
            preds.append(np.clip(p, self.clip_min, self.clip_max))
        if not preds:
            raise ValueError("WeightedGoalEnsemble has no estimators.")
        avg = np.average(np.vstack(preds), axis=0, weights=weights)
        return np.clip(avg * self.lambda_multiplier, self.clip_min, self.clip_max)

    def named_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        estimators = getattr(self, "estimators_", self.estimators)
        out = {}
        for name, estimator in estimators:
            out[name] = np.asarray(estimator.predict(X), dtype=float)
        out["ensemble"] = self.predict(X)
        return pd.DataFrame(out)


def _normalize_weights(weights: Sequence[float] | None, n: int) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=float)
    if weights is None:
        return np.ones(n, dtype=float) / n
    arr = np.asarray(weights, dtype=float)
    if arr.size != n:
        raise ValueError(f"Expected {n} weights, received {arr.size}.")
    arr = np.clip(arr, 0.0, None)
    if arr.sum() <= 0:
        return np.ones(n, dtype=float) / n
    return arr / arr.sum()


def _fit_params_for_sample_weight(estimator: object, sample_weight: Iterable[float]) -> dict[str, object]:
    """Best-effort sample-weight dispatch for common sklearn Pipelines."""
    if hasattr(estimator, "steps"):
        final_name = estimator.steps[-1][0]
        return {f"{final_name}__sample_weight": sample_weight}
    return {"sample_weight": sample_weight}


def weights_from_scores(report: pd.DataFrame, score_col: str = "mean_poisson_deviance", top_k: int = 5) -> pd.DataFrame:
    """Return validation-loss-based weights for candidate models.

    Lower scores get larger weights. A softmax over negative relative loss is
    used instead of hard selection so that similarly performing models can
    contribute to the final probability estimate.
    """
    if report.empty:
        raise ValueError("Cannot compute ensemble weights from an empty report.")
    ranked = report.dropna(subset=[score_col]).sort_values(score_col, ascending=True).head(top_k).copy()
    if ranked.empty:
        raise ValueError(f"Report has no valid {score_col} values.")
    losses = ranked[score_col].astype(float).to_numpy()
    best = float(np.min(losses))
    # Temperature scaled by score magnitude keeps weights from collapsing too hard.
    temp = max(0.02, 0.20 * max(abs(best), 1e-6))
    raw = np.exp(-(losses - best) / temp)
    ranked["ensemble_weight"] = raw / raw.sum()
    return ranked


def decile_calibration_report(y_true: Sequence[float], y_pred: Sequence[float], n_bins: int = 10) -> pd.DataFrame:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    if y_true_arr.size != y_pred_arr.size:
        raise ValueError("y_true and y_pred must have equal length.")
    df = pd.DataFrame({"y_true": y_true_arr, "y_pred": y_pred_arr})
    df = df.sort_values("y_pred").reset_index(drop=True)
    bins = min(n_bins, max(1, len(df)))
    df["bin"] = pd.qcut(df.index, q=bins, labels=False, duplicates="drop")
    out = (
        df.groupby("bin", observed=True)
        .agg(
            n=("y_true", "size"),
            pred_mean=("y_pred", "mean"),
            actual_mean=("y_true", "mean"),
            pred_min=("y_pred", "min"),
            pred_max=("y_pred", "max"),
        )
        .reset_index(drop=True)
    )
    out["actual_to_pred_ratio"] = out["actual_mean"] / out["pred_mean"].replace(0, np.nan)
    return out


def save_bundle(path: Path, model: object, features: Sequence[str], metadata: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(features), "metadata": dict(metadata)}, path)


def load_bundle(path: Path) -> dict[str, object]:
    return joblib.load(path)


class StackedGoalEnsemble(BaseEstimator, RegressorMixin):
    """Stacked expected-goals ensemble.

    Base estimators produce lambda predictions. A small meta-regressor, trained
    on out-of-fold base predictions, learns how to combine them. Predictions are
    clipped and optionally multiplied by the same global lambda calibration
    multiplier used by the weighted ensemble.
    """

    def __init__(
        self,
        estimators: Sequence[tuple[str, object]],
        meta_model: object,
        lambda_multiplier: float = 1.0,
        clip_min: float = 0.03,
        clip_max: float = 6.0,
    ) -> None:
        self.estimators = list(estimators)
        self.meta_model = meta_model
        self.lambda_multiplier = float(lambda_multiplier)
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)

    def fit(self, X: pd.DataFrame, y: Iterable[float], sample_weight: Iterable[float] | None = None):
        # The recommended stacking workflow fits the base estimators and meta-model in
        # model_selection.py before serialization. This method supports sklearn
        # compatibility for ad hoc use, but it is not the recommended stacking
        # training route because it would train the meta-model in-sample.
        fitted: List[tuple[str, object]] = []
        base_preds = []
        for name, estimator in self.estimators:
            est = clone(estimator)
            try:
                if sample_weight is not None:
                    est.fit(X, y, **_fit_params_for_sample_weight(est, sample_weight))
                else:
                    est.fit(X, y)
            except TypeError:
                est.fit(X, y)
            fitted.append((name, est))
            base_preds.append(np.asarray(est.predict(X), dtype=float))
        self.estimators_ = fitted
        self.model_names_ = [name for name, _ in fitted]
        meta_X = np.vstack(base_preds).T
        try:
            self.meta_model.fit(meta_X, y, sample_weight=sample_weight)
        except TypeError:
            self.meta_model.fit(meta_X, y)
        return self

    def _base_prediction_matrix(self, X: pd.DataFrame) -> np.ndarray:
        estimators = getattr(self, "estimators_", self.estimators)
        preds = []
        for _, estimator in estimators:
            p = np.asarray(estimator.predict(X), dtype=float)
            preds.append(np.clip(p, self.clip_min, self.clip_max))
        if not preds:
            raise ValueError("StackedGoalEnsemble has no estimators.")
        return np.vstack(preds).T

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        meta_X = self._base_prediction_matrix(X)
        pred = np.asarray(self.meta_model.predict(meta_X), dtype=float)
        return np.clip(pred * self.lambda_multiplier, self.clip_min, self.clip_max)

    def named_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        meta_X = self._base_prediction_matrix(X)
        names = getattr(self, "model_names_", [name for name, _ in self.estimators])
        out = {name: meta_X[:, i] for i, name in enumerate(names)}
        out["stacked"] = self.predict(X)
        return pd.DataFrame(out)
