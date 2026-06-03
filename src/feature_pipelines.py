from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from match_models import FEATURES


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    estimator: object
    family: str
    uses_pca: bool = False
    notes: str = ""


def numeric_preprocessor(features: Sequence[str], scale: bool = True, pca_variance: float | None = None) -> Pipeline:
    steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if pca_variance is not None:
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full")))
    return Pipeline(steps)


def make_pipeline_for_model(model: object, features: Sequence[str], scale: bool = True, pca_variance: float | None = None) -> Pipeline:
    prep = ColumnTransformer(
        transformers=[("num", numeric_preprocessor(features, scale=scale, pca_variance=pca_variance), list(features))],
        remainder="drop",
    )
    return Pipeline([("prep", prep), ("model", model)])


def candidate_goal_models(features: Sequence[str] = FEATURES, random_state: int = 7, include_slow: bool = False, include_external: bool = False) -> list[CandidateSpec]:
    """Candidate expected-goals models for temporal model selection.

    The default set is intentionally sklearn-only so the project runs without
    compiled optional dependencies. XGBoost/LightGBM/CatBoost candidates are
    added automatically when those packages are installed.
    """
    specs: list[CandidateSpec] = []

    for alpha in [0.001, 0.01, 0.03, 0.1, 0.3]:
        specs.append(
            CandidateSpec(
                name=f"poisson_alpha_{alpha:g}",
                estimator=make_pipeline_for_model(PoissonRegressor(alpha=alpha, max_iter=2000), features, scale=True),
                family="poisson",
                notes="Scaled Poisson GLM",
            )
        )

    for variance in [0.90, 0.95, 0.99]:
        specs.append(
            CandidateSpec(
                name=f"poisson_pca_{int(variance * 100)}",
                estimator=make_pipeline_for_model(PoissonRegressor(alpha=0.03, max_iter=2000), features, scale=True, pca_variance=variance),
                family="poisson_pca",
                uses_pca=True,
                notes=f"Poisson GLM after PCA retaining {variance:.0%} variance",
            )
        )

    specs.extend(
        [
            CandidateSpec(
                name="gradient_boosting",
                estimator=make_pipeline_for_model(
                    GradientBoostingRegressor(n_estimators=160, learning_rate=0.035, max_depth=2, min_samples_leaf=10, random_state=random_state),
                    features,
                    scale=False,
                ),
                family="gradient_boosting",
                notes="Fast sklearn gradient boosting regressor",
            ),
            CandidateSpec(
                name="random_forest",
                estimator=make_pipeline_for_model(
                    RandomForestRegressor(n_estimators=180, min_samples_leaf=8, random_state=random_state, n_jobs=1),
                    features,
                    scale=False,
                ),
                family="bagging",
                notes="Nonlinear tree ensemble",
            ),
            CandidateSpec(
                name="extra_trees",
                estimator=make_pipeline_for_model(
                    ExtraTreesRegressor(n_estimators=220, min_samples_leaf=8, random_state=random_state, n_jobs=1),
                    features,
                    scale=False,
                ),
                family="bagging",
                notes="High-variance-reducing tree ensemble",
            ),
            CandidateSpec(
                name="knn_pca_95",
                estimator=make_pipeline_for_model(
                    KNeighborsRegressor(n_neighbors=35, weights="distance"),
                    features,
                    scale=True,
                    pca_variance=0.95,
                ),
                family="knn_pca",
                uses_pca=True,
                notes="Local smoother after PCA",
            ),
        ]
    )

    if include_slow:
        specs.append(
            CandidateSpec(
                name="mlp_pca_95",
                estimator=make_pipeline_for_model(
                    MLPRegressor(hidden_layer_sizes=(128, 64), alpha=0.01, learning_rate_init=0.002, max_iter=700, random_state=random_state),
                    features,
                    scale=True,
                    pca_variance=0.95,
                ),
                family="neural_pca",
                uses_pca=True,
                notes="Small tabular neural net after PCA",
            )
        )

    # Optional third-party tabular boosters. They are not in requirements.txt by
    # default, but this keeps the search space expandable.
    if not include_external:
        return specs

    try:
        from xgboost import XGBRegressor  # type: ignore

        specs.append(
            CandidateSpec(
                name="xgboost_poisson",
                estimator=make_pipeline_for_model(
                    XGBRegressor(
                        objective="count:poisson",
                        n_estimators=450,
                        max_depth=3,
                        learning_rate=0.035,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                    features,
                    scale=False,
                ),
                family="xgboost",
                notes="Optional XGBoost Poisson objective",
            )
        )
    except Exception:
        pass

    try:
        from lightgbm import LGBMRegressor  # type: ignore

        specs.append(
            CandidateSpec(
                name="lightgbm_poisson",
                estimator=make_pipeline_for_model(
                    LGBMRegressor(
                        objective="poisson",
                        n_estimators=550,
                        learning_rate=0.03,
                        num_leaves=20,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=random_state,
                        n_jobs=1,
                        verbose=-1,
                    ),
                    features,
                    scale=False,
                ),
                family="lightgbm",
                notes="Optional LightGBM Poisson objective",
            )
        )
    except Exception:
        pass

    try:
        from catboost import CatBoostRegressor  # type: ignore

        specs.append(
            CandidateSpec(
                name="catboost_poisson",
                estimator=make_pipeline_for_model(
                    CatBoostRegressor(
                        loss_function="Poisson",
                        iterations=550,
                        depth=4,
                        learning_rate=0.035,
                        l2_leaf_reg=4.0,
                        random_seed=random_state,
                        verbose=False,
                    ),
                    features,
                    scale=False,
                ),
                family="catboost",
                notes="Optional CatBoost Poisson objective",
            )
        )
    except Exception:
        pass

    try:
        from tabpfn import TabPFNRegressor  # type: ignore

        specs.append(
            CandidateSpec(
                name="tabpfn_regressor",
                estimator=make_pipeline_for_model(
                    TabPFNRegressor(),
                    features,
                    scale=False,
                ),
                family="tabpfn",
                notes="Optional TabPFN-style tabular foundation model",
            )
        )
    except Exception:
        pass

    return specs
