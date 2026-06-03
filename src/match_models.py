from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from prediction_api import MatchPrediction, summarize_scoreline_probs
from squad_features import load_squad_features, squad_feature_row, squad_lookup

HOSTS = {"Mexico", "Canada", "United States"}

FEATURES = [
    "rating_diff",
    "focal_gf_ema",
    "focal_ga_ema",
    "opp_gf_ema",
    "opp_ga_ema",
    "rest_days_diff",
    "neutral",
    "is_home",
    "competitive",
    "world_cup",
    "qualifier",
]

DEFAULT_TEAM_STATE = {
    "rating": 1500.0,
    "gf_ema": 1.25,
    "ga_ema": 1.25,
    "rest_days": 30.0,
    "matches": 0,
}


@dataclass(frozen=True)
class MatchResult:
    team_a: str
    team_b: str
    goals_a: int
    goals_b: int

    @property
    def winner_90(self) -> Optional[str]:
        if self.goals_a > self.goals_b:
            return self.team_a
        if self.goals_b > self.goals_a:
            return self.team_b
        return None


class RatingPoissonModel:
    """Baseline scoreline model using only team ratings.

    This remains useful as a robust fallback when a team is missing from the
    trained model artifact or before you have trained the ML model.
    """

    def __init__(
        self,
        ratings: Mapping[str, float],
        base_goals: float = 1.32,
        rating_scale: float = 620.0,
        host_attack_boost: float = 0.10,
        max_goals: int = 8,
    ) -> None:
        self.ratings = dict(ratings)
        self.base_goals = base_goals
        self.rating_scale = rating_scale
        self.host_attack_boost = host_attack_boost
        self.max_goals = max_goals

    def rating(self, team: str) -> float:
        return float(self.ratings.get(team, 1500.0))

    def expected_goals(self, team_a: str, team_b: str, stage: str = "group") -> Tuple[float, float]:
        diff = self.rating(team_a) - self.rating(team_b)
        log_lambda_a = math.log(self.base_goals) + diff / self.rating_scale
        log_lambda_b = math.log(self.base_goals) - diff / self.rating_scale

        if stage == "group":
            if team_a in HOSTS:
                log_lambda_a += self.host_attack_boost
            if team_b in HOSTS:
                log_lambda_b += self.host_attack_boost

        lambda_a = float(np.clip(math.exp(log_lambda_a), 0.15, 4.25))
        lambda_b = float(np.clip(math.exp(log_lambda_b), 0.15, 4.25))
        return lambda_a, lambda_b

    def predict_match(self, team_a: str, team_b: str, stage: str = "group") -> MatchPrediction:
        """Return a full probability object for one fixture.

        This is the unified prediction API consumed by the simulator and by
        diagnostics. Win/draw/loss probabilities are derived from the scoreline
        distribution so group-stage goal-difference logic remains consistent.
        """
        lambda_a, lambda_b = self.expected_goals(team_a, team_b, stage=stage)
        return summarize_scoreline_probs(
            team_a=team_a,
            team_b=team_b,
            lambda_a=lambda_a,
            lambda_b=lambda_b,
            rating_diff=self.rating(team_a) - self.rating(team_b),
            max_goals=self.max_goals,
        )

    def _poisson_probs(self, lam: float) -> np.ndarray:
        probs = np.array([math.exp(-lam) * lam**k / math.factorial(k) for k in range(self.max_goals + 1)], dtype=float)
        probs[-1] += max(0.0, 1.0 - probs.sum())
        return probs / probs.sum()

    def sample_score(self, team_a: str, team_b: str, rng: np.random.Generator, stage: str = "group") -> MatchResult:
        lambda_a, lambda_b = self.expected_goals(team_a, team_b, stage=stage)
        probs_a = self._poisson_probs(lambda_a)
        probs_b = self._poisson_probs(lambda_b)
        goals_a = int(rng.choice(np.arange(self.max_goals + 1), p=probs_a))
        goals_b = int(rng.choice(np.arange(self.max_goals + 1), p=probs_b))
        return MatchResult(team_a, team_b, goals_a, goals_b)

    def knockout_winner(self, team_a: str, team_b: str, rng: np.random.Generator) -> Tuple[str, MatchResult]:
        result = self.sample_score(team_a, team_b, rng, stage="knockout")
        if result.winner_90 is not None:
            return result.winner_90, result

        p_a = 1.0 / (1.0 + math.exp(-(self.rating(team_a) - self.rating(team_b)) / 420.0))
        winner = team_a if rng.random() < p_a else team_b
        return winner, result


class TrainedPoissonModel(RatingPoissonModel):
    """Poisson goals model backed by a scikit-learn artifact.

    The model is trained from the perspective of one focal team. To predict a
    match, we score two rows: team A as focal team and team B as focal team.
    """

    def __init__(
        self,
        model_dir: Path,
        fallback_ratings: Mapping[str, float],
        max_goals: int = 8,
        host_is_home: bool = True,
    ) -> None:
        super().__init__(fallback_ratings, max_goals=max_goals)
        self.model_dir = Path(model_dir)
        self.features = FEATURES

        # Prefer the ensemble bundle produced by model_selection.py. Fall back to
        # older single-model artifacts for backwards compatibility.
        bundle_file = self.model_dir / "score_ensemble.joblib"
        best_file = self.model_dir / "best_score_model.joblib"
        legacy_file = self.model_dir / "goals_for_poisson.joblib"
        if bundle_file.exists():
            bundle = joblib.load(bundle_file)
            self.pipeline = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
            if isinstance(bundle, dict) and "features" in bundle:
                self.features = list(bundle["features"])
        elif best_file.exists():
            bundle = joblib.load(best_file)
            self.pipeline = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
            if isinstance(bundle, dict) and "features" in bundle:
                self.features = list(bundle["features"])
        else:
            self.pipeline = joblib.load(legacy_file)

        feature_file = self.model_dir / "features.json"
        if feature_file.exists():
            self.features = json.loads(feature_file.read_text())

        state_file = self.model_dir / "team_state.csv"
        if state_file.exists():
            state = pd.read_csv(state_file)
            self.team_state = {str(row["team"]): row.to_dict() for _, row in state.iterrows()}
        else:
            self.team_state = {}

        squad_file = self.model_dir / "squad_features.csv"
        if squad_file.exists():
            squad_df, squad_cols = load_squad_features(squad_file)
            self.squad_cols = squad_cols
            self.squad_lookup = squad_lookup(squad_df, squad_cols)
        else:
            self.squad_cols = []
            self.squad_lookup = {}

        self.host_is_home = host_is_home
        self._eg_cache: Dict[Tuple[str, str, str], Tuple[float, float]] = {}

    def _state(self, team: str) -> Dict[str, float]:
        raw = self.team_state.get(team, {})
        rating = raw.get("rating", self.ratings.get(team, DEFAULT_TEAM_STATE["rating"]))
        return {
            "rating": float(rating),
            "gf_ema": float(raw.get("gf_ema", DEFAULT_TEAM_STATE["gf_ema"])),
            "ga_ema": float(raw.get("ga_ema", DEFAULT_TEAM_STATE["ga_ema"])),
            "rest_days": float(raw.get("rest_days", DEFAULT_TEAM_STATE["rest_days"])),
            "matches": float(raw.get("matches", DEFAULT_TEAM_STATE["matches"])),
        }

    def rating(self, team: str) -> float:
        return self._state(team)["rating"]

    def _feature_row(self, focal: str, opponent: str, stage: str) -> Dict[str, float]:
        focal_state = self._state(focal)
        opp_state = self._state(opponent)
        neutral = 1.0
        is_home = 0.0
        if self.host_is_home and stage == "group" and focal in HOSTS:
            neutral = 0.0
            is_home = 1.0

        row = {
            "rating_diff": focal_state["rating"] - opp_state["rating"],
            "focal_gf_ema": focal_state["gf_ema"],
            "focal_ga_ema": focal_state["ga_ema"],
            "opp_gf_ema": opp_state["gf_ema"],
            "opp_ga_ema": opp_state["ga_ema"],
            "rest_days_diff": 0.0,
            "neutral": neutral,
            "is_home": is_home,
            "competitive": 1.0,
            "world_cup": 1.0,
            "qualifier": 0.0,
        }
        if self.squad_cols:
            row.update(squad_feature_row(focal, opponent, self.squad_lookup, self.squad_cols))
        return row

    def precompute_matchups(self, teams: Sequence[str], stages: Sequence[str] = ("group", "knockout")) -> None:
        """Batch-cache expected goals for a fixed tournament field.

        Scikit-learn pipelines are much faster when predicting thousands of rows
        at once than when called once per simulated fixture. The World Cup field
        is fixed, so precomputing all ordered pair lambdas makes Monte Carlo
        simulation dramatically faster without changing model outputs.
        """
        teams = list(dict.fromkeys(teams))
        for stage in stages:
            focal_keys: list[Tuple[str, str, str]] = []
            rows: list[Dict[str, float]] = []
            for focal in teams:
                for opponent in teams:
                    if focal == opponent:
                        continue
                    focal_keys.append((focal, opponent, stage))
                    rows.append(self._feature_row(focal, opponent, stage=stage))
            if not rows:
                continue
            X = pd.DataFrame(rows).reindex(columns=self.features, fill_value=0.0)
            preds = np.clip(self.pipeline.predict(X), 0.05, 5.00)
            focal_lambda = {key: float(pred) for key, pred in zip(focal_keys, preds)}
            for team_a in teams:
                for team_b in teams:
                    if team_a == team_b:
                        continue
                    lambda_a = focal_lambda[(team_a, team_b, stage)]
                    lambda_b = focal_lambda[(team_b, team_a, stage)]
                    self._eg_cache[(team_a, team_b, stage)] = (lambda_a, lambda_b)

    def expected_goals(self, team_a: str, team_b: str, stage: str = "group") -> Tuple[float, float]:
        cache_key = (team_a, team_b, stage)
        cached = self._eg_cache.get(cache_key)
        if cached is not None:
            return cached

        rows = pd.DataFrame([
            self._feature_row(team_a, team_b, stage=stage),
            self._feature_row(team_b, team_a, stage=stage),
        ])
        rows = rows.reindex(columns=self.features, fill_value=0.0)
        preds = self.pipeline.predict(rows)
        lambda_a = float(np.clip(preds[0], 0.05, 5.00))
        lambda_b = float(np.clip(preds[1], 0.05, 5.00))
        self._eg_cache[cache_key] = (lambda_a, lambda_b)
        self._eg_cache[(team_b, team_a, stage)] = (lambda_b, lambda_a)
        return lambda_a, lambda_b


def load_match_model(model_dir: Optional[Path], ratings: Mapping[str, float]) -> RatingPoissonModel:
    if model_dir is None:
        return RatingPoissonModel(ratings)
    model_dir = Path(model_dir)
    candidates = [
        model_dir / "score_ensemble.joblib",
        model_dir / "best_score_model.joblib",
        model_dir / "goals_for_poisson.joblib",
    ]
    if not any(path.exists() for path in candidates):
        raise FileNotFoundError(
            "Could not find a trained model artifact. Expected one of: "
            + ", ".join(str(path) for path in candidates)
        )
    return TrainedPoissonModel(model_dir=model_dir, fallback_ratings=ratings)
