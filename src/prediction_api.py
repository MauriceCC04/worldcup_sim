from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class MatchPrediction:
    team_a: str
    team_b: str
    expected_goals_a: float
    expected_goals_b: float
    p_team_a_win_90: float
    p_draw_90: float
    p_team_b_win_90: float
    p_team_a_advances_knockout: float
    scoreline_probs: Dict[str, float]


def poisson_scoreline_matrix(lambda_a: float, lambda_b: float, max_goals: int = 8) -> np.ndarray:
    probs_a = _poisson_probs(lambda_a, max_goals)
    probs_b = _poisson_probs(lambda_b, max_goals)
    mat = np.outer(probs_a, probs_b)
    return mat / mat.sum()


def summarize_scoreline_probs(team_a: str, team_b: str, lambda_a: float, lambda_b: float, rating_diff: float = 0.0, max_goals: int = 8) -> MatchPrediction:
    mat = poisson_scoreline_matrix(lambda_a, lambda_b, max_goals=max_goals)
    p_a_win = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_b_win = float(np.triu(mat, k=1).sum())
    # If level after 90, use a rating-adjusted extra-time/penalty prior.
    p_a_tiebreak = 1.0 / (1.0 + math.exp(-rating_diff / 420.0))
    p_a_advances = p_a_win + p_draw * p_a_tiebreak

    scoreline: Dict[str, float] = {}
    for ga in range(max_goals + 1):
        for gb in range(max_goals + 1):
            prob = float(mat[ga, gb])
            if prob >= 0.0025:
                scoreline[f"{ga}-{gb}"] = prob
    scoreline = dict(sorted(scoreline.items(), key=lambda kv: kv[1], reverse=True))
    return MatchPrediction(
        team_a=team_a,
        team_b=team_b,
        expected_goals_a=float(lambda_a),
        expected_goals_b=float(lambda_b),
        p_team_a_win_90=p_a_win,
        p_draw_90=p_draw,
        p_team_b_win_90=p_b_win,
        p_team_a_advances_knockout=p_a_advances,
        scoreline_probs=scoreline,
    )


def _poisson_probs(lam: float, max_goals: int) -> np.ndarray:
    probs = np.array([math.exp(-lam) * lam**k / math.factorial(k) for k in range(max_goals + 1)], dtype=float)
    probs[-1] += max(0.0, 1.0 - probs.sum())
    return probs / probs.sum()
