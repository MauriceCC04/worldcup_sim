from __future__ import annotations

"""Transition-probability API for match-level World Cup modeling.

This module makes the project vocabulary explicit: the machine-learning layer
produces transition probabilities, and tournament engines consume those
probabilities to move teams from one state to the next.

The existing match models already expose ``predict_match``. This wrapper gives
callers a stable object with both 90-minute W/D/L probabilities and knockout
advance probabilities.
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, Mapping

from prediction_api import MatchPrediction


@dataclass(frozen=True)
class MatchContext:
    """Context passed to the match model.

    stage is the only field used by the current score models, but round_name and
    match_no are included so future models can learn round-specific effects or
    write richer audit logs without changing the public API.
    """

    stage: str
    round_name: str | None = None
    match_no: int | None = None
    neutral: bool = True

    def as_model_stage(self) -> str:
        return "group" if self.stage == "group" else "knockout"


@dataclass(frozen=True)
class MatchTransition:
    """Probability distribution for one fixture transition.

    For group matches, callers normally use the 90-minute W/D/L probabilities
    plus the scoreline distribution. For knockout matches, callers should use
    p_team_a_advances and p_team_b_advances as the state-transition weights.
    """

    team_a: str
    team_b: str
    context: MatchContext
    expected_goals_a: float
    expected_goals_b: float
    p_team_a_win_90: float
    p_draw_90: float
    p_team_b_win_90: float
    p_team_a_advances: float
    p_team_b_advances: float
    scoreline_probs: Dict[str, float]

    @classmethod
    def from_prediction(cls, prediction: MatchPrediction, context: MatchContext) -> "MatchTransition":
        p_a_adv = float(prediction.p_team_a_advances_knockout)
        return cls(
            team_a=prediction.team_a,
            team_b=prediction.team_b,
            context=context,
            expected_goals_a=float(prediction.expected_goals_a),
            expected_goals_b=float(prediction.expected_goals_b),
            p_team_a_win_90=float(prediction.p_team_a_win_90),
            p_draw_90=float(prediction.p_draw_90),
            p_team_b_win_90=float(prediction.p_team_b_win_90),
            p_team_a_advances=p_a_adv,
            p_team_b_advances=float(1.0 - p_a_adv),
            scoreline_probs=dict(prediction.scoreline_probs),
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["context"] = asdict(self.context)
        return out

    def log_fields(self, prefix: str = "") -> Dict[str, float]:
        """Compact numeric fields suitable for match logs / CSV output."""
        p = prefix
        return {
            f"{p}expected_goals_a": self.expected_goals_a,
            f"{p}expected_goals_b": self.expected_goals_b,
            f"{p}p_team_a_win_90": self.p_team_a_win_90,
            f"{p}p_draw_90": self.p_draw_90,
            f"{p}p_team_b_win_90": self.p_team_b_win_90,
            f"{p}p_team_a_advances": self.p_team_a_advances,
            f"{p}p_team_b_advances": self.p_team_b_advances,
        }


def predict_transition(model: Any, team_a: str, team_b: str, context: MatchContext | Mapping[str, Any] | str) -> MatchTransition:
    """Return transition probabilities for a fixture.

    ``model`` must expose the existing ``predict_match(team_a, team_b, stage)``
    method implemented by RatingPoissonModel and TrainedPoissonModel.
    """
    if isinstance(context, MatchContext):
        ctx = context
    elif isinstance(context, str):
        ctx = MatchContext(stage=context)
    else:
        ctx = MatchContext(**dict(context))
    prediction = model.predict_match(team_a, team_b, stage=ctx.as_model_stage())
    return MatchTransition.from_prediction(prediction, context=ctx)
