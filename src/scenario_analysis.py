from __future__ import annotations

"""Counterfactual and conditional scenario analysis for the 2026 simulator."""

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from match_models import MatchResult, RatingPoissonModel, load_match_model
from simulate_worldcup2026 import GROUPS_2026, STAGE_ORDER, build_default_ratings, simulate_one_tournament


class AdjustedTeamModel:
    """Wrap a match model and apply attack/defense multipliers to named teams."""

    def __init__(self, base: RatingPoissonModel, attack_adjustments: Mapping[str, float] | None = None, defense_adjustments: Mapping[str, float] | None = None, max_goals: int = 8) -> None:
        self.base = base
        self.attack_adjustments = dict(attack_adjustments or {})
        self.defense_adjustments = dict(defense_adjustments or {})
        self.max_goals = max_goals

    def rating(self, team: str) -> float:
        return self.base.rating(team)

    def expected_goals(self, team_a: str, team_b: str, stage: str = "group") -> tuple[float, float]:
        la, lb = self.base.expected_goals(team_a, team_b, stage=stage)
        la *= float(self.attack_adjustments.get(team_a, 1.0))
        lb *= float(self.attack_adjustments.get(team_b, 1.0))
        # A defense adjustment greater than 1 means the defense is worse and the
        # opponent's expected goals rise. Less than 1 means the defense improves.
        la *= float(self.defense_adjustments.get(team_b, 1.0))
        lb *= float(self.defense_adjustments.get(team_a, 1.0))
        return float(np.clip(la, 0.03, 6.0)), float(np.clip(lb, 0.03, 6.0))

    def _poisson_probs(self, lam: float) -> np.ndarray:
        probs = np.array([math.exp(-lam) * lam**k / math.factorial(k) for k in range(self.max_goals + 1)], dtype=float)
        probs[-1] += max(0.0, 1.0 - probs.sum())
        return probs / probs.sum()

    def sample_score(self, team_a: str, team_b: str, rng: np.random.Generator, stage: str = "group") -> MatchResult:
        la, lb = self.expected_goals(team_a, team_b, stage=stage)
        pa = self._poisson_probs(la)
        pb = self._poisson_probs(lb)
        return MatchResult(team_a, team_b, int(rng.choice(np.arange(self.max_goals + 1), p=pa)), int(rng.choice(np.arange(self.max_goals + 1), p=pb)))

    def knockout_winner(self, team_a: str, team_b: str, rng: np.random.Generator) -> tuple[str, MatchResult]:
        result = self.sample_score(team_a, team_b, rng, stage="knockout")
        if result.winner_90 is not None:
            return result.winner_90, result
        p_a = 1.0 / (1.0 + math.exp(-(self.rating(team_a) - self.rating(team_b)) / 420.0))
        return (team_a if rng.random() < p_a else team_b), result

    def precompute_matchups(self, teams: Sequence[str]) -> None:
        # The wrapped model may precompute, but our adjustments are applied after
        # that cache. It is safe to let the base precompute once.
        if hasattr(self.base, "precompute_matchups"):
            self.base.precompute_matchups(teams)


def team_group(team: str) -> str:
    for group, teams in GROUPS_2026.items():
        if team in teams:
            return group
    raise ValueError(f"Unknown 2026 team: {team}")


def condition_matches(sim: dict[str, object], args: argparse.Namespace) -> bool:
    team = args.team
    if args.condition_group_winner:
        group = team_group(team)
        ranking = sim["group_rankings"][group]
        return ranking[0].team == team
    if args.condition_group_runner_up:
        group = team_group(team)
        ranking = sim["group_rankings"][group]
        return ranking[1].team == team
    if args.condition_reaches_stage:
        reached = sim["stage_reached"][team]
        return STAGE_ORDER.index(reached) >= STAGE_ORDER.index(args.condition_reaches_stage)
    if args.condition_match_winner:
        a, b, winner = parse_match_condition(args.condition_match_winner)
        for row in sim.get("match_log", []):
            pair = {str(row["team_a"]), str(row["team_b"])}
            if pair == {a, b}:
                return str(row["winner"]) == winner
        return False
    return True


def parse_match_condition(text: str) -> tuple[str, str, str]:
    # Format: "Spain vs Brazil -> Spain"
    if "->" not in text or " vs " not in text:
        raise ValueError("Match condition must look like: 'Spain vs Brazil -> Spain'")
    pair, winner = text.split("->", 1)
    a, b = pair.split(" vs ", 1)
    return a.strip(), b.strip(), winner.strip()


def run_scenario(args: argparse.Namespace) -> pd.DataFrame:
    base = load_match_model(Path(args.model_dir) if args.model_dir else None, build_default_ratings())
    teams = [team for group in GROUPS_2026.values() for team in group]
    attack_adjustments: dict[str, float] = {}
    defense_adjustments: dict[str, float] = {}
    if args.team and args.attack_penalty:
        attack_adjustments[args.team] = max(0.05, 1.0 - float(args.attack_penalty))
    if args.team and args.defense_penalty:
        defense_adjustments[args.team] = max(0.05, 1.0 + float(args.defense_penalty))
    model = AdjustedTeamModel(base, attack_adjustments=attack_adjustments, defense_adjustments=defense_adjustments)
    model.precompute_matchups(teams)

    rng = np.random.default_rng(args.seed)
    counts = {team: {stage: 0 for stage in STAGE_ORDER} for team in teams}
    champions = {team: 0 for team in teams}
    accepted = 0
    attempted = 0
    max_attempts = max(args.sims, args.max_attempts)
    while accepted < args.sims and attempted < max_attempts:
        attempted += 1
        sim = simulate_one_tournament(model, rng)
        if not condition_matches(sim, args):
            continue
        accepted += 1
        champions[str(sim["champion"])] += 1
        reached = sim["stage_reached"]
        for team in teams:
            max_stage = reached[team]
            max_idx = STAGE_ORDER.index(max_stage)
            for stage in STAGE_ORDER[: max_idx + 1]:
                counts[team][stage] += 1

    if accepted == 0:
        raise RuntimeError("No simulations satisfied the scenario. Increase --max-attempts or relax the condition.")

    rows = []
    for team in teams:
        group = team_group(team)
        rows.append({
            "team": team,
            "group": group,
            "accepted_sims": accepted,
            "attempted_sims": attempted,
            "scenario_acceptance_rate": accepted / attempted,
            "p_reach_r32": counts[team]["R32"] / accepted,
            "p_reach_r16": counts[team]["R16"] / accepted,
            "p_reach_qf": counts[team]["QF"] / accepted,
            "p_reach_sf": counts[team]["SF"] / accepted,
            "p_reach_final": counts[team]["Final"] / accepted,
            "p_champion": champions[team] / accepted,
        })
    return pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2026 World Cup counterfactual or conditional scenarios.")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--sims", type=int, default=20000, help="Accepted scenario simulations to collect.")
    parser.add_argument("--max-attempts", type=int, default=250000, help="Maximum total simulations for conditional scenarios.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("outputs/scenario_predictions.csv"))
    parser.add_argument("--team", type=str, default=None, help="Team used by team-specific conditions or penalties.")
    parser.add_argument("--attack-penalty", type=float, default=0.0, help="Reduce the selected team's attack lambda by this fraction, e.g. 0.15.")
    parser.add_argument("--defense-penalty", type=float, default=0.0, help="Increase opponents' expected goals against selected team by this fraction.")
    parser.add_argument("--condition-group-winner", action="store_true", help="Condition on --team winning its group.")
    parser.add_argument("--condition-group-runner-up", action="store_true", help="Condition on --team finishing second in its group.")
    parser.add_argument("--condition-reaches-stage", choices=STAGE_ORDER, default=None, help="Condition on --team reaching at least this stage.")
    parser.add_argument("--condition-match-winner", default=None, help="Condition on a match winner, e.g. 'Spain vs Brazil -> Spain'.")
    args = parser.parse_args()

    needs_team = args.condition_group_winner or args.condition_group_runner_up or args.condition_reaches_stage or args.attack_penalty or args.defense_penalty
    if needs_team and not args.team:
        raise ValueError("This scenario requires --team.")

    summary = run_scenario(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(summary.head(20).to_string(index=False))
    print(f"\nSaved scenario output to {args.out}")


if __name__ == "__main__":
    main()
