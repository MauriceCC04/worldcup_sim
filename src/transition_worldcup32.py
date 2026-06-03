from __future__ import annotations

"""Fixture-order-aware 32-team transition engine with Monte Carlo intervals."""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from match_models import MatchResult, RatingPoissonModel, load_match_model
from prediction_api import poisson_scoreline_matrix
from transition_probabilities import MatchContext, MatchTransition, predict_transition

DEFAULT_GROUP_FIXTURE_PATTERN_32 = list(combinations(range(4), 2))
STAGE_ORDER_32 = ["Group", "R16", "QF", "SF", "Final", "Champion"]
PROBABILITY_COLUMNS_32 = ["p_reach_r16", "p_reach_qf", "p_reach_sf", "p_reach_final", "p_champion"]
GroupFixtures = Mapping[str, Sequence[Tuple[str, str]]]


@dataclass
class GroupTableRow32:
    group: str
    team: str
    played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    gf: int = 0
    ga: int = 0
    points: int = 0
    seed_rating: float = 1500.0

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    def sort_key(self, random_tiebreak: float = 0.0) -> tuple[float, ...]:
        return (float(self.points), float(self.gd), float(self.gf), float(random_tiebreak))


@dataclass
class TournamentState32:
    stage_reached: Dict[str, str]
    group_tables: Dict[str, List[GroupTableRow32]] = field(default_factory=dict)
    position_team: Dict[str, str] = field(default_factory=dict)
    bracket_winners: Dict[str, str] = field(default_factory=dict)
    match_log: List[Dict[str, object]] = field(default_factory=list)

    @classmethod
    def initial(cls, groups: Mapping[str, Sequence[str]]) -> "TournamentState32":
        return cls(stage_reached={team: "Group" for teams in groups.values() for team in teams})

    def mark_reached(self, team: str, stage: str) -> None:
        if STAGE_ORDER_32.index(stage) > STAGE_ORDER_32.index(self.stage_reached.get(team, "Group")):
            self.stage_reached[team] = stage


def sample_group_score(transition: MatchTransition, rng: np.random.Generator, max_goals: int = 8) -> MatchResult:
    mat = poisson_scoreline_matrix(transition.expected_goals_a, transition.expected_goals_b, max_goals=max_goals)
    flat = mat.reshape(-1)
    idx = int(rng.choice(np.arange(flat.size), p=flat / flat.sum()))
    goals_a, goals_b = np.unravel_index(idx, mat.shape)
    return MatchResult(transition.team_a, transition.team_b, int(goals_a), int(goals_b))


def apply_group_result(table: Dict[str, GroupTableRow32], result: MatchResult) -> None:
    a = table[result.team_a]
    b = table[result.team_b]
    a.played += 1
    b.played += 1
    a.gf += result.goals_a
    a.ga += result.goals_b
    b.gf += result.goals_b
    b.ga += result.goals_a
    if result.goals_a > result.goals_b:
        a.wins += 1
        b.losses += 1
        a.points += 3
    elif result.goals_b > result.goals_a:
        b.wins += 1
        a.losses += 1
        b.points += 3
    else:
        a.draws += 1
        b.draws += 1
        a.points += 1
        b.points += 1


def rank_group_rows(rows: Iterable[GroupTableRow32], rng: np.random.Generator) -> List[GroupTableRow32]:
    jitter = {row.team: float(rng.random()) for row in rows}
    return sorted(rows, key=lambda row: row.sort_key(jitter[row.team]), reverse=True)


def default_group_fixtures(group: str, teams: Sequence[str]) -> list[tuple[str, str]]:
    return [(teams[i], teams[j]) for i, j in DEFAULT_GROUP_FIXTURE_PATTERN_32]


def validate_group_fixtures(group: str, teams: Sequence[str], fixtures: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    team_set = set(teams)
    if len(fixtures) != 6:
        raise ValueError(f"Group {group} must have exactly 6 fixtures, got {len(fixtures)}.")
    seen: set[frozenset[str]] = set()
    out: list[tuple[str, str]] = []
    for a, b in fixtures:
        if a not in team_set or b not in team_set:
            raise ValueError(f"Fixture {a} vs {b} is not valid for group {group}: {teams}")
        key = frozenset([a, b])
        if key in seen:
            raise ValueError(f"Duplicate fixture in group {group}: {a} vs {b}")
        seen.add(key)
        out.append((a, b))
    expected = {frozenset([a, b]) for a, b in combinations(teams, 2)}
    if seen != expected:
        missing = expected - seen
        raise ValueError(f"Group {group} fixtures do not cover every pairing. Missing: {missing}")
    return out


def play_group(group: str, teams: Sequence[str], model: RatingPoissonModel, rng: np.random.Generator, state: TournamentState32, fixtures: Sequence[tuple[str, str]] | None = None) -> List[GroupTableRow32]:
    table = {team: GroupTableRow32(group=group, team=team, seed_rating=model.rating(team)) for team in teams}
    fixture_list = validate_group_fixtures(group, teams, fixtures or default_group_fixtures(group, teams))
    for fixture_idx, (team_a, team_b) in enumerate(fixture_list, start=1):
        transition = predict_transition(model, team_a, team_b, MatchContext(stage="group", round_name="Group", match_no=fixture_idx))
        result = sample_group_score(transition, rng)
        apply_group_result(table, result)
        state.match_log.append({
            "stage": "group",
            "group": group,
            "fixture_index": fixture_idx,
            "team_a": team_a,
            "team_b": team_b,
            "goals_a_90": result.goals_a,
            "goals_b_90": result.goals_b,
            "result_90": "team_a" if result.goals_a > result.goals_b else "team_b" if result.goals_b > result.goals_a else "draw",
            **transition.log_fields(),
        })
    return rank_group_rows(table.values(), rng)


def play_knockout(match_key: str, round_name: str, team_a: str, team_b: str, model: RatingPoissonModel, rng: np.random.Generator, state: TournamentState32) -> str:
    transition = predict_transition(model, team_a, team_b, MatchContext(stage="knockout", round_name=round_name))
    p_a = float(np.clip(transition.p_team_a_advances, 0.0, 1.0))
    random_uniform = float(rng.random())
    winner = team_a if random_uniform < p_a else team_b
    state.match_log.append({
        "stage": "knockout",
        "round": round_name,
        "match_key": match_key,
        "team_a": team_a,
        "team_b": team_b,
        "winner": winner,
        "advancement_threshold": p_a,
        "random_uniform": random_uniform,
        "transition_draw": random_uniform,
        **transition.log_fields(),
    })
    return winner


def simulate_one_worldcup32(groups: Mapping[str, Sequence[str]], model: RatingPoissonModel, rng: np.random.Generator, group_fixtures: GroupFixtures | None = None) -> Dict[str, object]:
    state = TournamentState32.initial(groups)
    for group, teams in groups.items():
        fixtures = group_fixtures.get(group) if group_fixtures else None
        ranking = play_group(group, teams, model, rng, state, fixtures=fixtures)
        state.group_tables[group] = ranking
        for pos, row in enumerate(ranking, start=1):
            state.position_team[f"{group}{pos}"] = row.team
            if pos <= 2:
                state.mark_reached(row.team, "R16")

    p = state.position_team
    w = state.bracket_winners
    w["R16_1"] = play_knockout("R16_1", "R16", p["A1"], p["B2"], model, rng, state)
    w["R16_2"] = play_knockout("R16_2", "R16", p["C1"], p["D2"], model, rng, state)
    w["R16_3"] = play_knockout("R16_3", "R16", p["E1"], p["F2"], model, rng, state)
    w["R16_4"] = play_knockout("R16_4", "R16", p["G1"], p["H2"], model, rng, state)
    w["R16_5"] = play_knockout("R16_5", "R16", p["B1"], p["A2"], model, rng, state)
    w["R16_6"] = play_knockout("R16_6", "R16", p["D1"], p["C2"], model, rng, state)
    w["R16_7"] = play_knockout("R16_7", "R16", p["F1"], p["E2"], model, rng, state)
    w["R16_8"] = play_knockout("R16_8", "R16", p["H1"], p["G2"], model, rng, state)
    for key in [f"R16_{i}" for i in range(1, 9)]:
        state.mark_reached(w[key], "QF")

    w["QF_1"] = play_knockout("QF_1", "QF", w["R16_1"], w["R16_2"], model, rng, state)
    w["QF_2"] = play_knockout("QF_2", "QF", w["R16_3"], w["R16_4"], model, rng, state)
    w["QF_3"] = play_knockout("QF_3", "QF", w["R16_5"], w["R16_6"], model, rng, state)
    w["QF_4"] = play_knockout("QF_4", "QF", w["R16_7"], w["R16_8"], model, rng, state)
    for key in [f"QF_{i}" for i in range(1, 5)]:
        state.mark_reached(w[key], "SF")

    w["SF_1"] = play_knockout("SF_1", "SF", w["QF_1"], w["QF_2"], model, rng, state)
    w["SF_2"] = play_knockout("SF_2", "SF", w["QF_3"], w["QF_4"], model, rng, state)
    state.mark_reached(w["SF_1"], "Final")
    state.mark_reached(w["SF_2"], "Final")
    w["Final"] = play_knockout("Final", "Final", w["SF_1"], w["SF_2"], model, rng, state)
    state.mark_reached(w["Final"], "Champion")
    return {"champion": w["Final"], "state": state, "stage_reached": state.stage_reached, "group_rankings": state.group_tables, "match_log": state.match_log}


def add_interval_columns(row: dict[str, object], sims: int) -> None:
    for col in PROBABILITY_COLUMNS_32:
        p = float(row[col])
        se = float(np.sqrt(max(0.0, p * (1.0 - p)) / sims)) if sims > 0 else float("nan")
        row[col + "_se"] = se
        row[col + "_ci_low"] = float(np.clip(p - 1.96 * se, 0.0, 1.0))
        row[col + "_ci_high"] = float(np.clip(p + 1.96 * se, 0.0, 1.0))


def run_worldcup32_transition_simulations(groups: Mapping[str, Sequence[str]], model_dir, sims: int, seed: int, ratings: Mapping[str, float] | None = None, group_fixtures: GroupFixtures | None = None) -> pd.DataFrame:
    teams = [team for members in groups.values() for team in members]
    base_ratings = ratings or {team: 1500.0 for team in teams}
    model = load_match_model(model_dir, base_ratings)
    if hasattr(model, "precompute_matchups"):
        model.precompute_matchups(teams)
    rng = np.random.default_rng(seed)
    counts = {team: {stage: 0 for stage in STAGE_ORDER_32} for team in teams}
    champions = {team: 0 for team in teams}
    for _ in range(sims):
        sim = simulate_one_worldcup32(groups, model, rng, group_fixtures=group_fixtures)
        champions[str(sim["champion"])] += 1
        reached = sim["stage_reached"]
        for team in teams:
            max_idx = STAGE_ORDER_32.index(str(reached[team]))
            for stage in STAGE_ORDER_32[: max_idx + 1]:
                counts[team][stage] += 1
    rows = []
    for team in teams:
        group = next(g for g, members in groups.items() if team in members)
        row: dict[str, object] = {
            "team": team,
            "group": group,
            "seed_rating": model.rating(team),
            "p_reach_r16": counts[team]["R16"] / sims,
            "p_reach_qf": counts[team]["QF"] / sims,
            "p_reach_sf": counts[team]["SF"] / sims,
            "p_reach_final": counts[team]["Final"] / sims,
            "p_champion": champions[team] / sims,
            "n_sims": sims,
        }
        add_interval_columns(row, sims)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)
