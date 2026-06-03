from __future__ import annotations

"""Stateful transition-probability World Cup simulator.

This is an additive replacement for the older script-style simulator. It keeps
Monte Carlo as the probability propagation method, but makes the Markov-style
state transitions explicit:

    TournamentState + MatchTransition + RNG -> TournamentState

The engine still samples scorelines for group matches because group tables need
points, goals for and goal difference. Knockout rounds use explicit advance
probabilities from the match transition object.
"""

import argparse
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from match_models import MatchResult, RatingPoissonModel, load_match_model
from simulate_worldcup2026 import (
    GROUPS_2026,
    GROUP_FIXTURE_PATTERN,
    THIRD_PLACE_SLOTS,
    THIRD_SLOT_ORDER,
    build_default_ratings,
)
from transition_probabilities import MatchContext, MatchTransition, predict_transition


STAGE_ORDER = ["Group", "R32", "R16", "QF", "SF", "Final", "Champion"]


@dataclass
class GroupTableRow:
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
    fair_play_points: float = 0.0

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    def sort_key(self, rng_tiebreaker: float = 0.0) -> tuple[float, ...]:
        # FIFA rules use further head-to-head and fair-play steps after these.
        # We include fair_play_points and a random fallback instead of rating as
        # default tie-breakers so tied teams are not quietly biased toward higher
        # model ratings. If you have card/fair-play data, populate fair_play_points.
        return (
            float(self.points),
            float(self.gd),
            float(self.gf),
            -float(self.fair_play_points),
            float(rng_tiebreaker),
        )

    def as_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["gd"] = self.gd
        return out


@dataclass
class TournamentState:
    stage_reached: Dict[str, str]
    group_tables: Dict[str, List[GroupTableRow]] = field(default_factory=dict)
    position_team: Dict[str, str] = field(default_factory=dict)
    third_slot_groups: Dict[int, str] = field(default_factory=dict)
    bracket_winners: Dict[int, str] = field(default_factory=dict)
    match_log: List[Dict[str, object]] = field(default_factory=list)

    @classmethod
    def initial(cls, groups: Mapping[str, Sequence[str]]) -> "TournamentState":
        return cls(stage_reached={team: "Group" for teams in groups.values() for team in teams})

    def mark_reached(self, team: str, stage: str) -> None:
        if STAGE_ORDER.index(stage) > STAGE_ORDER.index(self.stage_reached.get(team, "Group")):
            self.stage_reached[team] = stage


def _scoreline_arrays(transition: MatchTransition) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    goals_a: list[int] = []
    goals_b: list[int] = []
    probs: list[float] = []
    for score, prob in transition.scoreline_probs.items():
        try:
            a, b = score.split("-", 1)
            goals_a.append(int(a))
            goals_b.append(int(b))
            probs.append(float(prob))
        except Exception:
            continue
    if not probs:
        # Should not happen for current models, but keep simulation robust.
        return np.array([0]), np.array([0]), np.array([1.0])
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    return np.asarray(goals_a, dtype=int), np.asarray(goals_b, dtype=int), p


def sample_group_score(transition: MatchTransition, rng: np.random.Generator) -> MatchResult:
    goals_a, goals_b, p = _scoreline_arrays(transition)
    idx = int(rng.choice(np.arange(len(p)), p=p))
    return MatchResult(transition.team_a, transition.team_b, int(goals_a[idx]), int(goals_b[idx]))


def apply_group_result(table: Dict[str, GroupTableRow], result: MatchResult) -> None:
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


def rank_group_rows(rows: Iterable[GroupTableRow], rng: np.random.Generator) -> List[GroupTableRow]:
    # Random fallback only matters after all modeled tie-break fields are equal.
    jitter = {row.team: float(rng.random()) for row in rows}
    return sorted(rows, key=lambda row: row.sort_key(jitter[row.team]), reverse=True)


def play_group(group: str, teams: Sequence[str], model: RatingPoissonModel, rng: np.random.Generator, state: TournamentState) -> List[GroupTableRow]:
    table = {team: GroupTableRow(group=group, team=team, seed_rating=model.rating(team)) for team in teams}
    for fixture_idx, (i, j) in enumerate(GROUP_FIXTURE_PATTERN, start=1):
        team_a, team_b = teams[i], teams[j]
        context = MatchContext(stage="group", round_name="Group", match_no=fixture_idx)
        transition = predict_transition(model, team_a, team_b, context)
        result = sample_group_score(transition, rng)
        apply_group_result(table, result)
        state.match_log.append(
            {
                "stage": "group",
                "group": group,
                "fixture_index": fixture_idx,
                "team_a": team_a,
                "team_b": team_b,
                "goals_a_90": result.goals_a,
                "goals_b_90": result.goals_b,
                "result_90": "team_a" if result.goals_a > result.goals_b else "team_b" if result.goals_b > result.goals_a else "draw",
                **transition.log_fields(),
            }
        )
    return rank_group_rows(table.values(), rng)


def rank_third_place_rows(thirds: Iterable[GroupTableRow], rng: np.random.Generator) -> List[GroupTableRow]:
    return rank_group_rows(thirds, rng)


def _normalize_group_key(groups: Sequence[str]) -> str:
    return "".join(sorted(str(g).strip().upper() for g in groups if str(g).strip()))


def load_third_place_allocation(path: Path | None) -> Dict[str, Dict[int, str]]:
    """Load optional official third-place allocation table.

    Expected CSV columns:
        qualified_third_groups,match_74,match_77,match_79,match_80,match_81,match_82,match_85,match_87

    qualified_third_groups can be written as ABCDEFGH, A-B-C-D-E-F-G-H,
    or any punctuation-separated variant. Values in match_* columns are group
    letters assigned to the corresponding R32 third-place slot.
    """
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Third-place allocation CSV not found: {path}")
    df = pd.read_csv(path)
    key_col = "qualified_third_groups"
    if key_col not in df.columns:
        raise ValueError("Third-place allocation CSV must contain qualified_third_groups.")
    out: Dict[str, Dict[int, str]] = {}
    for _, row in df.iterrows():
        raw_key = str(row[key_col])
        key = _normalize_group_key([ch for ch in raw_key if ch.isalpha()])
        mapping: Dict[int, str] = {}
        for match_no in THIRD_SLOT_ORDER:
            col = f"match_{match_no}"
            if col not in df.columns:
                raise ValueError(f"Third-place allocation CSV missing column {col}.")
            val = str(row[col]).strip().upper()
            if len(val) != 1 or not val.isalpha():
                raise ValueError(f"Invalid value {val!r} in {col}; expected a group letter.")
            mapping[int(match_no)] = val
        out[key] = mapping
    return out


def assign_third_place_slots(qualified_groups: Sequence[str], allocation_table: Mapping[str, Mapping[int, str]] | None = None) -> Dict[int, str]:
    """Assign third-place groups to R32 slots.

    If an official allocation table is supplied and contains the qualified group
    combination, use it. Otherwise fall back to the deterministic valid matching
    from the original simulator.
    """
    key = _normalize_group_key(qualified_groups)
    if allocation_table and key in allocation_table:
        mapping = {int(k): str(v).upper() for k, v in allocation_table[key].items()}
        _validate_third_place_assignment(qualified_groups, mapping)
        return mapping
    return deterministic_valid_third_place_assignment(qualified_groups)


def _validate_third_place_assignment(qualified_groups: Sequence[str], mapping: Mapping[int, str]) -> None:
    expected = set(str(g).upper() for g in qualified_groups)
    assigned = set(str(g).upper() for g in mapping.values())
    if assigned != expected:
        raise ValueError(f"Third-place allocation assigns groups {sorted(assigned)} but qualified groups are {sorted(expected)}")
    for match_no, group in mapping.items():
        if match_no not in THIRD_PLACE_SLOTS:
            raise ValueError(f"Unknown third-place match slot {match_no}")
        eligible = {g.upper() for g in THIRD_PLACE_SLOTS[match_no][1]}
        if str(group).upper() not in eligible:
            raise ValueError(f"Group {group} is not eligible for match {match_no}; eligible groups are {sorted(eligible)}")


def deterministic_valid_third_place_assignment(qualified_groups: Sequence[str]) -> Dict[int, str]:
    remaining = set(str(g).upper() for g in qualified_groups)
    if len(remaining) != 8:
        raise ValueError("Exactly eight third-place groups must be provided.")
    slots = sorted(THIRD_SLOT_ORDER, key=lambda m: (len(set(THIRD_PLACE_SLOTS[m][1]) & remaining), m))

    def backtrack(idx: int, left: set[str], out: Dict[int, str]) -> Optional[Dict[int, str]]:
        if idx == len(slots):
            return dict(out)
        match_no = slots[idx]
        eligible = [g for g in THIRD_PLACE_SLOTS[match_no][1] if g in left]
        for group in sorted(eligible):
            out[match_no] = group
            solved = backtrack(idx + 1, left - {group}, out)
            if solved is not None:
                return solved
            out.pop(match_no, None)
        return None

    solved = backtrack(0, remaining, {})
    if solved is None:
        raise RuntimeError(f"No valid third-place assignment for groups {sorted(qualified_groups)}")
    return solved


def play_knockout_transition(
    match_no: int,
    round_name: str,
    team_a: str,
    team_b: str,
    model: RatingPoissonModel,
    rng: np.random.Generator,
    state: TournamentState,
) -> str:
    context = MatchContext(stage="knockout", round_name=round_name, match_no=match_no)
    transition = predict_transition(model, team_a, team_b, context)
    p_a = float(np.clip(transition.p_team_a_advances, 0.0, 1.0))
    winner = team_a if rng.random() < p_a else team_b
    state.match_log.append(
        {
            "stage": "knockout",
            "round": round_name,
            "match_no": match_no,
            "team_a": team_a,
            "team_b": team_b,
            "winner": winner,
            "transition_draw": p_a,
            **transition.log_fields(),
        }
    )
    return winner


def simulate_one_transition_tournament(
    model: RatingPoissonModel,
    rng: np.random.Generator,
    third_place_allocation: Mapping[str, Mapping[int, str]] | None = None,
) -> Dict[str, object]:
    state = TournamentState.initial(GROUPS_2026)
    third_rows: List[GroupTableRow] = []

    for group, teams in GROUPS_2026.items():
        ranking = play_group(group, teams, model, rng, state)
        state.group_tables[group] = ranking
        for pos, row in enumerate(ranking, start=1):
            state.position_team[f"{group}{pos}"] = row.team
            if pos <= 2:
                state.mark_reached(row.team, "R32")
        third_rows.append(ranking[2])

    qualified_thirds = rank_third_place_rows(third_rows, rng)[:8]
    qualified_third_groups = [row.group for row in qualified_thirds]
    third_by_group = {row.group: row.team for row in qualified_thirds}
    for row in qualified_thirds:
        state.mark_reached(row.team, "R32")

    state.third_slot_groups = assign_third_place_slots(qualified_third_groups, third_place_allocation)
    third_slot_teams = {match_no: third_by_group[group] for match_no, group in state.third_slot_groups.items()}
    w = state.bracket_winners
    pos = state.position_team

    # Round of 32
    w[73] = play_knockout_transition(73, "R32", pos["A2"], pos["B2"], model, rng, state)
    w[74] = play_knockout_transition(74, "R32", pos["E1"], third_slot_teams[74], model, rng, state)
    w[75] = play_knockout_transition(75, "R32", pos["F1"], pos["C2"], model, rng, state)
    w[76] = play_knockout_transition(76, "R32", pos["C1"], pos["F2"], model, rng, state)
    w[77] = play_knockout_transition(77, "R32", pos["I1"], third_slot_teams[77], model, rng, state)
    w[78] = play_knockout_transition(78, "R32", pos["E2"], pos["I2"], model, rng, state)
    w[79] = play_knockout_transition(79, "R32", pos["A1"], third_slot_teams[79], model, rng, state)
    w[80] = play_knockout_transition(80, "R32", pos["L1"], third_slot_teams[80], model, rng, state)
    w[81] = play_knockout_transition(81, "R32", pos["D1"], third_slot_teams[81], model, rng, state)
    w[82] = play_knockout_transition(82, "R32", pos["G1"], third_slot_teams[82], model, rng, state)
    w[83] = play_knockout_transition(83, "R32", pos["K2"], pos["L2"], model, rng, state)
    w[84] = play_knockout_transition(84, "R32", pos["H1"], pos["J2"], model, rng, state)
    w[85] = play_knockout_transition(85, "R32", pos["B1"], third_slot_teams[85], model, rng, state)
    w[86] = play_knockout_transition(86, "R32", pos["J1"], pos["H2"], model, rng, state)
    w[87] = play_knockout_transition(87, "R32", pos["K1"], third_slot_teams[87], model, rng, state)
    w[88] = play_knockout_transition(88, "R32", pos["D2"], pos["G2"], model, rng, state)
    for m in range(73, 89):
        state.mark_reached(w[m], "R16")

    # Round of 16
    w[89] = play_knockout_transition(89, "R16", w[74], w[77], model, rng, state)
    w[90] = play_knockout_transition(90, "R16", w[73], w[75], model, rng, state)
    w[91] = play_knockout_transition(91, "R16", w[76], w[78], model, rng, state)
    w[92] = play_knockout_transition(92, "R16", w[79], w[80], model, rng, state)
    w[93] = play_knockout_transition(93, "R16", w[83], w[84], model, rng, state)
    w[94] = play_knockout_transition(94, "R16", w[81], w[82], model, rng, state)
    w[95] = play_knockout_transition(95, "R16", w[86], w[88], model, rng, state)
    w[96] = play_knockout_transition(96, "R16", w[85], w[87], model, rng, state)
    for m in range(89, 97):
        state.mark_reached(w[m], "QF")

    # Quarter-finals
    w[97] = play_knockout_transition(97, "QF", w[89], w[90], model, rng, state)
    w[98] = play_knockout_transition(98, "QF", w[93], w[94], model, rng, state)
    w[99] = play_knockout_transition(99, "QF", w[91], w[92], model, rng, state)
    w[100] = play_knockout_transition(100, "QF", w[95], w[96], model, rng, state)
    for m in range(97, 101):
        state.mark_reached(w[m], "SF")

    # Semi-finals
    w[101] = play_knockout_transition(101, "SF", w[97], w[98], model, rng, state)
    w[102] = play_knockout_transition(102, "SF", w[99], w[100], model, rng, state)
    state.mark_reached(w[101], "Final")
    state.mark_reached(w[102], "Final")

    # Final
    w[104] = play_knockout_transition(104, "Final", w[101], w[102], model, rng, state)
    state.mark_reached(w[104], "Champion")

    return {
        "champion": w[104],
        "state": state,
        "stage_reached": state.stage_reached,
        "group_rankings": state.group_tables,
        "third_slot_groups": state.third_slot_groups,
        "match_log": state.match_log,
    }


def monte_carlo_standard_error(p: float, n: int) -> float:
    if n <= 0:
        return float("nan")
    return float(np.sqrt(max(0.0, p * (1.0 - p)) / n))


def add_uncertainty_columns(row: Dict[str, object], n_sims: int, prob_cols: Sequence[str]) -> None:
    for col in prob_cols:
        p = float(row[col])
        se = monte_carlo_standard_error(p, n_sims)
        row[col + "_se"] = se
        row[col + "_ci_low"] = float(np.clip(p - 1.96 * se, 0.0, 1.0))
        row[col + "_ci_high"] = float(np.clip(p + 1.96 * se, 0.0, 1.0))


def run_transition_simulations(
    n_sims: int,
    seed: int,
    ratings: Optional[Mapping[str, float]] = None,
    model_dir: Optional[Path] = None,
    third_place_allocation_csv: Optional[Path] = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    model = load_match_model(model_dir, ratings or build_default_ratings())
    teams = [team for group in GROUPS_2026.values() for team in group]
    if hasattr(model, "precompute_matchups"):
        model.precompute_matchups(teams)
    allocation = load_third_place_allocation(third_place_allocation_csv)

    counts = {team: {stage: 0 for stage in STAGE_ORDER} for team in teams}
    champions = {team: 0 for team in teams}
    for _ in range(n_sims):
        sim = simulate_one_transition_tournament(model, rng, third_place_allocation=allocation)
        champions[str(sim["champion"])] += 1
        reached = sim["stage_reached"]
        for team in teams:
            max_stage = str(reached[team])
            max_idx = STAGE_ORDER.index(max_stage)
            for stage in STAGE_ORDER[: max_idx + 1]:
                counts[team][stage] += 1

    prob_cols = ["p_reach_r32", "p_reach_r16", "p_reach_qf", "p_reach_sf", "p_reach_final", "p_champion"]
    rows: list[Dict[str, object]] = []
    for team in teams:
        group = next(g for g, members in GROUPS_2026.items() if team in members)
        row: Dict[str, object] = {
            "team": team,
            "group": group,
            "seed_rating": model.rating(team),
            "p_reach_r32": counts[team]["R32"] / n_sims,
            "p_reach_r16": counts[team]["R16"] / n_sims,
            "p_reach_qf": counts[team]["QF"] / n_sims,
            "p_reach_sf": counts[team]["SF"] / n_sims,
            "p_reach_final": counts[team]["Final"] / n_sims,
            "p_champion": champions[team] / n_sims,
            "n_sims": n_sims,
        }
        add_uncertainty_columns(row, n_sims, prob_cols)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)


def write_match_log_example(model_dir: Optional[Path], seed: int, out_path: Path, third_place_allocation_csv: Optional[Path] = None) -> None:
    rng = np.random.default_rng(seed)
    model = load_match_model(model_dir, build_default_ratings())
    teams = [team for group in GROUPS_2026.values() for team in group]
    if hasattr(model, "precompute_matchups"):
        model.precompute_matchups(teams)
    allocation = load_third_place_allocation(third_place_allocation_csv)
    sim = simulate_one_transition_tournament(model, rng, third_place_allocation=allocation)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sim["match_log"]).to_csv(out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transition-probability Monte Carlo simulator for the 2026 FIFA World Cup.")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/worldcup2026_transition_predictions.csv"))
    parser.add_argument("--third-place-allocation", type=Path, default=None, help="Optional CSV containing the official third-place allocation lookup table.")
    parser.add_argument("--example-match-log", type=Path, default=None, help="Optional path to save one simulated tournament's transition log.")
    args = parser.parse_args()

    summary = run_transition_simulations(
        n_sims=args.sims,
        seed=args.seed,
        model_dir=args.model_dir,
        third_place_allocation_csv=args.third_place_allocation,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(summary.head(20).to_string(index=False))
    print(f"\nSaved transition predictions to {args.out}")
    if args.example_match_log:
        write_match_log_example(args.model_dir, args.seed, args.example_match_log, args.third_place_allocation)
        print(f"Saved example transition match log to {args.example_match_log}")


if __name__ == "__main__":
    main()
