from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


GROUPS_2026: Dict[str, List[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

# Group-stage fixture pattern used by FIFA's 2026 schedule:
# Round 1: slot 1 v slot 2, slot 3 v slot 4
# Round 2: slot 4 v slot 2, slot 1 v slot 3
# Round 3: slot 4 v slot 1, slot 2 v slot 3
GROUP_FIXTURE_PATTERN: List[Tuple[int, int]] = [(0, 1), (2, 3), (3, 1), (0, 2), (3, 0), (1, 2)]

HOSTS = {"Mexico", "Canada", "United States"}

# Placeholder prior ranks. These are intentionally only a starting prior and can be replaced with current ratings.
# Replace with current FIFA ranking points, Elo, market values, injuries, or your trained model features.
FIFA_RANK_PRIOR: Dict[str, Optional[float]] = {
    "Spain": 1,
    "Argentina": 2,
    "France": 3,
    "England": 4,
    "Brazil": 5,
    "Portugal": 6,
    "Netherlands": 7,
    "Belgium": 8,
    "Germany": 9,
    "Croatia": 10,
    "Morocco": 11,
    "Colombia": 13,
    "United States": 14,
    "Mexico": 15,
    "Uruguay": 16,
    "Switzerland": 17,
    "Japan": 18,
    "Senegal": 19,
    "Iran": 20,
    "South Korea": 22,
    "Ecuador": 23,
    "Austria": 24,
    "Turkey": 25,
    "Australia": 26,
    "Canada": 27,
    "Czechia": 28,
    "Norway": 29,
    "Panama": 30,
    "Sweden": 32,
    "Egypt": 34,
    "Algeria": 35,
    "Scotland": 36,
    "Paraguay": 39,
    "Tunisia": 40,
    "Ivory Coast": 42,
    "Uzbekistan": 50,
    "Qatar": 51,
    "Iraq": 58,
    "DR Congo": 59,
    "Saudi Arabia": 60,
    "South Africa": 61,
    "Jordan": 66,
    "Cape Verde": 68,
    "Ghana": 72,
    "Bosnia and Herzegovina": 75,
    "Curacao": 82,
    "Haiti": 84,
    "New Zealand": 86,
}


# Prefer the versioned CSV tournament definition over source-code constants.
# The hard-coded constants above remain as readable fallback documentation, but
# production runs should be driven by data/tournaments/worldcup_2026_groups.csv.
try:
    from tournament_config import load_2026_groups_and_ranks

    GROUPS_2026, FIFA_RANK_PRIOR = load_2026_groups_and_ranks()
except Exception as exc:
    raise RuntimeError(
        "Failed to load 2026 tournament configuration from "
        "data/tournaments/worldcup_2026_groups.csv"
    ) from exc

# The eight Round-of-32 matches that use a third-place team.
# This encodes FIFA's public match schedule eligibility sets.
THIRD_PLACE_SLOTS: Dict[int, Tuple[str, Sequence[str]]] = {
    74: ("E1", ("A", "B", "C", "D", "F")),
    77: ("I1", ("C", "D", "F", "G", "H")),
    79: ("A1", ("C", "E", "F", "H", "I")),
    80: ("L1", ("E", "H", "I", "J", "K")),
    81: ("D1", ("B", "E", "F", "I", "J")),
    82: ("G1", ("A", "E", "H", "I", "J")),
    85: ("B1", ("E", "F", "G", "I", "J")),
    87: ("K1", ("D", "E", "I", "J", "L")),
}

# Official third-place allocation is a 495-row table in FIFA regulations.
# This simulator uses a deterministic valid assignment from the eligibility sets above.
# For exact official bracket studies, replace this function with the 495-row table lookup.
THIRD_SLOT_ORDER = [74, 77, 79, 80, 81, 82, 85, 87]


from match_models import MatchResult, RatingPoissonModel, load_match_model


@dataclass
class TableRow:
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

    def sort_key(self) -> Tuple[int, int, int, float]:
        # Simplified FIFA-like order: points, goal difference, goals scored, rating fallback.
        # Add head-to-head and fair-play points if you collect those data.
        return (self.points, self.gd, self.gf, self.seed_rating)


def rating_from_rank(rank: Optional[float]) -> float:
    if rank is None or pd.isna(rank):
        return 1500.0
    return float(2120.0 - 9.0 * float(rank))


def build_default_ratings() -> Dict[str, float]:
    return {team: rating_from_rank(FIFA_RANK_PRIOR.get(team)) for teams in GROUPS_2026.values() for team in teams}


def simulate_group(group: str, teams: Sequence[str], model: RatingPoissonModel, rng: np.random.Generator) -> List[TableRow]:
    table = {team: TableRow(group=group, team=team, seed_rating=model.rating(team)) for team in teams}

    for i, j in GROUP_FIXTURE_PATTERN:
        team_a, team_b = teams[i], teams[j]
        result = model.sample_score(team_a, team_b, rng, stage="group")
        a = table[team_a]
        b = table[team_b]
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

    return sorted(table.values(), key=lambda row: row.sort_key(), reverse=True)


def rank_third_place_rows(thirds: Iterable[TableRow]) -> List[TableRow]:
    return sorted(thirds, key=lambda row: row.sort_key(), reverse=True)


def assign_third_place_slots(qualified_groups: Sequence[str]) -> Dict[int, str]:
    """Assign third-place groups to the R32 slots.

    The official allocation is a 495-combination lookup table. This function finds a
    deterministic valid assignment under FIFA's published slot eligibility constraints.
    For exact official replication, replace this with a lookup keyed by the set of
    eight qualified third-place groups.
    """
    remaining = set(qualified_groups)
    if len(remaining) != 8:
        raise ValueError("Exactly eight third-place groups must be provided.")

    # Try constrained slots first to avoid dead ends. Tie-break with match number.
    slots = sorted(THIRD_SLOT_ORDER, key=lambda m: (len(set(THIRD_PLACE_SLOTS[m][1]) & remaining), m))

    def backtrack(idx: int, left: set[str], out: Dict[int, str]) -> Optional[Dict[int, str]]:
        if idx == len(slots):
            return dict(out)
        match_no = slots[idx]
        eligible = [g for g in THIRD_PLACE_SLOTS[match_no][1] if g in left]
        # Deterministic preference: choose the alphabetically earliest group that keeps a solution.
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


def play_knockout(
    match_no: int,
    team_a: str,
    team_b: str,
    model: RatingPoissonModel,
    rng: np.random.Generator,
    match_log: List[Dict[str, object]],
) -> str:
    winner, result = model.knockout_winner(team_a, team_b, rng)
    match_log.append(
        {
            "match_no": match_no,
            "team_a": team_a,
            "team_b": team_b,
            "goals_a_90": result.goals_a,
            "goals_b_90": result.goals_b,
            "winner": winner,
            "decided_after_90": result.winner_90 is not None,
        }
    )
    return winner


def simulate_one_tournament(model: RatingPoissonModel, rng: np.random.Generator) -> Dict[str, object]:
    group_rankings: Dict[str, List[TableRow]] = {}
    position_team: Dict[str, str] = {}
    stage_reached = {team: "Group" for teams in GROUPS_2026.values() for team in teams}

    third_rows: List[TableRow] = []
    for group, teams in GROUPS_2026.items():
        ranking = simulate_group(group, teams, model, rng)
        group_rankings[group] = ranking
        for pos, row in enumerate(ranking, start=1):
            position_team[f"{group}{pos}"] = row.team
            if pos <= 2:
                stage_reached[row.team] = "R32"
        third_rows.append(ranking[2])

    qualified_thirds = rank_third_place_rows(third_rows)[:8]
    qualified_third_groups = [row.group for row in qualified_thirds]
    third_by_group = {row.group: row.team for row in qualified_thirds}
    for row in qualified_thirds:
        stage_reached[row.team] = "R32"

    third_slot_groups = assign_third_place_slots(qualified_third_groups)
    third_slot_teams = {match_no: third_by_group[group] for match_no, group in third_slot_groups.items()}

    log: List[Dict[str, object]] = []
    w: Dict[int, str] = {}

    # Round of 32
    w[73] = play_knockout(73, position_team["A2"], position_team["B2"], model, rng, log)
    w[74] = play_knockout(74, position_team["E1"], third_slot_teams[74], model, rng, log)
    w[75] = play_knockout(75, position_team["F1"], position_team["C2"], model, rng, log)
    w[76] = play_knockout(76, position_team["C1"], position_team["F2"], model, rng, log)
    w[77] = play_knockout(77, position_team["I1"], third_slot_teams[77], model, rng, log)
    w[78] = play_knockout(78, position_team["E2"], position_team["I2"], model, rng, log)
    w[79] = play_knockout(79, position_team["A1"], third_slot_teams[79], model, rng, log)
    w[80] = play_knockout(80, position_team["L1"], third_slot_teams[80], model, rng, log)
    w[81] = play_knockout(81, position_team["D1"], third_slot_teams[81], model, rng, log)
    w[82] = play_knockout(82, position_team["G1"], third_slot_teams[82], model, rng, log)
    w[83] = play_knockout(83, position_team["K2"], position_team["L2"], model, rng, log)
    w[84] = play_knockout(84, position_team["H1"], position_team["J2"], model, rng, log)
    w[85] = play_knockout(85, position_team["B1"], third_slot_teams[85], model, rng, log)
    w[86] = play_knockout(86, position_team["J1"], position_team["H2"], model, rng, log)
    w[87] = play_knockout(87, position_team["K1"], third_slot_teams[87], model, rng, log)
    w[88] = play_knockout(88, position_team["D2"], position_team["G2"], model, rng, log)
    for m in range(73, 89):
        stage_reached[w[m]] = "R16"

    # Round of 16
    w[89] = play_knockout(89, w[74], w[77], model, rng, log)
    w[90] = play_knockout(90, w[73], w[75], model, rng, log)
    w[91] = play_knockout(91, w[76], w[78], model, rng, log)
    w[92] = play_knockout(92, w[79], w[80], model, rng, log)
    w[93] = play_knockout(93, w[83], w[84], model, rng, log)
    w[94] = play_knockout(94, w[81], w[82], model, rng, log)
    w[95] = play_knockout(95, w[86], w[88], model, rng, log)
    w[96] = play_knockout(96, w[85], w[87], model, rng, log)
    for m in range(89, 97):
        stage_reached[w[m]] = "QF"

    # Quarter-finals
    w[97] = play_knockout(97, w[89], w[90], model, rng, log)
    w[98] = play_knockout(98, w[93], w[94], model, rng, log)
    w[99] = play_knockout(99, w[91], w[92], model, rng, log)
    w[100] = play_knockout(100, w[95], w[96], model, rng, log)
    for m in range(97, 101):
        stage_reached[w[m]] = "SF"

    # Semi-finals
    w[101] = play_knockout(101, w[97], w[98], model, rng, log)
    w[102] = play_knockout(102, w[99], w[100], model, rng, log)
    stage_reached[w[101]] = "Final"
    stage_reached[w[102]] = "Final"

    # Final
    w[104] = play_knockout(104, w[101], w[102], model, rng, log)
    stage_reached[w[104]] = "Champion"

    return {
        "champion": w[104],
        "stage_reached": stage_reached,
        "group_rankings": group_rankings,
        "third_slot_groups": third_slot_groups,
        "match_log": log,
    }


STAGE_ORDER = ["Group", "R32", "R16", "QF", "SF", "Final", "Champion"]


def run_simulations(
    n_sims: int,
    seed: int,
    ratings: Optional[Mapping[str, float]] = None,
    model_dir: Optional[Path] = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ratings = ratings or build_default_ratings()
    model = load_match_model(model_dir, base_ratings)
    teams = [team for group in GROUPS_2026.values() for team in group]
    if hasattr(model, "precompute_matchups"):
        model.precompute_matchups(teams)

    counts = {team: {stage: 0 for stage in STAGE_ORDER} for team in teams}
    champions = {team: 0 for team in teams}

    for _ in range(n_sims):
        sim = simulate_one_tournament(model, rng)
        champions[sim["champion"]] += 1
        reached = sim["stage_reached"]
        for team in teams:
            max_stage = reached[team]
            max_idx = STAGE_ORDER.index(max_stage)
            for stage in STAGE_ORDER[: max_idx + 1]:
                counts[team][stage] += 1

    rows = []
    for team in teams:
        group = next(g for g, members in GROUPS_2026.items() if team in members)
        rows.append(
            {
                "team": team,
                "group": group,
                "seed_rating": model.rating(team),
                "p_reach_r32": counts[team]["R32"] / n_sims,
                "p_reach_r16": counts[team]["R16"] / n_sims,
                "p_reach_qf": counts[team]["QF"] / n_sims,
                "p_reach_sf": counts[team]["SF"] / n_sims,
                "p_reach_final": counts[team]["Final"] / n_sims,
                "p_champion": champions[team] / n_sims,
            }
        )

    return pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)


def write_seed_data(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, teams in GROUPS_2026.items():
        for slot, team in enumerate(teams, start=1):
            rank = FIFA_RANK_PRIOR.get(team)
            rows.append(
                {
                    "group": group,
                    "slot": f"{group}{slot}",
                    "team": team,
                    "placeholder_fifa_rank_prior": rank,
                    "seed_rating": rating_from_rank(rank),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "teams_2026_seed.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo simulator for the 2026 FIFA World Cup.")
    parser.add_argument("--sims", type=int, default=10000, help="Number of tournament simulations.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--out", type=str, default="outputs/worldcup2026_predictions.csv", help="Output CSV path.")
    parser.add_argument("--write-seed-data", action="store_true", help="Write starter teams/ratings CSV.")
    parser.add_argument("--model-dir", type=str, default=None, help="Directory containing trained goals_for_poisson.joblib and team_state.csv.")
    args = parser.parse_args()

    if args.write_seed_data:
        write_seed_data(Path("data"))

    summary = run_simulations(args.sims, args.seed, model_dir=Path(args.model_dir) if args.model_dir else None)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(summary.head(20).to_string(index=False))
    print(f"\nSaved predictions to {out_path}")


if __name__ == "__main__":
    main()
