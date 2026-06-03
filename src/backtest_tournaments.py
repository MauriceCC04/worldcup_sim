from __future__ import annotations

"""Backtest World Cup tournament probabilities.

This script trains pre-tournament models, simulates historical World Cups, and
compares the simulated probabilities with actual outcomes. It intentionally uses
only data before each tournament cutoff.
"""

import argparse
import json
import math
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from match_models import MatchResult, RatingPoissonModel, load_match_model
from model_selection import run_model_selection
from train_match_model import apply_name_aliases

GROUP_FIXTURE_PATTERN_32 = list(combinations(range(4), 2))
STAGES_32 = ["Group", "R16", "QF", "SF", "Final", "Champion"]


@dataclass(frozen=True)
class HistoricalTournament:
    year: int
    cutoff: str
    groups: Dict[str, List[str]]
    champion: str
    finalists: Tuple[str, str]
    semifinalists: Tuple[str, str, str, str]
    r16_teams: Tuple[str, ...]


TOURNAMENTS: Dict[int, HistoricalTournament] = {
    2014: HistoricalTournament(
        year=2014,
        cutoff="2014-06-01",
        groups={
            "A": ["Brazil", "Croatia", "Mexico", "Cameroon"],
            "B": ["Spain", "Netherlands", "Chile", "Australia"],
            "C": ["Colombia", "Greece", "Ivory Coast", "Japan"],
            "D": ["Uruguay", "Costa Rica", "England", "Italy"],
            "E": ["Switzerland", "Ecuador", "France", "Honduras"],
            "F": ["Argentina", "Bosnia and Herzegovina", "Iran", "Nigeria"],
            "G": ["Germany", "Portugal", "Ghana", "United States"],
            "H": ["Belgium", "Algeria", "Russia", "South Korea"],
        },
        champion="Germany",
        finalists=("Germany", "Argentina"),
        semifinalists=("Germany", "Argentina", "Brazil", "Netherlands"),
        r16_teams=("Brazil", "Mexico", "Netherlands", "Chile", "Colombia", "Greece", "Costa Rica", "Uruguay", "France", "Switzerland", "Argentina", "Nigeria", "Germany", "United States", "Belgium", "Algeria"),
    ),
    2018: HistoricalTournament(
        year=2018,
        cutoff="2018-06-01",
        groups={
            "A": ["Russia", "Saudi Arabia", "Egypt", "Uruguay"],
            "B": ["Portugal", "Spain", "Morocco", "Iran"],
            "C": ["France", "Australia", "Peru", "Denmark"],
            "D": ["Argentina", "Iceland", "Croatia", "Nigeria"],
            "E": ["Brazil", "Switzerland", "Costa Rica", "Serbia"],
            "F": ["Germany", "Mexico", "Sweden", "South Korea"],
            "G": ["Belgium", "Panama", "Tunisia", "England"],
            "H": ["Poland", "Senegal", "Colombia", "Japan"],
        },
        champion="France",
        finalists=("France", "Croatia"),
        semifinalists=("France", "Croatia", "Belgium", "England"),
        r16_teams=("Uruguay", "Russia", "Spain", "Portugal", "France", "Denmark", "Croatia", "Argentina", "Brazil", "Switzerland", "Sweden", "Mexico", "Belgium", "England", "Colombia", "Japan"),
    ),
    2022: HistoricalTournament(
        year=2022,
        cutoff="2022-11-01",
        groups={
            "A": ["Qatar", "Ecuador", "Senegal", "Netherlands"],
            "B": ["England", "Iran", "United States", "Wales"],
            "C": ["Argentina", "Saudi Arabia", "Mexico", "Poland"],
            "D": ["France", "Australia", "Denmark", "Tunisia"],
            "E": ["Spain", "Costa Rica", "Germany", "Japan"],
            "F": ["Belgium", "Canada", "Morocco", "Croatia"],
            "G": ["Brazil", "Serbia", "Switzerland", "Cameroon"],
            "H": ["Portugal", "Ghana", "Uruguay", "South Korea"],
        },
        champion="Argentina",
        finalists=("Argentina", "France"),
        semifinalists=("Argentina", "France", "Croatia", "Morocco"),
        r16_teams=("Netherlands", "Senegal", "England", "United States", "Argentina", "Poland", "France", "Australia", "Japan", "Spain", "Morocco", "Croatia", "Brazil", "Switzerland", "Portugal", "South Korea"),
    ),
}


class HistTableRow:
    def __init__(self, group: str, team: str, seed_rating: float) -> None:
        self.group = group
        self.team = team
        self.played = 0
        self.wins = 0
        self.draws = 0
        self.losses = 0
        self.gf = 0
        self.ga = 0
        self.points = 0
        self.seed_rating = seed_rating

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    def sort_key(self) -> tuple[int, int, int, float]:
        return (self.points, self.gd, self.gf, self.seed_rating)


def simulate_hist_group(group: str, teams: Sequence[str], model: RatingPoissonModel, rng: np.random.Generator) -> list[HistTableRow]:
    table = {team: HistTableRow(group, team, model.rating(team)) for team in teams}
    for i, j in GROUP_FIXTURE_PATTERN_32:
        team_a, team_b = teams[i], teams[j]
        result = model.sample_score(team_a, team_b, rng, stage="group")
        a, b = table[team_a], table[team_b]
        a.played += 1; b.played += 1
        a.gf += result.goals_a; a.ga += result.goals_b
        b.gf += result.goals_b; b.ga += result.goals_a
        if result.goals_a > result.goals_b:
            a.wins += 1; b.losses += 1; a.points += 3
        elif result.goals_b > result.goals_a:
            b.wins += 1; a.losses += 1; b.points += 3
        else:
            a.draws += 1; b.draws += 1; a.points += 1; b.points += 1
    return sorted(table.values(), key=lambda row: row.sort_key(), reverse=True)


def play_hist_knockout(team_a: str, team_b: str, model: RatingPoissonModel, rng: np.random.Generator) -> str:
    winner, _ = model.knockout_winner(team_a, team_b, rng)
    return winner


def simulate_historical_tournament(tournament: HistoricalTournament, model: RatingPoissonModel, rng: np.random.Generator) -> dict[str, object]:
    stage_reached = {team: "Group" for teams in tournament.groups.values() for team in teams}
    pos: dict[str, str] = {}
    group_rankings: dict[str, list[HistTableRow]] = {}
    for group, teams in tournament.groups.items():
        ranking = simulate_hist_group(group, teams, model, rng)
        group_rankings[group] = ranking
        pos[f"{group}1"] = ranking[0].team
        pos[f"{group}2"] = ranking[1].team
        stage_reached[ranking[0].team] = "R16"
        stage_reached[ranking[1].team] = "R16"

    # Standard 32-team World Cup bracket used from 1998 through 2022.
    w: dict[str, str] = {}
    w["R16_1"] = play_hist_knockout(pos["A1"], pos["B2"], model, rng)
    w["R16_2"] = play_hist_knockout(pos["C1"], pos["D2"], model, rng)
    w["R16_3"] = play_hist_knockout(pos["E1"], pos["F2"], model, rng)
    w["R16_4"] = play_hist_knockout(pos["G1"], pos["H2"], model, rng)
    w["R16_5"] = play_hist_knockout(pos["B1"], pos["A2"], model, rng)
    w["R16_6"] = play_hist_knockout(pos["D1"], pos["C2"], model, rng)
    w["R16_7"] = play_hist_knockout(pos["F1"], pos["E2"], model, rng)
    w["R16_8"] = play_hist_knockout(pos["H1"], pos["G2"], model, rng)
    for key in [f"R16_{i}" for i in range(1, 9)]:
        stage_reached[w[key]] = "QF"

    w["QF_1"] = play_hist_knockout(w["R16_1"], w["R16_2"], model, rng)
    w["QF_2"] = play_hist_knockout(w["R16_3"], w["R16_4"], model, rng)
    w["QF_3"] = play_hist_knockout(w["R16_5"], w["R16_6"], model, rng)
    w["QF_4"] = play_hist_knockout(w["R16_7"], w["R16_8"], model, rng)
    for key in [f"QF_{i}" for i in range(1, 5)]:
        stage_reached[w[key]] = "SF"

    w["SF_1"] = play_hist_knockout(w["QF_1"], w["QF_2"], model, rng)
    w["SF_2"] = play_hist_knockout(w["QF_3"], w["QF_4"], model, rng)
    stage_reached[w["SF_1"]] = "Final"
    stage_reached[w["SF_2"]] = "Final"

    w["Final"] = play_hist_knockout(w["SF_1"], w["SF_2"], model, rng)
    stage_reached[w["Final"]] = "Champion"
    return {"champion": w["Final"], "stage_reached": stage_reached, "group_rankings": group_rankings}


def simulate_probabilities(tournament: HistoricalTournament, model_dir: Path, sims: int, seed: int) -> pd.DataFrame:
    teams = [team for group in tournament.groups.values() for team in group]
    model = load_match_model(model_dir, {team: 1500.0 for team in teams})
    if hasattr(model, "precompute_matchups"):
        model.precompute_matchups(teams)
    rng = np.random.default_rng(seed)
    counts = {team: {stage: 0 for stage in STAGES_32} for team in teams}
    champions = {team: 0 for team in teams}
    for _ in range(sims):
        sim = simulate_historical_tournament(tournament, model, rng)
        champions[str(sim["champion"])] += 1
        reached = sim["stage_reached"]
        for team in teams:
            max_stage = str(reached[team])
            max_idx = STAGES_32.index(max_stage)
            for stage in STAGES_32[: max_idx + 1]:
                counts[team][stage] += 1
    rows = []
    actual_r16 = set(tournament.r16_teams)
    actual_sf = set(tournament.semifinalists)
    actual_finalists = set(tournament.finalists)
    for team in teams:
        group = next(g for g, members in tournament.groups.items() if team in members)
        rows.append({
            "year": tournament.year,
            "team": team,
            "group": group,
            "p_reach_r16": counts[team]["R16"] / sims,
            "p_reach_qf": counts[team]["QF"] / sims,
            "p_reach_sf": counts[team]["SF"] / sims,
            "p_reach_final": counts[team]["Final"] / sims,
            "p_champion": champions[team] / sims,
            "actual_reached_r16": team in actual_r16,
            "actual_reached_sf": team in actual_sf,
            "actual_reached_final": team in actual_finalists,
            "actual_champion": team == tournament.champion,
        })
    return pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)


def brier_binary(pred: Iterable[float], actual: Iterable[bool]) -> float:
    p = np.asarray(list(pred), dtype=float)
    y = np.asarray(list(actual), dtype=float)
    return float(np.mean((p - y) ** 2))


def summarize_backtest(tournament: HistoricalTournament, pred: pd.DataFrame) -> dict[str, object]:
    ranked = pred.sort_values("p_champion", ascending=False).reset_index(drop=True)
    champ_row = ranked[ranked["team"] == tournament.champion].iloc[0]
    finalist_ranks = [int(ranked.index[ranked["team"] == t][0]) + 1 for t in tournament.finalists]
    sf_ranks = [int(ranked.index[ranked["team"] == t][0]) + 1 for t in tournament.semifinalists]
    top4 = set(ranked.head(4)["team"])
    top8 = set(ranked.head(8)["team"])
    return {
        "year": tournament.year,
        "champion": tournament.champion,
        "champion_pre_tournament_probability": float(champ_row["p_champion"]),
        "actual_champion_rank": int(champ_row.name) + 1,
        "actual_finalists_average_rank": float(np.mean(finalist_ranks)),
        "actual_semifinalists_average_rank": float(np.mean(sf_ranks)),
        "top_4_hit_rate_semifinalists": float(len(set(tournament.semifinalists) & top4) / 4.0),
        "top_8_hit_rate_semifinalists": float(len(set(tournament.semifinalists) & top8) / 4.0),
        "group_advancement_brier_score": brier_binary(pred["p_reach_r16"], pred["actual_reached_r16"]),
        "semifinal_brier_score": brier_binary(pred["p_reach_sf"], pred["actual_reached_sf"]),
        "final_brier_score": brier_binary(pred["p_reach_final"], pred["actual_reached_final"]),
        "champion_brier_score": brier_binary(pred["p_champion"], pred["actual_champion"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest selected models on historical World Cups.")
    parser.add_argument("--matches", type=Path, required=True, help="Historical results CSV.")
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--years", nargs="*", type=int, default=[2014, 2018, 2022])
    parser.add_argument("--since", default="2002-01-01")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/backtests"))
    parser.add_argument("--models-root", type=Path, default=Path("models_backtest"))
    parser.add_argument("--sims", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selection-mode", choices=["best", "diverse"], default="diverse")
    parser.add_argument("--selection-score", choices=["combined", "poisson", "wdl"], default="combined")
    parser.add_argument("--ensemble-method", choices=["weighted", "stacked"], default="weighted")
    parser.add_argument("--include-slow", action="store_true")
    parser.add_argument("--include-external", action="store_true")
    parser.add_argument("--squad-features", type=Path, default=None)
    parser.add_argument("--player-features", type=Path, default=None, help="Optional player-level CSV to aggregate into squad features for each backtest. Use with care for historical leakage.")
    parser.add_argument("--injuries", type=Path, default=None)
    parser.add_argument("--player-value-scale", choices=["auto", "eur", "million_eur"], default="auto")
    parser.add_argument("--reuse-models", action="store_true", help="Skip training when a model directory already contains score_ensemble.joblib.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.models_root.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.matches)
    raw = apply_name_aliases(raw, args.aliases)
    tmp_matches = args.out_dir / "_matches_aliases_applied.csv"
    raw.to_csv(tmp_matches, index=False)

    summary_rows = []
    for year in args.years:
        if year not in TOURNAMENTS:
            raise ValueError(f"No built-in tournament definition for {year}. Available: {sorted(TOURNAMENTS)}")
        tournament = TOURNAMENTS[year]
        model_dir = args.models_root / f"worldcup_{year}"
        if not (args.reuse_models and (model_dir / "score_ensemble.joblib").exists()):
            run_model_selection(
                matches_csv=tmp_matches,
                out_dir=model_dir,
                since=args.since,
                cutoff=tournament.cutoff,
                aliases_csv=None,
                top_k=args.top_k,
                include_slow=args.include_slow,
                include_external=args.include_external,
                random_state=args.seed,
                selection_mode=args.selection_mode,
                selection_score=args.selection_score,
                squad_features_csv=args.squad_features,
                player_features_csv=args.player_features,
                injuries_csv=args.injuries,
                player_value_scale=args.player_value_scale,
                ensemble_method=args.ensemble_method,
            )
        pred = simulate_probabilities(tournament, model_dir=model_dir, sims=args.sims, seed=args.seed + year)
        pred.to_csv(args.out_dir / f"worldcup_{year}_predictions.csv", index=False)
        summary_rows.append(summarize_backtest(tournament, pred))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / "backtest_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved backtest outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
