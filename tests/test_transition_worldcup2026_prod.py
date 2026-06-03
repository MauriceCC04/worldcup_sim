from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import pytest

from transition_worldcup2026_prod import (
    GROUPS_2026,
    PROBABILITY_COLUMNS,
    STAGE_ORDER,
    TournamentState,
    assign_third_place_slots,
    deterministic_valid_third_place_assignment,
    load_third_place_allocation,
    play_knockout_transition,
    run_transition_simulations,
    simulate_one_transition_tournament,
)
from simulate_worldcup2026 import build_default_ratings
from match_models import RatingPoissonModel


def test_run_transition_simulations_shape_bounds_and_stage_totals():
    summary, metadata = run_transition_simulations(n_sims=5, seed=123, ratings=build_default_ratings())
    assert len(summary) == 48
    assert metadata["simulator"] == "transition_worldcup2026_prod"
    assert metadata["teams"] == 48
    expected_totals = {
        "p_reach_r32": 32.0,
        "p_reach_r16": 16.0,
        "p_reach_qf": 8.0,
        "p_reach_sf": 4.0,
        "p_reach_final": 2.0,
        "p_champion": 1.0,
    }
    for col in PROBABILITY_COLUMNS:
        assert summary[col].between(0.0, 1.0).all()
        assert (summary[col + "_ci_low"] <= summary[col]).all()
        assert (summary[col] <= summary[col + "_ci_high"]).all()
        assert float(summary[col].sum()) == pytest.approx(expected_totals[col])
    assert metadata["stage_probability_totals"] == pytest.approx(expected_totals)


def test_one_tournament_has_one_champion_and_expected_match_log_rows():
    model = RatingPoissonModel(build_default_ratings())
    rng = np.random.default_rng(7)
    sim = simulate_one_transition_tournament(model, rng)
    reached = sim["stage_reached"]
    champions = [team for team, stage in reached.items() if stage == "Champion"]
    assert len(champions) == 1
    assert sim["champion"] == champions[0]
    assert len(sim["match_log"]) == 103
    for stage in reached.values():
        assert stage in STAGE_ORDER


def test_knockout_log_records_random_draw_and_threshold():
    model = RatingPoissonModel({"A": 1500.0, "B": 1500.0})
    rng = np.random.default_rng(123)
    state = TournamentState.initial({"X": ["A", "B"]})
    play_knockout_transition(999, "Test", "A", "B", model, rng, state)
    row = state.match_log[-1]
    assert row["stage"] == "knockout"
    assert "advancement_threshold" in row
    assert "random_uniform" in row
    assert row["transition_draw"] == row["random_uniform"]
    assert row["advancement_threshold"] == row["p_team_a_advances"]
    assert 0.0 <= row["random_uniform"] <= 1.0
    assert 0.0 <= row["advancement_threshold"] <= 1.0


def test_third_place_assignment_has_unique_valid_slots():
    qualified = list("ABCDEFGH")
    mapping = deterministic_valid_third_place_assignment(qualified)
    assert set(mapping) == {74, 77, 79, 80, 81, 82, 85, 87}
    assert set(mapping.values()) == set(qualified)
    assert assign_third_place_slots(qualified) == mapping


def test_strict_third_place_requires_file():
    with pytest.raises(FileNotFoundError):
        load_third_place_allocation(None, strict=True)


def test_missing_third_place_file_warns_and_falls_back(tmp_path):
    missing = tmp_path / "missing.csv"
    allocation, status = load_third_place_allocation(missing, strict=False)
    assert allocation == {}
    assert status == "fallback_missing_file"


def test_official_third_place_csv_parser(tmp_path):
    csv_path = tmp_path / "third_place.csv"
    csv_path.write_text(
        "qualified_third_groups,match_74,match_77,match_79,match_80,match_81,match_82,match_85,match_87\n"
        "ABCDEFGI,A,C,F,E,B,I,G,D\n",
        encoding="utf-8",
    )
    allocation, status = load_third_place_allocation(csv_path, strict=True)
    assert status.startswith("official_csv:")
    assert allocation["ABCDEFGI"][74] == "A"
    mapping = assign_third_place_slots(list("ABCDEFGI"), allocation)
    assert set(mapping.values()) == set("ABCDEFGI")


def test_2026_groups_are_data_driven_and_valid():
    assert set(GROUPS_2026) == set("ABCDEFGHIJKL")
    teams = [team for group in GROUPS_2026.values() for team in group]
    assert len(teams) == 48
    assert len(set(teams)) == 48
    assert all(len(group) == 4 for group in GROUPS_2026.values())
