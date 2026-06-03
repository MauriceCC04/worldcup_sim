from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from transition_worldcup2026_prod import (
    GROUPS_2026,
    PROBABILITY_COLUMNS,
    STAGE_ORDER,
    assign_third_place_slots,
    deterministic_valid_third_place_assignment,
    load_third_place_allocation,
    run_transition_simulations,
    simulate_one_transition_tournament,
)
from simulate_worldcup2026 import build_default_ratings
from match_models import RatingPoissonModel


def test_run_transition_simulations_shape_and_probability_bounds():
    summary, metadata = run_transition_simulations(n_sims=3, seed=123, ratings=build_default_ratings())
    assert len(summary) == 48
    assert metadata["simulator"] == "transition_worldcup2026_prod"
    assert metadata["teams"] == 48
    for col in PROBABILITY_COLUMNS:
        assert summary[col].between(0.0, 1.0).all()
        assert (summary[col + "_ci_low"] <= summary[col]).all()
        assert (summary[col] <= summary[col + "_ci_high"]).all()


def test_one_tournament_has_one_champion_and_expected_match_log_rows():
    model = RatingPoissonModel(build_default_ratings())
    rng = np.random.default_rng(7)
    sim = simulate_one_transition_tournament(model, rng)
    reached = sim["stage_reached"]
    champions = [team for team, stage in reached.items() if stage == "Champion"]
    assert len(champions) == 1
    assert sim["champion"] == champions[0]
    # 12 groups * 6 fixtures + 16 R32 + 8 R16 + 4 QF + 2 SF + 1 final
    assert len(sim["match_log"]) == 103
    for stage in reached.values():
        assert stage in STAGE_ORDER


def test_third_place_assignment_has_unique_valid_slots():
    qualified = list("ABCDEFGH")
    mapping = deterministic_valid_third_place_assignment(qualified)
    assert set(mapping) == {74, 77, 79, 80, 81, 82, 85, 87}
    assert set(mapping.values()) == set(qualified)
    # assign_third_place_slots validates the fallback mapping too.
    assert assign_third_place_slots(qualified) == mapping


def test_missing_third_place_file_warns_and_falls_back(tmp_path):
    missing = tmp_path / "missing.csv"
    allocation, status = load_third_place_allocation(missing, strict=False)
    assert allocation == {}
    assert status == "fallback_missing_file"


def test_official_third_place_csv_parser(tmp_path):
    csv_path = tmp_path / "third_place.csv"
    # This row is valid for qualified groups A-G plus I under the slot eligibility constraints.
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
