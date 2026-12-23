import numpy as np
import pandas as pd
import pytest

import evaluate_2026_forecast as ev


@pytest.fixture(scope="module")
def report():
    return ev.evaluate()


@pytest.fixture(scope="module")
def results():
    return pd.read_csv(ev.RESULTS, keep_default_na=False)


def test_archived_forecast_is_a_valid_tournament_forecast():
    p = pd.read_csv(ev.FORECASTS / "stage_probabilities_2026-06-03.csv")
    assert len(p) == 48
    for col, places in ev.STAGES.items():
        assert p[col].sum() == pytest.approx(places)
    assert (np.diff(p[list(ev.STAGES)].to_numpy(), axis=1) <= 0).all()


def test_results_are_complete_and_winners_advance(results):
    assert results["stage"].value_counts().to_dict() == {
        "Group": 72, "R32": 16, "R16": 8, "QF": 4, "SF": 2, "Third place": 1, "Final": 1}
    rounds = ["R32", "R16", "QF", "SF", "Final"]
    for now, later in zip(rounds, rounds[1:]):
        nxt = results[results["stage"] == later]
        assert set(results.loc[results["stage"] == now, "winner"]) == set(nxt["home_team"]) | set(nxt["away_team"])


def test_scoring_rules_on_known_values():
    assert ev.brier([0.8, 0.3], [1, 0]) == pytest.approx([0.04, 0.09])
    assert ev.log_loss([0.5], [1])[0] == pytest.approx(np.log(2))
    assert ev.no_vig(pd.Series([100.0, 100.0])).tolist() == [0.5, 0.5]
    same = ev.bootstrap_diff(np.ones(5), np.ones(5))
    assert same == {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_missing_team_is_an_error(results):
    broken = results[results["stage"] != "Final"]
    with pytest.raises((ValueError, KeyError)):
        ev.stage_outcomes(broken, sorted(set(results["home_team"]) | set(results["away_team"])))


def test_numbers_quoted_in_the_readme(report):
    assert report["stages"]["brier"]["model"] == pytest.approx(0.0843, abs=5e-5)
    assert report["stages"]["brier"]["fifa_rank"] == pytest.approx(0.0937, abs=5e-5)
    assert report["stages"]["top_n_correct"]["p_reach_sf"]["model"] == 4
    assert report["matches"]["group"]["log_loss"]["model"] == pytest.approx(0.912, abs=5e-4)
    assert report["matches"]["knockout"]["correct_picks"] == {"model": 23, "fifa_rank": 26}
    assert report["title_market"]["flat_1_unit_on_every_positive_ev_team"]["profit"] == -24
