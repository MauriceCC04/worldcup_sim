from __future__ import annotations

"""Corrected transition-probability simulator entrypoint.

The first transition simulator exposes the new state/transition architecture. This
entrypoint keeps that architecture but samples group-stage scorelines from the
full Poisson score matrix instead of the compact display dictionary stored in
MatchPrediction.scoreline_probs.

Use this script for production tournament runs:

    python src/transition_worldcup2026_exact.py --sims 100000 --model-dir models/selected
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import transition_worldcup2026 as base
from match_models import MatchResult
from prediction_api import poisson_scoreline_matrix
from transition_probabilities import MatchTransition


def sample_group_score_full_matrix(transition: MatchTransition, rng: np.random.Generator) -> MatchResult:
    """Sample a group-stage scoreline from the full model distribution.

    MatchPrediction.scoreline_probs is intentionally compact for display and
    drops very small probabilities. Group-stage tables are sensitive to tails, so
    this production sampler rebuilds the full probability matrix from expected
    goals before sampling.
    """
    mat = poisson_scoreline_matrix(
        transition.expected_goals_a,
        transition.expected_goals_b,
        max_goals=8,
    )
    flat = mat.reshape(-1)
    idx = int(rng.choice(np.arange(flat.size), p=flat / flat.sum()))
    goals_a, goals_b = np.unravel_index(idx, mat.shape)
    return MatchResult(transition.team_a, transition.team_b, int(goals_a), int(goals_b))


# The state engine in transition_worldcup2026 resolves sample_group_score by
# module global lookup, so replacing it here fixes all downstream calls without
# duplicating the bracket code.
base.sample_group_score = sample_group_score_full_matrix


run_transition_simulations = base.run_transition_simulations
simulate_one_transition_tournament = base.simulate_one_transition_tournament
load_third_place_allocation = base.load_third_place_allocation
TournamentState = base.TournamentState
GroupTableRow = base.GroupTableRow
STAGE_ORDER = base.STAGE_ORDER


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact score-sampling transition-probability simulator for the 2026 FIFA World Cup.")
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
        base.write_match_log_example(args.model_dir, args.seed, args.example_match_log, args.third_place_allocation)
        print(f"Saved example transition match log to {args.example_match_log}")


if __name__ == "__main__":
    main()
