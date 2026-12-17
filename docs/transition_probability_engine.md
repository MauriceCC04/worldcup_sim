# Transition-probability World Cup engine

> **Note:** this page documents how the transition engine was introduced. The current production entrypoint is `src/transition_worldcup2026_prod.py`; see the main [README](../README.md) for the up-to-date workflow.

This repository now includes an additive transition-probability simulator alongside the original `simulate_worldcup2026.py` script.

The goal is to make the modeling structure explicit:

```text
ML match model -> MatchTransition -> TournamentState transition -> Monte Carlo stage probabilities
```

## New files

- `src/transition_probabilities.py`
  - Adds `MatchContext` and `MatchTransition`.
  - Wraps the existing `model.predict_match(team_a, team_b, stage)` API.
  - Exposes 90-minute W/D/L probabilities, knockout advance probabilities, expected goals and scoreline probabilities.

- `src/transition_worldcup2026.py`
  - Adds explicit `TournamentState` and `GroupTableRow` objects.
  - Propagates teams through group and knockout states.
  - Supports an optional official third-place allocation CSV.
  - Writes Monte Carlo standard errors and 95% confidence intervals for every stage probability.

- `src/transition_worldcup2026_exact.py`
  - Recommended production entrypoint.
  - Uses the transition-state engine but samples group-stage scores from the full Poisson matrix rather than the compact display scoreline dictionary.

- `data/tournament_rules/third_place_allocation_template.csv`
  - Header template for the official 495-row third-place allocation table.

## Recommended command

```bash
python src/transition_worldcup2026_exact.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --out outputs/worldcup2026_transition_predictions.csv \
  --example-match-log outputs/worldcup2026_transition_match_log_example.csv
```

With an official third-place allocation table:

```bash
python src/transition_worldcup2026_exact.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --third-place-allocation data/tournament_rules/third_place_allocation.csv \
  --out outputs/worldcup2026_transition_predictions.csv
```

## Third-place allocation CSV format

Expected columns:

```text
qualified_third_groups,match_74,match_77,match_79,match_80,match_81,match_82,match_85,match_87
```

Example row shape:

```text
ABCDEFGH,A,C,E,H,B,G,F,D
```

The simulator validates that:

1. every assigned group actually qualified as a third-place team,
2. every assigned group is eligible for that match slot, and
3. each qualified third-place group is assigned exactly once.

If no table is supplied, the engine falls back to the previous deterministic valid assignment.

## Output additions

The transition simulator keeps the familiar columns:

```text
p_reach_r32, p_reach_r16, p_reach_qf, p_reach_sf, p_reach_final, p_champion
```

It also adds Monte Carlo uncertainty columns for each probability:

```text
*_se, *_ci_low, *_ci_high
```

For example:

```text
p_champion, p_champion_se, p_champion_ci_low, p_champion_ci_high
```

## Design notes

- Group-stage matches still sample scorelines because points, goal difference and goals scored affect advancement.
- Knockout matches use explicit `P(team advances)` from the match transition object.
- This is a Monte Carlo approximation to the full tournament transition distribution, not a closed-form matrix enumeration.
- The original simulator remains available for backwards compatibility.
