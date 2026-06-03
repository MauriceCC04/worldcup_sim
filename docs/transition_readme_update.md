# README update: production transition-probability engine

The project should now present the transition-probability engine as the recommended World Cup simulation path.

## Recommended simulation command

Use this instead of `src/simulate_worldcup2026.py`:

```bash
python src/transition_worldcup2026_prod.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --out outputs/worldcup2026_transition_predictions.csv \
  --example-match-log outputs/worldcup2026_transition_match_log_example.csv
```

This writes:

- `outputs/worldcup2026_transition_predictions.csv`
- `outputs/worldcup2026_transition_predictions.csv.metadata.json`
- optionally, one auditable match log if `--example-match-log` is supplied

## Third-place allocation behavior

Do not pass `--third-place-allocation` unless you have created the official allocation CSV.

Default behavior:

```bash
python src/transition_worldcup2026_prod.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --out outputs/worldcup2026_transition_predictions.csv
```

This uses the built-in deterministic valid fallback for assigning qualified third-place teams to Round-of-32 slots.

Official-table behavior:

```bash
python src/transition_worldcup2026_prod.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --third-place-allocation data/tournament_rules/third_place_allocation.csv \
  --out outputs/worldcup2026_transition_predictions.csv
```

If the file is missing, the production engine warns and falls back. To fail instead, add:

```bash
--strict-third-place-allocation
```

## Third-place allocation CSV schema

```csv
qualified_third_groups,match_74,match_77,match_79,match_80,match_81,match_82,match_85,match_87
```

`qualified_third_groups` can be written as `ABCDEFGH` or punctuation-separated variants such as `A-B-C-D-E-F-G-H`.

Each `match_*` column contains the third-place group assigned to that Round-of-32 slot.

The engine validates that:

1. every assigned group qualified,
2. each qualified group is assigned exactly once,
3. every assigned group is eligible for that match slot.

## New output columns

The production transition engine keeps the familiar stage probabilities:

```text
p_reach_r32, p_reach_r16, p_reach_qf, p_reach_sf, p_reach_final, p_champion
```

It also adds Monte Carlo uncertainty columns:

```text
p_champion_se, p_champion_ci_low, p_champion_ci_high
```

and equivalent `*_se`, `*_ci_low`, and `*_ci_high` columns for every stage probability.

## Reporting standard update

When presenting predictions, report:

- model directory / model-selection report,
- number of simulations,
- random seed,
- whether third-place allocation used fallback or official CSV,
- calibration summary,
- backtest summary,
- squad enrichment coverage,
- whether player data fields are real, proxy, or missing,
- Monte Carlo confidence intervals for headline probabilities.
