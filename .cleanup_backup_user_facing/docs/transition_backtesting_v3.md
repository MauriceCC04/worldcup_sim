# V3 expanded fixture-aware transition backtesting

`src/backtest_transition_tournaments_v3.py` is the recommended expanded historical validation workflow.

It implements three improvements:

1. built-in 32-team World Cup backtests for 2002, 2006, 2010, 2014, 2018 and 2022,
2. exact group fixture order inferred from `data/results.csv`, with fallback to all-pairs ordering if a group cannot be inferred,
3. Monte Carlo uncertainty columns for every historical stage probability.

## Recommended clean historical command

```bash
python src/backtest_transition_tournaments_v3.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2002 2006 2010 2014 2018 2022 \
  --since 1998-01-01 \
  --sims 50000 \
  --models-root models/transition_backtests_v3 \
  --out-dir outputs/backtests_transition_v3 \
  --selection-mode diverse \
  --selection-score combined \
  --ensemble-method weighted \
  --plot-calibration
```

To reuse already-trained yearly models:

```bash
python src/backtest_transition_tournaments_v3.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2002 2006 2010 2014 2018 2022 \
  --sims 50000 \
  --models-root models/transition_backtests_v3 \
  --out-dir outputs/backtests_transition_v3 \
  --reuse-models \
  --plot-calibration
```

To require exact fixture order for every group and fail otherwise:

```bash
--strict-fixture-order
```

## Outputs

```text
outputs/backtests_transition_v3/backtest_metadata.json
outputs/backtests_transition_v3/fixture_order_coverage.csv
outputs/backtests_transition_v3/_matches_aliases_applied_raw.csv
outputs/backtests_transition_v3/_matches_training_filtered_<year>.csv
outputs/backtests_transition_v3/worldcup_<year>_predictions.csv
outputs/backtests_transition_v3/all_predictions.csv
outputs/backtests_transition_v3/backtest_summary.csv
outputs/backtests_transition_v3/stage_calibration.csv
outputs/backtests_transition_v3/ranking_summary.csv
outputs/backtests_transition_v3/plots/*.png
```

## New probability interval columns

Each per-year prediction file now includes interval columns such as:

```text
p_champion_se
p_champion_ci_low
p_champion_ci_high
```

and equivalent columns for:

```text
p_reach_r16
p_reach_qf
p_reach_sf
p_reach_final
```

## Validation checklist

After a run, check:

1. `fixture_order_coverage.csv` has six inferred fixtures for every group.
2. `backtest_metadata.json` records the expected six years and training-row counts.
3. Each `worldcup_<year>_predictions.csv` has 32 rows.
4. Stage probability sums are approximately 16, 8, 4, 2 and 1.
5. Actual flags sum to 16, 8, 4, 2 and 1.
6. Confidence intervals contain their point estimates.
7. `stage_calibration.csv` now has 192 team-tournament observations per stage across six tournaments.
