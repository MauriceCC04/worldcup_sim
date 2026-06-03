# V2 transition backtesting workflow

`src/backtest_transition_tournaments_v2.py` is the recommended tournament-level validation script.

It adds six improvements over the first transition backtest:

1. historical host handling,
2. metadata JSON,
3. raw and filtered training CSV artifacts,
4. optional extra tournament definitions,
5. calibration/ranking plots,
6. squad/player coverage audit.

## Recommended command

```bash
python src/backtest_transition_tournaments_v2.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2014 2018 2022 \
  --since 2002-01-01 \
  --sims 50000 \
  --models-root models/transition_backtests_v2 \
  --out-dir outputs/backtests_transition_v2 \
  --selection-mode diverse \
  --selection-score combined \
  --ensemble-method weighted \
  --squad-features data/team_squad_features.csv \
  --player-pool data/player_pool_enriched.csv \
  --plot-calibration
```

To reuse already-trained yearly models:

```bash
python src/backtest_transition_tournaments_v2.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2014 2018 2022 \
  --sims 50000 \
  --models-root models/transition_backtests_v2 \
  --out-dir outputs/backtests_transition_v2 \
  --reuse-models \
  --plot-calibration
```

## Historical hosts

The script temporarily sets the match-model host context for each historical World Cup:

```text
2014 -> Brazil
2018 -> Russia
2022 -> Qatar
```

This affects group-stage host/home features during both matchup precomputation and simulation.

## Outputs

The script writes:

```text
outputs/backtests_transition_v2/backtest_metadata.json
outputs/backtests_transition_v2/_matches_aliases_applied_raw.csv
outputs/backtests_transition_v2/_matches_training_filtered_2014.csv
outputs/backtests_transition_v2/_matches_training_filtered_2018.csv
outputs/backtests_transition_v2/_matches_training_filtered_2022.csv
outputs/backtests_transition_v2/worldcup_2014_predictions.csv
outputs/backtests_transition_v2/worldcup_2018_predictions.csv
outputs/backtests_transition_v2/worldcup_2022_predictions.csv
outputs/backtests_transition_v2/all_predictions.csv
outputs/backtests_transition_v2/backtest_summary.csv
outputs/backtests_transition_v2/stage_calibration.csv
outputs/backtests_transition_v2/ranking_summary.csv
outputs/backtests_transition_v2/squad_coverage_report.csv
outputs/backtests_transition_v2/plots/*.png
```

## Extra tournaments

You can add extra 32-team tournaments with `--extra-tournaments-json`.

Expected format:

```json
{
  "tournaments": [
    {
      "year": 2010,
      "cutoff": "2010-06-01",
      "groups": {"A": ["South Africa", "Mexico", "Uruguay", "France"]},
      "champion": "Spain",
      "finalists": ["Spain", "Netherlands"],
      "semifinalists": ["Spain", "Netherlands", "Germany", "Uruguay"],
      "r16_teams": [],
      "qf_teams": []
    }
  ]
}
```

All eight groups must be supplied for a complete 32-team tournament.

Extra host mapping can be passed with `--extra-hosts-json`:

```json
{
  "2010": ["South Africa"]
}
```

## What to inspect

1. `backtest_metadata.json` for run settings and yearly training-row counts.
2. `_matches_training_filtered_<year>.csv` to confirm only completed pre-tournament matches were used.
3. `backtest_summary.csv` for champion rank, champion probability, Brier scores and top-k hit rates.
4. `stage_calibration.csv` for probability calibration diagnostics.
5. `plots/` for visual diagnostics.
6. `squad_coverage_report.csv` for squad/player data completeness.
