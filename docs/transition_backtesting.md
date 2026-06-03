# Transition tournament backtesting

Use `src/backtest_transition_tournaments.py` to evaluate whether tournament-level probabilities from the transition engine are calibrated on historical World Cups.

## Command

```bash
python src/backtest_transition_tournaments.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2014 2018 2022 \
  --since 2002-01-01 \
  --sims 50000 \
  --models-root models/transition_backtests \
  --out-dir outputs/backtests_transition \
  --selection-mode diverse \
  --selection-score combined \
  --ensemble-method weighted
```

To skip retraining when model artifacts already exist:

```bash
python src/backtest_transition_tournaments.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2014 2018 2022 \
  --sims 50000 \
  --models-root models/transition_backtests \
  --out-dir outputs/backtests_transition \
  --reuse-models
```

## Outputs

The script writes:

- `worldcup_2014_predictions.csv`
- `worldcup_2018_predictions.csv`
- `worldcup_2022_predictions.csv`
- `all_predictions.csv`
- `backtest_summary.csv`
- `stage_calibration.csv`
- `ranking_summary.csv`

## What to inspect

`backtest_summary.csv` tells you:

- actual champion rank by pre-tournament title probability,
- actual champion probability,
- champion log score,
- Brier score by stage,
- whether the champion was in the top 4 or top 8,
- top-4 and top-8 hit rates for semifinalists and finalists.

`stage_calibration.csv` tells you whether probabilities mean what they claim. For example, among teams predicted 60-70% to reach a stage, the actual frequency should be near 60-70% over enough historical samples.

`ranking_summary.csv` tells you how many actual stage achievers were captured by the model's top-k title-probability rankings.

## Design

This backtest uses:

- `src/tournament_definitions.py` for historical tournament facts,
- `src/transition_worldcup32.py` for the 32-team transition engine,
- the existing `run_model_selection` pipeline to train pre-tournament models using only data before each tournament cutoff.
