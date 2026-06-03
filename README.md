# World Cup Simulation and Prediction

A reproducible World Cup prediction pipeline that combines match-level machine learning with tournament-rule simulation.

The project estimates calibrated match outcome probabilities, propagates them through official-style World Cup tournament rules, and produces team-level probabilities for reaching each stage and winning the tournament.

## What the project does

The system has two connected layers.

### 1. Match prediction layer

The match model estimates expected goals and outcome probabilities for a pair of teams using historical international results and pre-match features.

Current model inputs include:

- team rating difference;
- recent attacking and defensive form;
- rest-day difference;
- home/neutral-site indicators;
- match type indicators, including World Cup and qualifier flags;
- squad/player-strength features, including availability, projected starters, market value, caps, minutes, positional strength, depth, and injury/suspension penalties.

The production model is selected by temporal validation and evaluated with goal and W/D/L metrics such as Poisson deviance, goal MAE, W/D/L log loss, and W/D/L Brier score.

### 2. Tournament simulation layer

The tournament engine simulates the 48-team World Cup format with:

- 12 groups of 4 teams;
- group-stage match simulation;
- group ranking by points, goal difference, goals scored, then configured fallback logic;
- top two teams from each group advancing;
- the eight best third-place teams advancing;
- official third-place allocation CSV support;
- full Round-of-32 to final bracket simulation;
- Monte Carlo uncertainty intervals for stage probabilities.

The output gives each team probabilities for:

- reaching the Round of 32;
- reaching the Round of 16;
- reaching the quarter-finals;
- reaching the semi-finals;
- reaching the final;
- winning the tournament.

## Repository layout

```text
worldcup_sim/
  data/
    tournaments/
      worldcup_2026_groups.csv
      worldcup_2026_third_place_allocation.csv
    team_squad_features.csv
    player_pool_real.csv
    player_pool_enriched.csv
    injuries_suspensions.csv
    results.csv

  models/
    selected/

  outputs/
    backtests_transition/
    worldcup2026_predictions.csv
    worldcup2026_predictions.csv.metadata.json
    worldcup2026_transition_match_log_example.csv
    normalized_players.csv

  reports/

  src/
    model_selection.py
    build_squad_features.py
    transition_worldcup2026_prod.py
    backtest_transition_tournaments.py
    transition_worldcup32.py
    tournament_config.py

  tests/
```

## Main outputs

### `outputs/worldcup2026_predictions.csv`

Team-level tournament probabilities. Key columns:

```text
team
group
seed_rating
p_reach_r32
p_reach_r16
p_reach_qf
p_reach_sf
p_reach_final
p_champion
```

Each probability column also has Monte Carlo uncertainty columns:

```text
*_se
*_ci_low
*_ci_high
```

### `outputs/worldcup2026_predictions.csv.metadata.json`

Run metadata, including:

- simulator name;
- simulation count;
- random seed;
- selected model information;
- model validation metrics;
- selected ensemble members;
- squad feature columns;
- third-place allocation source;
- tournament-rule assumptions;
- stage probability totals.

### `outputs/worldcup2026_transition_match_log_example.csv`

One auditable simulated tournament trace. Knockout rows include:

```text
advancement_threshold
random_uniform
```

This makes each simulated knockout outcome reproducible and inspectable.

### `outputs/backtests_transition/`

Historical backtest artifacts, including:

```text
backtest_summary.csv
all_predictions.csv
ranking_summary.csv
stage_calibration.csv
fixture_order_coverage.csv
plots/
```

## Reproducible workflow

Run commands from the repository root.

### 1. Build squad features

```bash
python src/build_squad_features.py \
  --players data/player_pool_enriched.csv \
  --injuries data/injuries_suspensions.csv \
  --teams data/tournaments/worldcup_2026_groups.csv \
  --aliases data/name_aliases.csv \
  --out data/team_squad_features.csv \
  --write-normalized-players outputs/normalized_players.csv \
  --strict-coverage
```

### 2. Train/select the match model

```bash
python src/model_selection.py \
  --matches data/results.csv \
  --out-dir models/selected \
  --since 2010-01-01 \
  --cutoff 2026-06-01 \
  --aliases data/name_aliases.csv \
  --top-k 5 \
  --selection-mode diverse \
  --selection-score combined \
  --ensemble-method weighted \
  --squad-features data/team_squad_features.csv
```

### 3. Run the strict 2026 production simulation

```bash
python src/transition_worldcup2026_prod.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --third-place-allocation data/tournaments/worldcup_2026_third_place_allocation.csv \
  --strict-third-place-allocation \
  --out outputs/worldcup2026_predictions.csv \
  --example-match-log outputs/worldcup2026_transition_match_log_example.csv
```

### 4. Run historical backtests

```bash
python src/backtest_transition_tournaments.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2002 2006 2010 2014 2018 2022 \
  --since 1998-01-01 \
  --sims 50000 \
  --models-root models/transition_backtests \
  --out-dir outputs/backtests_transition \
  --selection-mode diverse \
  --selection-score combined \
  --ensemble-method weighted \
  --plot-calibration
```

## Validation checks

After a production run, check that stage probabilities sum correctly:

```bash
python - <<'PY'
import pandas as pd

pred = pd.read_csv("outputs/worldcup2026_predictions.csv")
cols = [
    "p_reach_r32",
    "p_reach_r16",
    "p_reach_qf",
    "p_reach_sf",
    "p_reach_final",
    "p_champion",
]
print(pred[cols].sum())

expected = {
    "p_reach_r32": 32,
    "p_reach_r16": 16,
    "p_reach_qf": 8,
    "p_reach_sf": 4,
    "p_reach_final": 2,
    "p_champion": 1,
}
for col, value in expected.items():
    assert abs(float(pred[col].sum()) - value) < 1e-9

print("Stage probability accounting passed.")
PY
```

Check knockout audit logging:

```bash
python - <<'PY'
import pandas as pd

log = pd.read_csv("outputs/worldcup2026_transition_match_log_example.csv")
ko = log[log["stage"] == "knockout"]

assert len(log) == 103
assert len(ko) == 31
assert "advancement_threshold" in ko.columns
assert "random_uniform" in ko.columns
assert "transition_draw" not in ko.columns
assert ko["random_uniform"].between(0, 1).all()
assert ko["advancement_threshold"].between(0, 1).all()

print("Knockout audit logging passed.")
PY
```

Check strict allocation and squad features:

```bash
python - <<'PY'
import json

with open("outputs/worldcup2026_predictions.csv.metadata.json") as f:
    meta = json.load(f)

registry = meta["model_metrics"]["model_registry"]

assert meta["third_place_allocation"].startswith("official_csv:")
assert meta["strict_third_place_allocation"] is True
assert registry.get("squad_features_csv") == "data/team_squad_features.csv"
assert len(registry.get("squad_feature_columns", [])) > 0

print("Strict official allocation and squad-aware model confirmed.")
PY
```

## Current production status

The current production run is:

- strict official-third-place-allocation mode;
- squad-feature aware;
- based on 100,000 Monte Carlo simulations;
- auditable through metadata and example match log;
- backed by historical tournament backtests.

## Known limitations

- Confidence intervals reflect Monte Carlo simulation uncertainty only, not full model-parameter uncertainty.
- Group ranking uses simulated points, goal difference, and goals scored, then fallback logic. Full card-based fair-play simulation is not included unless explicitly modeled in the data.
- Squad/player features depend on the quality, freshness, and completeness of the squad data supplied before training.
- Predictions are model-based estimates, not facts.

## Packaging final outputs

```bash
zip -r final_outputs_squad_aware.zip \
  outputs/backtests_transition \
  outputs/worldcup2026_predictions.csv \
  outputs/worldcup2026_predictions.csv.metadata.json \
  outputs/worldcup2026_transition_match_log_example.csv \
  outputs/normalized_players.csv \
  data/team_squad_features.csv \
  data/tournaments/worldcup_2026_third_place_allocation.csv \
  -x "*.DS_Store" "__MACOSX/*"
```