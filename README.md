# World Cup 2026 ML + Monte Carlo simulator

This project implements a 2026 FIFA World Cup simulator with two match-model options:

1. **Baseline rating Poisson model**: works immediately, no external data needed.
2. **Trained expected-goals model**: trains from historical international results and plugs into the same tournament simulator.

The simulator models scorelines, not just win/loss, so group tables can use points, goal difference, goals scored, and third-place ranking.

## Project layout

```text
worldcup2026_ml_sim/
  data/
    teams_2026_seed.csv          # 2026 teams/groups and starter ratings
    name_aliases.csv             # common team-name normalizations
  src/
    simulate_worldcup2026.py     # tournament simulator
    match_models.py              # baseline + trained Poisson match models
    train_match_model.py         # feature engineering + model training
    download_results.py          # downloads public historical results CSV
    make_demo_training_data.py   # synthetic smoke-test data generator
  outputs/
    test_predictions.csv         # sample baseline output
```

## 1. Run the simulator immediately

```bash
pip install -r requirements.txt
python src/simulate_worldcup2026.py \
  --sims 10000 \
  --seed 7 \
  --out outputs/worldcup2026_baseline_predictions.csv
```

This uses the built-in rating-based Poisson model.

## 2. Download historical match data

The training script expects the public `martj42/international_results` CSV format:

```bash
python src/download_results.py --out data/results.csv
```

Equivalent manual source:

```text
https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

Expected columns:

```text
date, home_team, away_team, home_score, away_score, tournament, city, country, neutral
```

## 3. Train the expected-goals model

```bash
python src/train_match_model.py \
  --matches data/results.csv \
  --out-dir models \
  --since 2010-01-01 \
  --cutoff 2026-06-01 \
  --aliases data/name_aliases.csv
```

This produces:

```text
models/goals_for_poisson.joblib
models/team_state.csv
models/features.json
models/metrics.json
```

The model uses a team-perspective training frame. For each historical match, it creates two rows: one for the home team and one for the away team. It predicts `goals_for` using:

```text
rating_diff
focal_gf_ema
focal_ga_ema
opp_gf_ema
opp_ga_ema
rest_days_diff
neutral
is_home
competitive
world_cup
qualifier
```

The ratings and form values are computed **before** each match to avoid data leakage.

## 4. Simulate with the trained model

```bash
python src/simulate_worldcup2026.py \
  --sims 50000 \
  --seed 7 \
  --model-dir models \
  --out outputs/worldcup2026_ml_predictions.csv
```

Output columns:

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

## 5. Smoke-test without downloading data

This creates fake data only to verify the pipeline. Do not use it for real predictions.

```bash
python src/make_demo_training_data.py --out data/demo_results.csv --matches 1500
python src/train_match_model.py --matches data/demo_results.csv --out-dir models_demo
python src/simulate_worldcup2026.py --sims 1000 --model-dir models_demo --out outputs/demo_ml_predictions.csv
```

## What changed from the starter version

- Added a trainable ML expected-goals model.
- Added rolling Elo feature engineering.
- Added rolling goals-for/goals-against form features.
- Added rest-days, home/neutral, and tournament-type features.
- Added team-name aliases for common naming differences.
- Added model persistence with `joblib`.
- Added `--model-dir` to the simulator.
- Kept the original rating model as a fallback.

## Modeling limitations to improve next

The trained model is still intentionally lightweight. The next upgrades would be:

1. Add current squad/player features: injuries, expected starting XI, club minutes, and market value.
2. Add 2026 venue-level travel/rest data.
3. Track cards, suspensions, and fatigue during simulated tournament paths.
4. Replace the simplified third-place slot assignment with the official 495-row FIFA lookup table.
5. Use a bivariate Poisson or Dixon-Coles style correction for correlated low-scoring football outcomes.
6. Add a separate extra-time/penalty-shootout model for knockout matches.

## Important bracket note

The simulator uses FIFA-style third-place slot eligibility constraints and finds a deterministic valid assignment. For exact regulatory replication, replace `assign_third_place_slots()` in `simulate_worldcup2026.py` with the official 495-combination third-place lookup table.
