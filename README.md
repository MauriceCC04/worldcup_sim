# World Cup Simulation, Prediction, and Betting-Market Analysis

A reproducible World Cup analytics project that combines match-level machine learning, tournament-rule simulation, historical backtesting, and read-only betting-market comparison.

The core pipeline estimates match outcome probabilities, propagates them through World Cup tournament rules, and produces team-level probabilities for reaching each stage and winning the tournament. The latest betting modules then compare those model probabilities with bookmaker odds or Polymarket YES-share prices to identify pure arbitrage and model-based positive expected value opportunities.

This repository does **not** place bets or trades automatically. Betting-market outputs are analytical signals only.

## Contents

- [System architecture](#system-architecture)
- [Repository layout](#repository-layout)
- [Main model outputs](#main-model-outputs)
- [Installation](#installation)
- [Core prediction workflow](#core-prediction-workflow)
- [Historical backtesting workflow](#historical-backtesting-workflow)
- [Betting-market analysis](#betting-market-analysis)
- [Polymarket World Cup winner analysis](#polymarket-world-cup-winner-analysis)
- [Validation checks](#validation-checks)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Packaging final outputs](#packaging-final-outputs)

## System architecture

The project has three connected layers.

### 1. Match prediction layer

The match model estimates expected goals and outcome probabilities for a pair of teams using historical international results and pre-match features.

Current model inputs include:

- team rating difference;
- recent attacking and defensive form;
- rest-day difference;
- home and neutral-site indicators;
- match type indicators, including World Cup and qualifier flags;
- squad/player-strength features, including availability, projected starters, market value, caps, minutes, positional strength, depth, injuries, and suspensions.

The production model is selected by temporal validation and evaluated with both goal and W/D/L metrics:

- Poisson deviance;
- goal mean absolute error;
- W/D/L log loss;
- W/D/L Brier score;
- combined model-selection score.

The current production metadata reports:

```text
best_model: poisson_alpha_0.1
ensemble_models: poisson_alpha_0.1, poisson_pca_99, gradient_boosting, extra_trees, knn_pca_95
selection_mode: diverse
selection_score: combined
ensemble_method: weighted
best_mean_poisson_deviance: 1.2286064362260116
best_mean_mae_goals: 0.9647789540204578
best_mean_wdl_log_loss: 0.896782710158873
best_mean_wdl_brier: 0.527963612274037
```

### 2. Tournament simulation layer

The tournament engine simulates the 48-team World Cup format with:

- 12 groups of 4 teams;
- group-stage score simulation;
- group ranking by points, goal difference, goals scored, then configured fallback logic;
- top two teams from each group advancing;
- eight best third-place teams advancing;
- official third-place allocation CSV support;
- full Round-of-32 to final bracket simulation;
- Monte Carlo uncertainty intervals for stage probabilities;
- example match-log output for auditability.

The output gives each team probabilities for:

- reaching the Round of 32;
- reaching the Round of 16;
- reaching the quarter-finals;
- reaching the semi-finals;
- reaching the final;
- winning the tournament.

The current production run uses 100,000 simulations and seed 7.

### 3. Betting-market analysis layer

The betting-market layer compares model probabilities against market prices. It supports two market-data families:

1. **Bookmaker odds APIs**, such as The Odds API.
2. **Polymarket prediction markets**, using public Gamma/CLOB market data.

It computes:

- decimal odds;
- implied probability;
- no-vig implied probability where relevant;
- model edge;
- expected value;
- expected ROI;
- fractional Kelly, flat, or edge-proportional stake sizes;
- pure arbitrage opportunities across mutually exclusive outcomes;
- warning flags for stale odds, thin liquidity, missing prices, or alignment issues.

The betting modules are read-only. They never place bets, create orders, sign messages, or trade.

## Repository layout

```text
worldcup_sim/
  configs/
    betting_config.example.json
    polymarket_config.example.json
    polymarket_config.json              # local/user-created config, normally not committed

  data/
    name_aliases.csv
    results.csv
    injuries_suspensions.csv
    player_pool_real.csv
    player_pool_enriched.csv
    team_squad_features.csv
    tournaments/
      worldcup_2026_groups.csv
      worldcup_2026_third_place_allocation.csv

  models/
    selected/
    transition_backtests/

  outputs/
    worldcup2026_predictions.csv
    worldcup2026_predictions.csv.metadata.json
    worldcup2026_transition_match_log_example.csv
    normalized_players.csv
    backtests_transition/
    raw_odds/
    raw_polymarket/
    betting_opportunities.csv
    betting_opportunities.json
    polymarket_world_cup_winner_opportunities.csv
    polymarket_world_cup_winner_opportunities.json

  reports/

  src/
    # Core prediction and tournament simulation
    build_squad_features.py
    model_selection.py
    tournament_config.py
    transition_worldcup32.py
    transition_worldcup2026_prod.py
    backtest_transition_tournaments.py

    # Betting-market analysis
    odds_api.py
    odds_normalization.py
    model_probability_loader.py
    arbitrage.py
    expected_value.py
    staking.py
    run_betting_analysis.py

    # Polymarket-specific read-only market-data analysis
    polymarket_api.py
    run_polymarket_analysis.py

  tests/
    test_betting_analysis.py
    test_polymarket_api.py
```

## Main model outputs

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
n_sims
```

Each probability column also has Monte Carlo uncertainty columns:

```text
*_se
*_ci_low
*_ci_high
```

The latest uploaded production output has 48 rows and the following probability accounting totals:

```text
p_reach_r32    32.0
p_reach_r16    16.0
p_reach_qf      8.0
p_reach_sf      4.0
p_reach_final   2.0
p_champion      1.0
```

The current top ten teams by `p_champion` are:

```text
Spain          0.15790
Argentina      0.13091
France         0.10624
England        0.08126
Portugal       0.05307
Netherlands    0.05155
Germany        0.04702
Morocco        0.04472
Japan          0.03792
Brazil         0.03682
```

### `outputs/worldcup2026_predictions.csv.metadata.json`

Run metadata, including:

- simulator name;
- generation timestamp;
- simulation count;
- random seed;
- model directory;
- selected model information;
- model validation metrics;
- ensemble members;
- squad feature columns;
- third-place allocation source;
- tournament-rule assumptions;
- stage probability totals.

The current production metadata was generated by `transition_worldcup2026_prod` with:

```text
generated_at: 2026-06-03T14:44:03.025128+00:00
sims: 100000
seed: 7
model_dir: models/selected
third_place_allocation: official_csv:...
strict_third_place_allocation: true
```

### `outputs/worldcup2026_transition_match_log_example.csv`

One auditable simulated tournament trace with 103 rows:

- 72 group-stage rows;
- 31 knockout rows.

Important columns include:

```text
stage
group
fixture_index
team_a
team_b
goals_a_90
goals_b_90
result_90
expected_goals_a
expected_goals_b
p_team_a_win_90
p_draw_90
p_team_b_win_90
p_team_a_advances
p_team_b_advances
round
match_no
winner
advancement_threshold
random_uniform
transition_draw
```

For group-stage betting comparison, use:

```text
p_team_a_win_90
p_draw_90
p_team_b_win_90
```

For knockout advancement analysis, use:

```text
p_team_a_advances
p_team_b_advances
```

By default, the betting loaders treat the match log as an audit/example trace and do not assume future knockout opponents are fixed unless explicitly configured.

### `outputs/backtests_transition/`

Historical backtest artifacts, including:

```text
backtest_summary.csv
all_predictions.csv
ranking_summary.csv
stage_calibration.csv
fixture_order_coverage.csv
worldcup_2002_predictions.csv
worldcup_2006_predictions.csv
worldcup_2010_predictions.csv
worldcup_2014_predictions.csv
worldcup_2018_predictions.csv
worldcup_2022_predictions.csv
plots/
```

The current backtest metadata covers:

```text
years: 2002, 2006, 2010, 2014, 2018, 2022
sims: 50000
seed: 7
since: 1998-01-01
models_root: models/transition_backtests
```

## Installation

Run commands from the repository root.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies. If the repository has a requirements file, use it:

```bash
pip install -r requirements.txt
```

If there is no requirements file, install the core packages used by the current scripts:

```bash
pip install pandas numpy scikit-learn scipy requests matplotlib pytest
```

## Core prediction workflow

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

This normalizes player/team names, applies injury and suspension data, aggregates player-level features to team-level squad features, and writes the normalized player pool for inspection.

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

The selected model artifacts are written under `models/selected/` and consumed by the production tournament simulator.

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

This produces the main team-stage probability table, metadata JSON, and example transition match log.

## Historical backtesting workflow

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

Backtests generate year-specific prediction files, ranking summaries, stage calibration summaries, and historical validation metadata.

## Betting-market analysis

The betting-market modules compare the model’s probabilities with live or saved market prices.

### Supported market types

The current code supports:

- bookmaker 1X2 / `h2h` match markets;
- bookmaker tournament outrights;
- Polymarket binary YES-share markets;
- Polymarket complete-outcome buy-all-outcomes arbitrage checks when the outcome set is complete.

### Betting modules

```text
src/odds_api.py
```

Read-only client for bookmaker odds providers, currently structured for The Odds API. It authenticates through environment variables, fetches odds, handles API errors/rate limits, and saves raw API responses.

```text
src/odds_normalization.py
```

Normalizes bookmaker names, team names, market names, odds formats, timestamps, stale flags, decimal odds, implied probabilities, no-vig probabilities, and warning flags.

```text
src/model_probability_loader.py
```

Loads `worldcup2026_predictions.csv` and the transition match log into market-comparable probability rows. It validates tournament probability totals and prevents mixing incompatible market types.

```text
src/arbitrage.py
```

Finds pure arbitrage across bookmakers by selecting the best available odds for each mutually exclusive outcome and checking:

```text
sum(1 / decimal_odds_i) < 1
```

```text
src/expected_value.py
```

Compares model probabilities against market implied probabilities and computes:

```text
expected_value = p_model * decimal_odds - 1
edge = p_model - implied_probability
```

```text
src/staking.py
```

Applies flat, edge-proportional, or fractional Kelly staking with exposure caps.

```text
src/run_betting_analysis.py
```

End-to-end bookmaker odds runner that fetches or loads odds, aligns them to model probabilities, computes arbitrage and EV, then writes CSV/JSON outputs.

### Bookmaker API setup

Create a local `.env` or shell environment variable. Do not commit real API keys.

```bash
export ODDS_API_KEY="your_api_key_here"
```

Then configure `configs/betting_config.example.json` or copy it to a local config:

```bash
cp configs/betting_config.example.json configs/betting_config.json
```

Fill in the provider sport keys, regions, markets, bankroll, and risk constraints.

### Run bookmaker analysis from live API data

```bash
python src/run_betting_analysis.py \
  --config configs/betting_config.json \
  --fetch-odds \
  --predictions outputs/worldcup2026_predictions.csv \
  --metadata outputs/worldcup2026_predictions.csv.metadata.json \
  --match-log outputs/worldcup2026_transition_match_log_example.csv \
  --aliases data/name_aliases.csv \
  --out-csv outputs/betting_opportunities.csv \
  --out-json outputs/betting_opportunities.json
```

### Run bookmaker analysis from saved raw odds

```bash
python src/run_betting_analysis.py \
  --config configs/betting_config.json \
  --raw-odds-json outputs/raw_odds/saved_response.json \
  --predictions outputs/worldcup2026_predictions.csv \
  --metadata outputs/worldcup2026_predictions.csv.metadata.json \
  --match-log outputs/worldcup2026_transition_match_log_example.csv \
  --aliases data/name_aliases.csv \
  --out-csv outputs/betting_opportunities.csv \
  --out-json outputs/betting_opportunities.json
```

### Betting output columns

The CSV/JSON exports include columns such as:

```text
opportunity_type
event_name
market_key
outcome
bookmaker
decimal_odds
p_model
implied_probability
no_vig_implied_probability
edge
no_vig_edge
expected_value
expected_roi
arbitrage_margin
recommended_stake
expected_profit
guaranteed_profit
guaranteed_roi
timestamp
warning_flags
risk_note
```

## Polymarket World Cup winner analysis

The Polymarket integration is read-only. It uses public market data and does not place orders.

### Polymarket modules

```text
src/polymarket_api.py
```

Fetches and normalizes Polymarket event/market data. The current implementation:

- fetches a configured event slug once;
- reads CLOB order books for YES/NO tokens;
- maps buyable YES asks into model-comparable rows;
- infers the team name from questions such as `Will Spain win the 2026 FIFA World Cup?`;
- de-duplicates event/market/token/outcome rows;
- skips NO tokens by default, because a NO token needs a complement probability;
- computes decimal equivalent odds as `1 / best_ask_price`.

```text
src/run_polymarket_analysis.py
```

End-to-end Polymarket runner. It loads the model probabilities, fetches Polymarket markets, computes positive EV and buy-all-outcomes arbitrage where applicable, and writes CSV/JSON outputs.

### Polymarket probability logic

For a YES share bought at ask price `c`:

```text
implied_probability = c
decimal_equivalent = 1 / c
expected_value = p_model / c - 1
```

For the World Cup winner market, compare Polymarket YES ask prices to `p_champion`.

A country is positive EV before fees/slippage when:

```text
p_champion > YES ask price
```

### Recommended config for `https://polymarket.com/event/world-cup-winner`

Create:

```bash
cp configs/polymarket_config.example.json configs/polymarket_config.json
```

Use this simplified config. The latest code infers each team from the market question, so you do **not** need one config entry per country.

```json
{
  "api_provider": "polymarket",
  "gamma_base_url": "https://gamma-api.polymarket.com",
  "clob_base_url": "https://clob.polymarket.com",
  "min_seconds_between_requests": 0.25,
  "bankroll": 1000.0,
  "markets": [
    {
      "slug": "world-cup-winner",
      "market_key": "outrights",
      "include_no_tokens": false,
      "outcome_map": {
        "USA": "United States",
        "US": "United States",
        "United States of America": "United States",
        "Côte d'Ivoire": "Ivory Coast",
        "Cote d'Ivoire": "Ivory Coast",
        "Korea Republic": "South Korea",
        "Türkiye": "Turkey",
        "Turkiye": "Turkey",
        "Bosnia-Herzegovina": "Bosnia and Herzegovina",
        "Congo DR": "DR Congo",
        "Curacao": "Curacao",
        "Curaçao": "Curacao"
      }
    }
  ],
  "staking": {
    "stake_method": "fractional_kelly",
    "kelly_fraction": 0.25,
    "flat_stake": 10.0,
    "edge_stake_multiplier": 100.0,
    "max_stake_per_bet": 50.0,
    "max_exposure_per_event": 150.0,
    "max_total_exposure": 300.0,
    "min_edge": 0.0,
    "min_ev": 0.0,
    "min_decimal_odds": 1.01
  },
  "arbitrage": {
    "bankroll": 1000.0,
    "min_arb_margin": 0.0,
    "required_outcomes_by_market": {
      "outrights": 48,
      "h2h": 3
    }
  },
  "min_top_ask_cost": 0.0,
  "max_snapshot_age_seconds": 1000000000000,
  "include_stale": true,
  "include_knockout_match_log": false,
  "jurisdiction_note": "Read-only analytics only. Do not place trades unless you independently confirm compliance with local law, age requirements, Polymarket terms, and market-resolution rules."
}
```

### Run Polymarket analysis

```bash
python src/run_polymarket_analysis.py \
  --config configs/polymarket_config.json \
  --fetch-polymarket \
  --predictions outputs/worldcup2026_predictions.csv \
  --metadata outputs/worldcup2026_predictions.csv.metadata.json \
  --aliases data/name_aliases.csv \
  --out-csv outputs/polymarket_world_cup_winner_opportunities.csv \
  --out-json outputs/polymarket_world_cup_winner_opportunities.json
```

### Inspect Polymarket opportunities

```bash
python - <<'PY'
import pandas as pd

path = "outputs/polymarket_world_cup_winner_opportunities.csv"
df = pd.read_csv(path)
print("rows:", len(df))

cols = [
    "outcome",
    "market_question",
    "best_ask_price",
    "p_model",
    "implied_probability",
    "edge",
    "expected_value",
    "expected_roi",
    "recommended_stake",
    "expected_profit",
    "warning_flags",
]
cols = [c for c in cols if c in df.columns]
print(df[cols].sort_values("expected_roi", ascending=False).head(40).to_string(index=False))
PY
```

## Validation checks

### Stage probability accounting

```bash
python - <<'PY'
import pandas as pd

pred = pd.read_csv("outputs/worldcup2026_predictions.csv")
expected = {
    "p_reach_r32": 32,
    "p_reach_r16": 16,
    "p_reach_qf": 8,
    "p_reach_sf": 4,
    "p_reach_final": 2,
    "p_champion": 1,
}

print(pred[list(expected)].sum())
for col, value in expected.items():
    assert abs(float(pred[col].sum()) - value) < 1e-9, col

print("Stage probability accounting passed.")
PY
```

### Match-log probability checks

```bash
python - <<'PY'
import pandas as pd

log = pd.read_csv("outputs/worldcup2026_transition_match_log_example.csv")
group = log[log["stage"] == "group"]
ko = log[log["stage"] == "knockout"]

assert len(log) == 103
assert len(group) == 72
assert len(ko) == 31

wdl_sum = group[["p_team_a_win_90", "p_draw_90", "p_team_b_win_90"]].sum(axis=1)
assert wdl_sum.between(0.999999, 1.000001).all()

adv_sum = log[["p_team_a_advances", "p_team_b_advances"]].sum(axis=1)
assert adv_sum.between(0.999999, 1.000001).all()

assert ko["random_uniform"].between(0, 1).all()
assert ko["advancement_threshold"].between(0, 1).all()

print("Match-log probability checks passed.")
PY
```

### Metadata checks

```bash
python - <<'PY'
import json

with open("outputs/worldcup2026_predictions.csv.metadata.json") as f:
    meta = json.load(f)

registry = meta["model_metrics"].get("model_registry", {})

assert meta["simulator"] == "transition_worldcup2026_prod"
assert meta["sims"] == 100000
assert meta["seed"] == 7
assert meta["strict_third_place_allocation"] is True
assert meta["third_place_allocation"].startswith("official_csv:")
assert meta["stage_probability_totals"]["p_champion"] == 1.0

if registry:
    assert registry.get("squad_features_csv") == "data/team_squad_features.csv"
    assert len(registry.get("squad_feature_columns", [])) > 0

print("Production metadata checks passed.")
PY
```

### Betting/Polymarket module smoke tests

```bash
python -m py_compile \
  src/odds_api.py \
  src/odds_normalization.py \
  src/model_probability_loader.py \
  src/arbitrage.py \
  src/expected_value.py \
  src/staking.py \
  src/run_betting_analysis.py \
  src/polymarket_api.py \
  src/run_polymarket_analysis.py
```

If tests are present:

```bash
pytest -q tests/test_betting_analysis.py tests/test_polymarket_api.py
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'expected_value'`

The Polymarket runner depends on the shared betting-analysis modules. Confirm these files exist:

```bash
ls src/expected_value.py \
   src/staking.py \
   src/model_probability_loader.py \
   src/odds_normalization.py \
   src/arbitrage.py
```

If they are missing, install or copy the shared betting-analysis files before running `run_polymarket_analysis.py`.

### Repeated rows for one team, such as Qatar

That indicates an old Polymarket config/code pairing where the same slug was listed once per team and only the last config entry survived.

The current code should use **one** config entry:

```json
{
  "slug": "world-cup-winner",
  "market_key": "outrights",
  "include_no_tokens": false
}
```

The current `polymarket_api.py` should infer YES outcomes from each market question and de-duplicate rows by event, market, token, and outcome.

### Zero Polymarket opportunities

This can be valid. It means no positive-EV rows passed the configured thresholds.

To debug raw model-versus-market pricing, temporarily lower thresholds in a local debug config:

```json
{
  "staking": {
    "min_edge": -1.0,
    "min_ev": -1.0,
    "min_decimal_odds": 1.0
  },
  "min_top_ask_cost": 0.0,
  "include_stale": true
}
```

Do not treat negative-EV debug rows as opportunities.

### Missing outputs

If `outputs/worldcup2026_predictions.csv` does not exist, run the production simulation first or unzip the output bundle into the repository root.

## Known limitations

- Predictions are model-based estimates, not facts.
- Positive EV is not guaranteed profit.
- Arbitrage is only guaranteed if all quoted prices remain available, all legs fill, limits allow all stakes, and the market resolves exactly as modeled.
- Confidence intervals reflect Monte Carlo simulation uncertainty only, not full model-parameter uncertainty.
- Group ranking uses points, goal difference, goals scored, and configured fallback logic. Full card-based fair-play simulation is not included unless explicitly modeled in the data.
- Squad/player features depend on the quality, freshness, and completeness of the input squad data.
- The example transition match log is an auditable trace, not a complete enumeration of all future knockout paths.
- Polymarket order-book results depend on best ask liquidity and may change before a trade can fill.
- The project does not check whether betting or prediction-market trading is legal for the user. You must comply with local law, age requirements, platform terms, and market-resolution rules.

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
```

To include betting-market outputs:

```bash
zip -r final_outputs_with_betting.zip \
  outputs/worldcup2026_predictions.csv \
  outputs/worldcup2026_predictions.csv.metadata.json \
  outputs/worldcup2026_transition_match_log_example.csv \
  outputs/backtests_transition \
  outputs/betting_opportunities.csv \
  outputs/betting_opportunities.json \
  outputs/polymarket_world_cup_winner_opportunities.csv \
  outputs/polymarket_world_cup_winner_opportunities.json \
```

## Current production status

The current production system is:

- 48-team World Cup 2026 simulation;
- strict official-third-place-allocation mode;
- squad-feature aware;
- based on 100,000 Monte Carlo simulations;
- generated with seed 7;
- auditable through metadata and example match log;
- backed by historical tournament backtests from 2002 through 2022;
- extended with read-only bookmaker and Polymarket market-comparison tooling.

