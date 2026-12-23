# World Cup 2026 Simulation and Market Comparison

An end-to-end forecasting pipeline for the 48-team 2026 FIFA World Cup. It trains a match-level model on historical international results and squad data, propagates those match probabilities through the full tournament rules with Monte Carlo simulation, validates the approach on six past World Cups, and compares the resulting probabilities with bookmaker odds and Polymarket prices.

The forecast in this repository was generated before the tournament, on 3 June 2026.

**Highlights**

- **Match model:** Poisson and tree-based regressors selected by time-ordered cross-validation and combined into a weighted ensemble, with squad features (availability, projected starters, market value, caps, minutes, depth, injuries and suspensions).
- **Tournament engine:** explicit state-transition simulator for 12 groups, best third-placed teams, a 495-row third-place allocation table (see [Limitations](#limitations)) and the full Round-of-32 bracket, with Monte Carlo standard errors and 95% intervals for every stage probability.
- **Backtesting:** the same pipeline rerun out of sample on the 2002, 2006, 2010, 2014, 2018 and 2022 World Cups, with fixture order inferred from the results data and stage-level calibration plots.
- **Market comparison (read-only):** implied and no-vig probabilities, edge, expected value, fractional-Kelly sizing with exposure caps, and cross-book arbitrage checks. Nothing here places bets or trades.
- **Auditability:** every run writes a metadata file (model, metrics, seed, rule assumptions, probability totals) and an example match-by-match tournament trace.

## How it works

```text
historical results + squad data
        │
        ▼
match model (expected goals → W/D/L and advancement probabilities)
        │
        ▼
tournament state transitions (groups → third-place ranking → R32 … final)
        │
        ▼
100,000 Monte Carlo runs → stage probabilities with uncertainty
        │
        ├──► historical backtests (2002–2022)
        └──► comparison with bookmaker odds / Polymarket prices
```

### Match model

Inputs include team rating difference, recent attacking and defensive form, rest days, home and neutral-site flags, match type (World Cup, qualifier, friendly) and the squad features above. Candidate models are scored on Poisson deviance, goal MAE, W/D/L log loss and W/D/L Brier score, and a diverse top-5 is combined into a weighted ensemble.

Production model selection:

| Metric | Value |
| --- | --- |
| Best single model | `poisson_alpha_0.1` |
| Ensemble | `poisson_alpha_0.1`, `poisson_pca_99`, `gradient_boosting`, `extra_trees`, `knn_pca_95` |
| Mean Poisson deviance | 1.229 |
| Mean goal MAE | 0.965 |
| Mean W/D/L log loss | 0.897 |
| Mean W/D/L Brier score | 0.528 |

### Tournament simulation

The engine ranks groups by points, goal difference and goals scored (then configured fallbacks), advances the top two from each group plus the eight best third-placed teams, slots them into the bracket using the allocation table, and plays knockout rounds through to the final. Each run outputs, for every team, the probability of reaching the Round of 32, Round of 16, quarter-finals, semi-finals and final, and of winning.

### Pre-tournament forecast (3 June 2026)

100,000 simulations, seed 7. Top ten by probability of winning:

| Team | P(champion) |
| --- | --- |
| Spain | 15.8% |
| Argentina | 13.1% |
| France | 10.6% |
| England | 8.1% |
| Portugal | 5.3% |
| Netherlands | 5.2% |
| Germany | 4.7% |
| Morocco | 4.5% |
| Japan | 3.8% |
| Brazil | 3.7% |

Stage probabilities sum exactly to the number of available places (32, 16, 8, 4, 2, 1), which the validation checks below assert.

### How the forecast did

The forecast was committed on 3 June 2026, eight days before the tournament. Its four most likely semi-finalists (Spain, Argentina, France and England) were the actual four, its two most likely finalists met in the final, and its favourite, Spain, won.

That is a good headline but weak evidence, since they were also the top four in the FIFA ranking. Scoring every probability tells more (lower is better):

| | Model | FIFA ranking only | Equal chances |
| --- | --- | --- | --- |
| All 288 stage probabilities, Brier score | **0.084** | 0.094 | 0.120 |
| 72 group matches, log loss | **0.912** | 0.954 | 1.099 |
| 32 knockout matches, log loss | 0.514 | **0.508** | 0.693 |

- **Clearly better than equal chances** on all three.
- **Not clearly better than the FIFA ranking.** The stage score is 10% lower, but the 95% interval for the difference (-0.020 to +0.001) includes zero. One tournament is a small sample.
- **Too generous to outsiders.** 147 stage probabilities were under 10%. The model expected about 4 of those to happen; none did.
- **No sign of an edge over the title market.** The model gave Spain 15.3% and FanDuel's 8 June odds imply 14.8% after removing the margin. One unit on each of the 24 teams the model called good value would have lost all 24.

Reproduce it with `python src/evaluate_2026_forecast.py`. Sources and file history: [data/forecasts/worldcup_2026](data/forecasts/worldcup_2026/README.md).

## Repository layout

```text
configs/   example configs for the bookmaker and Polymarket analyses
data/      historical results, squads, aliases, 2026 groups and third-place table
docs/      notes on the transition engine and backtesting
reports/   squad validation and data-enrichment reports
src/       pipeline code (see below)
tests/     pytest suite
Makefile   one-command targets for each pipeline stage
```

Key modules in `src/`:

| Area | Modules |
| --- | --- |
| Data and squads | `download_results.py`, `fetch_real_worldcup_squads.py`, `fetch_clubelo_ratings.py`, `enrich_player_pool.py`, `build_squad_features.py` |
| Match model | `model_selection.py`, `match_models.py`, `ensemble.py`, `feature_pipelines.py` |
| Tournament | `transition_probabilities.py`, `transition_worldcup2026_prod.py`, `tournament_config.py` |
| Backtesting | `backtest_transition_tournaments.py`, `tournament_definitions_expanded.py`, `plot_calibration.py` |
| Markets | `odds_api.py`, `odds_normalization.py`, `model_probability_loader.py`, `expected_value.py`, `staking.py`, `arbitrage.py`, `polymarket_api.py`, `run_betting_analysis.py`, `run_polymarket_analysis.py` |

Generated artifacts (`models/`, `outputs/`) are not committed. Rebuild them with the commands below.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The full pipeline runs through the Makefile:

```bash
make fetch-squads     # scrape 2026 squads, injuries and suspensions
make fetch-clubelo    # club strength ratings for each player's club
make enrich           # merge performance, market-value and lineup data
make build-features   # aggregate player data into team squad features
make train            # select and fit the match-model ensemble
make simulate         # 100,000-run 2026 tournament simulation
make backtest         # 2002–2022 historical backtests
```

Or run everything in one go with `make all`.

### Main simulation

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

Outputs:

- `outputs/worldcup2026_predictions.csv`: one row per team with `p_reach_r32` through `p_champion`, each with `_se`, `_ci_low` and `_ci_high` columns.
- `outputs/worldcup2026_predictions.csv.metadata.json`: model, metrics, seed, rule assumptions and probability totals.
- `outputs/worldcup2026_transition_match_log_example.csv`: one full simulated tournament (72 group and 31 knockout matches) with the probabilities and random draws behind every result.

### Historical backtests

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

Each year is trained only on matches before that tournament. Outputs include per-year predictions, ranking summaries, stage calibration tables and plots. See [docs/transition_backtesting.md](docs/transition_backtesting.md) for details.

## Market comparison

These tools compare model probabilities with market prices. They are read-only: they never place bets, create orders or sign transactions.

For a price with decimal odds `d` (or a Polymarket YES share at ask price `c`, so `d = 1 / c`):

```text
implied_probability = 1 / d
edge                = p_model - implied_probability
expected_value      = p_model * d - 1
arbitrage exists if sum(1 / d_i) < 1 across all mutually exclusive outcomes
```

### Bookmaker odds (The Odds API)

```bash
export ODDS_API_KEY="your_api_key_here"   # never commit real keys
cp configs/betting_config.example.json configs/betting_config.json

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

Use `--raw-odds-json <file>` instead of `--fetch-odds` to rerun on a saved API response.

### Polymarket World Cup winner market

Uses public Gamma and CLOB market data (no account or key needed). The runner reads each market question (for example "Will Spain win the 2026 FIFA World Cup?"), maps it to a team, takes the best YES ask from the order book and compares it with `p_champion`.

```bash
cp configs/polymarket_config.example.json configs/polymarket_config.json

python src/run_polymarket_analysis.py \
  --config configs/polymarket_config.json \
  --fetch-polymarket \
  --predictions outputs/worldcup2026_predictions.csv \
  --metadata outputs/worldcup2026_predictions.csv.metadata.json \
  --aliases data/name_aliases.csv \
  --out-csv outputs/polymarket_world_cup_winner_opportunities.csv \
  --out-json outputs/polymarket_world_cup_winner_opportunities.json
```

`configs/polymarket_config_debug.json` lowers every threshold so you can inspect all model-versus-market rows, including negative-EV ones. Those rows are for debugging, not opportunities.

## Validation checks

Unit tests:

```bash
pytest -q
```

Stage probability accounting on a finished run:

```bash
python - <<'PY'
import pandas as pd

pred = pd.read_csv("outputs/worldcup2026_predictions.csv")
expected = {"p_reach_r32": 32, "p_reach_r16": 16, "p_reach_qf": 8,
            "p_reach_sf": 4, "p_reach_final": 2, "p_champion": 1}
for col, value in expected.items():
    assert abs(pred[col].sum() - value) < 1e-9, col
print("Stage probability accounting passed.")
PY
```

The match log can be checked the same way: group-stage W/D/L probabilities and each match's two advancement probabilities should each sum to 1.

## Data sources

- International results since 1872: [martj42/international_results](https://github.com/martj42/international_results)
- 2026 squads: Wikipedia squad lists
- Club strength: [ClubElo](http://clubelo.com/)
- Optional event data: [StatsBomb Open Data](https://github.com/statsbomb/open-data)

## Limitations

- **The third-place allocation table is not FIFA's.** All 495 rows match this project's own fallback rule, which picks a permitted assignment, not necessarily FIFA's. For the groups that qualified in 2026 it gives 4 of the 8 third-place matchups wrong. The table needs replacing with Annex C of the tournament regulations.
- Forecasts are model estimates, not facts. Intervals reflect Monte Carlo noise only, not uncertainty in the model parameters.
- Group tiebreakers stop at points, goal difference and goals scored; fair-play (card) tiebreakers are not simulated.
- Squad features are only as good as the scraped and enriched squad data.
- The example match log is one sampled tournament, not every possible knockout path.
- Positive expected value is not guaranteed profit, and arbitrage only holds if every leg fills at the quoted price. Market prices and liquidity change quickly.
- This project does not check whether betting or prediction-market trading is legal where you are. That is your responsibility.
