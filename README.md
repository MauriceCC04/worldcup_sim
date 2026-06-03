# World Cup Predictor

A reproducible Python project for forecasting the 2026 FIFA World Cup with:

- historical international-match results,
- time-aware model selection,
- calibrated expected-goals and W/D/L probabilities,
- real World Cup squad ingestion,
- optional player-performance, market-value, club-rating, lineup and injury enrichment,
- Monte Carlo tournament simulation,
- calibration plots and historical World Cup backtests.

The project is designed to be CSV-first. Public scrapers are included where practical, but the modeling pipeline can also use paid/private football data exports without code changes.

---

## Project layout

```text
worldcup_predictor/
├── data/
│   ├── teams_2026_seed.csv
│   ├── name_aliases.csv
│   ├── external/
│   │   ├── README.md
│   │   ├── player_performance_template.csv
│   │   ├── player_market_values_template.csv
│   │   ├── projected_lineups_template.csv
│   │   ├── club_ratings_template.csv
│   │   └── club_aliases.csv
├── models/
├── outputs/
├── reports/
├── src/
│   ├── fetch_real_worldcup_squads.py
│   ├── fetch_clubelo_ratings.py
│   ├── import_statsbomb_open_data.py
│   ├── enrich_player_pool.py
│   ├── build_squad_features.py
│   ├── model_selection.py
│   ├── simulate_worldcup2026.py
│   ├── plot_calibration.py
│   ├── backtest_tournaments.py
│   ├── scenario_analysis.py
│   └── run_real_squad_pipeline.py
├── requirements.txt
└── Makefile
```

Generated files are written to `data/`, `models/`, `outputs/`, and `reports/`. Those folders are intentionally kept separate from source code.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, if Python has certificate errors while downloading data, run:

```bash
open "/Applications/Python 3.14/Install Certificates.command"
```

or use `curl` to download the file manually.

---

## Data-source strategy

The built-in data sources are intentionally split by reliability:

### Core public sources

1. **International match results**
   - Downloaded by `src/download_results.py` from the public `martj42/international_results` results CSV.
   - Used to train the expected-goals and W/D/L model.

2. **World Cup squad lists**
   - Fetched by `src/fetch_real_worldcup_squads.py` from the public World Cup squads page.
   - Produces the roster-level facts: team, player, position, club, age, caps and international goals.

3. **Club strength ratings**
   - Fetched by `src/fetch_clubelo_ratings.py` from ClubElo's public API.
   - Adds `club_elo` for roster players' clubs when names can be matched.

4. **StatsBomb Open Data**
   - Imported by `src/import_statsbomb_open_data.py` from a local clone/download of the StatsBomb Open Data repository.
   - Adds genuine event-data features such as xG, shots, key passes, tackles, interceptions and clearances for players covered by that open dataset.

### Optional user-provided sources

The model can also use CSV exports from sources such as FBref/soccerdata, Transfermarkt-style market values, paid data providers, or hand-curated projected lineups.

Put those files in `data/external/` using these names:

```text
data/external/player_performance.csv
data/external/player_market_values.csv
data/external/projected_lineups.csv
data/external/club_ratings.csv
```

Templates are provided in `data/external/*_template.csv`.

---

## Fastest full pipeline

This command fetches squads, optionally fetches ClubElo ratings, enriches players, builds squad features, trains the model, simulates the tournament, and creates calibration outputs:

```bash
python src/run_real_squad_pipeline.py \
  --sims 100000 \
  --strict-squads \
  --fetch-clubelo \
  --plot-calibration
```

Outputs:

```text
data/player_pool_raw.csv
data/player_pool_real.csv
data/player_pool_enriched.csv
data/team_squad_features.csv
models/selected/
outputs/worldcup2026_predictions.csv
outputs/normalized_players.csv
outputs/calibration/
reports/squad_validation.csv
reports/player_data_enrichment_report.csv
```

If ClubElo names do not match roster club names, edit:

```text
data/external/club_aliases.csv
```

and rerun the pipeline.

---

## Recommended enriched-data workflow

### 1. Fetch real squads

```bash
python src/fetch_real_worldcup_squads.py \
  --url https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads \
  --out data/player_pool_real.csv \
  --raw-out data/player_pool_raw.csv \
  --injuries-out data/injuries_suspensions.csv \
  --validation-out reports/squad_validation.csv \
  --aliases data/name_aliases.csv \
  --trim-overfull-squads \
  --strict
```

### 2. Fetch ClubElo club ratings

```bash
python src/fetch_clubelo_ratings.py \
  --players data/player_pool_real.csv \
  --out data/external/club_ratings.csv \
  --club-aliases data/external/club_aliases.csv \
  --date 2026-06-01
```

### 3. Optionally import StatsBomb Open Data

Using a local clone/download:

```bash
python src/import_statsbomb_open_data.py \
  --data-dir path/to/statsbomb-open-data/data \
  --competition "FIFA World Cup" \
  --out data/external/player_performance_statsbomb.csv
```

Or let the script download the repository zip:

```bash
python src/import_statsbomb_open_data.py \
  --download \
  --competition "FIFA World Cup" \
  --out data/external/player_performance_statsbomb.csv
```

You can then pass the StatsBomb aggregate as a performance source during enrichment.

### 4. Add richer private/public exports if available

Copy templates to active filenames:

```bash
cp data/external/player_performance_template.csv data/external/player_performance.csv
cp data/external/player_market_values_template.csv data/external/player_market_values.csv
cp data/external/projected_lineups_template.csv data/external/projected_lineups.csv
```

Replace the example rows with real values from your chosen sources.

Useful columns for `player_performance.csv`:

```text
team, player, club_minutes, top5_league_minutes, champions_league_minutes,
xg, xa, goals, assists, shots, key_passes, tackles, interceptions,
clearances, aerials_won, save_pct, goals_prevented, set_piece_xg, player_rating
```

Useful columns for `player_market_values.csv`:

```text
team, player, market_value_eur
```

Useful columns for `projected_lineups.csv`:

```text
team, player, projected_starter, starter_confidence, position
```

### 5. Enrich the player pool

With ClubElo only:

```bash
python src/enrich_player_pool.py \
  --base data/player_pool_real.csv \
  --out data/player_pool_enriched.csv \
  --aliases data/name_aliases.csv \
  --club-ratings data/external/club_ratings.csv \
  --report reports/player_data_enrichment_report.csv
```

With all sources:

```bash
python src/enrich_player_pool.py \
  --base data/player_pool_real.csv \
  --out data/player_pool_enriched.csv \
  --aliases data/name_aliases.csv \
  --performance data/external/player_performance.csv \
  --market-values data/external/player_market_values.csv \
  --club-ratings data/external/club_ratings.csv \
  --lineups data/external/projected_lineups.csv \
  --report reports/player_data_enrichment_report.csv
```

If you use StatsBomb as the performance source:

```bash
python src/enrich_player_pool.py \
  --base data/player_pool_real.csv \
  --out data/player_pool_enriched.csv \
  --aliases data/name_aliases.csv \
  --performance data/external/player_performance_statsbomb.csv \
  --club-ratings data/external/club_ratings.csv \
  --report reports/player_data_enrichment_report.csv
```

### 6. Build team-level squad features

```bash
python src/build_squad_features.py \
  --players data/player_pool_enriched.csv \
  --injuries data/injuries_suspensions.csv \
  --teams data/teams_2026_seed.csv \
  --aliases data/name_aliases.csv \
  --out data/team_squad_features.csv \
  --write-normalized-players outputs/normalized_players.csv \
  --strict-coverage
```

### 7. Train and select the model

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
  --squad-features data/team_squad_features.csv \
  --download-if-missing
```

### 8. Simulate the World Cup

```bash
python src/transition_worldcup2026_prod.py \
  --sims 100000 \
  --seed 7 \
  --model-dir models/selected \
  --out outputs/worldcup2026_predictions.csv
```

### 9. Generate calibration plots

```bash
python src/plot_calibration.py \
  --oof models/selected/oof_wdl_predictions.csv \
  --out-dir outputs/calibration
```

### 10. Backtest historical World Cups

```bash
python src/backtest_tournaments.py \
  --matches data/results.csv \
  --aliases data/name_aliases.csv \
  --years 2014 2018 2022 \
  --since 2002-01-01 \
  --sims 50000 \
  --models-root models/backtests \
  --out-dir outputs/backtests \
  --selection-mode diverse \
  --selection-score combined \
  --ensemble-method weighted
```

---

## Inspect outputs

Top 25 title probabilities:

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("outputs/worldcup2026_predictions.csv")
cols = ["team", "p_reach_r32", "p_reach_r16", "p_reach_qf", "p_reach_sf", "p_reach_final", "p_champion"]
print(df[cols].sort_values("p_champion", ascending=False).head(25).to_string(index=False))
PY
```

Single-match inspection:

```bash
python src/inspect_match_prediction.py Spain Brazil --model-dir models/selected --stage knockout
```

Backtest summary:

```bash
python - <<'PY'
import pandas as pd
print(pd.read_csv("outputs/backtests/backtest_summary.csv").to_string(index=False))
PY
```

Calibration summary:

```bash
python - <<'PY'
import pandas as pd
print(pd.read_csv("outputs/calibration/calibration_summary.csv").to_string(index=False))
PY
```

---

## Scenario analysis

Brazil wins its group:

```bash
python src/scenario_analysis.py \
  --model-dir models/selected \
  --team Brazil \
  --condition-group-winner \
  --sims 30000 \
  --out outputs/scenarios/brazil_group_winner.csv
```

France finishes second in its group:

```bash
python src/scenario_analysis.py \
  --model-dir models/selected \
  --team France \
  --condition-group-runner-up \
  --sims 30000 \
  --out outputs/scenarios/france_group_runner_up.csv
```

---

## Makefile shortcuts

```bash
make install
make fetch-squads
make fetch-clubelo
make enrich
make build-features
make train
make simulate SIMS=100000
make calibrate
make backtest
```

Full one-command run:

```bash
make all SIMS=100000
```

---

## Notes on data quality

The project can run from public roster data alone, but the best probabilities require replacing missing/proxy player fields with real data.

Most valuable upgrades:

1. actual club minutes and competitions played,
2. market values,
3. projected starting lineups,
4. injuries/suspensions and minutes restrictions,
5. attacking metrics such as xG, xA, shots and key passes,
6. defensive metrics such as tackles, interceptions, clearances and aerials won,
7. goalkeeper metrics such as save percentage and post-shot xG minus goals allowed.

The enrichment report tells you how many players were matched from each source. Low match coverage means the model is still relying heavily on roster facts and proxy values.

---

## Recommended reporting standard

When presenting final probabilities, include:

- model-selection report,
- calibration summary,
- backtest summary,
- squad enrichment coverage,
- number of simulations,
- whether player performance and market-value data were real, proxy, or missing.

This makes the predictions auditable instead of just producing a table of winners.


---

## Production tournament-rule note

For defensible 2026 runs, use `src/transition_worldcup2026_prod.py`. Provide the official FIFA third-place allocation lookup table with `--third-place-allocation` and add `--strict-third-place-allocation` to fail rather than silently falling back.

The simulator metadata records model-selection metrics, stage-probability total checks, and rule assumptions. The confidence intervals are Monte Carlo sampling intervals only.
