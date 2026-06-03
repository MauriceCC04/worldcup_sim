PYTHON ?= python
SIMS ?= 100000
THIRD_PLACE_ALLOCATION ?=
STRICT_THIRD_PLACE ?= 0

.PHONY: install fetch-squads fetch-clubelo enrich build-features train simulate calibrate backtest all clean

install:
	$(PYTHON) -m pip install -r requirements.txt

fetch-squads:
	$(PYTHON) src/fetch_real_worldcup_squads.py 		--url https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads 		--out data/player_pool_real.csv 		--raw-out data/player_pool_raw.csv 		--injuries-out data/injuries_suspensions.csv 		--validation-out reports/squad_validation.csv 		--aliases data/name_aliases.csv 		--trim-overfull-squads 		--strict

fetch-clubelo:
	$(PYTHON) src/fetch_clubelo_ratings.py 		--players data/player_pool_real.csv 		--out data/external/club_ratings.csv 		--club-aliases data/external/club_aliases.csv 		--date 2026-06-01

enrich:
	$(PYTHON) src/enrich_player_pool.py 		--base data/player_pool_real.csv 		--out data/player_pool_enriched.csv 		--aliases data/name_aliases.csv 		--performance data/external/player_performance.csv 		--market-values data/external/player_market_values.csv 		--club-ratings data/external/club_ratings.csv 		--lineups data/external/projected_lineups.csv 		--report reports/player_data_enrichment_report.csv

build-features:
	$(PYTHON) src/build_squad_features.py 		--players data/player_pool_enriched.csv 		--injuries data/injuries_suspensions.csv 		--teams data/tournaments/worldcup_2026_groups.csv 		--aliases data/name_aliases.csv 		--out data/team_squad_features.csv 		--write-normalized-players outputs/normalized_players.csv 		--strict-coverage

train:
	$(PYTHON) src/model_selection.py 		--matches data/results.csv 		--out-dir models/selected 		--since 2010-01-01 		--cutoff 2026-06-01 		--aliases data/name_aliases.csv 		--top-k 5 		--selection-mode diverse 		--selection-score combined 		--ensemble-method weighted 		--squad-features data/team_squad_features.csv 		--download-if-missing

simulate:
	$(PYTHON) src/transition_worldcup2026_prod.py 		--sims $(SIMS) 		--seed 7 		--model-dir models/selected 		--out outputs/worldcup2026_predictions.csv 		--example-match-log outputs/worldcup2026_transition_match_log_example.csv 		$(if $(THIRD_PLACE_ALLOCATION),--third-place-allocation $(THIRD_PLACE_ALLOCATION),) 		$(if $(filter 1,true,TRUE,yes,YES,$(STRICT_THIRD_PLACE)),--strict-third-place-allocation,)

calibrate:
	$(PYTHON) src/plot_calibration.py 		--oof models/selected/oof_wdl_predictions.csv 		--out-dir outputs/calibration

backtest:
	$(PYTHON) src/backtest_transition_tournaments_v3.py 		--matches data/results.csv 		--aliases data/name_aliases.csv 		--years 2002 2006 2010 2014 2018 2022 		--since 1998-01-01 		--sims 50000 		--models-root models/transition_backtests_v3 		--out-dir outputs/backtests_transition_v3 		--selection-mode diverse 		--selection-score combined 		--ensemble-method weighted

all:
	$(PYTHON) src/run_real_squad_pipeline.py --sims $(SIMS) --strict-squads --fetch-clubelo --plot-calibration 		$(if $(THIRD_PLACE_ALLOCATION),--third-place-allocation $(THIRD_PLACE_ALLOCATION),) 		$(if $(filter 1,true,TRUE,yes,YES,$(STRICT_THIRD_PLACE)),--strict-third-place-allocation,)

clean:
	rm -rf models outputs reports data/results.csv data/player_pool_raw.csv data/player_pool_real.csv data/player_pool_enriched.csv data/team_squad_features.csv data/injuries_suspensions.csv
