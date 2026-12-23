# Archived 2026 forecast

| File | What it is |
| --- | --- |
| `stage_probabilities_2026-06-03.csv` | The full 48-team forecast, byte-for-byte as committed on 3 June 2026 (`git show 00dd09d:outputs/worldcup2026_transition_predictions.csv`). The tournament began on 11 June. |
| `stage_probabilities_fifa_rank_baseline.csv` | Baseline made afterwards: the same simulator, seed and 100,000 runs with the FIFA-ranking-only model already in the June code. It uses no tournament data. |
| `match_probabilities.csv` | Made afterwards by asking the model files committed on 3 June (`00dd09d`) about the 104 matches that were played. The model was not retrained or updated. |
| `fanduel_winner_odds_2026-06-08.csv` | Title odds published by [Sports Illustrated](https://www.si.com/betting/every-teams-odds-to-win-the-2026-world-cup-spain-set-as-favorites-ahead-of-opening-match) on 8 June 2026. |

A second run later on 3 June produced the top ten in the main README. Its full file was not kept, so the earlier
file is scored. Their title probabilities differ by at most 0.5 points across that top ten.

Results are in `data/tournaments/worldcup_2026_results.csv`, from
[martj42/international_results](https://github.com/martj42/international_results) (CC0). Knockout scores include
extra time; `winner` includes penalty shootouts.
