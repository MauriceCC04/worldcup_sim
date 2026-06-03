from __future__ import annotations

import pandas as pd

from arbitrage import find_arbitrage_opportunities
from expected_value import compute_expected_value_rows
from odds_normalization import flatten_the_odds_api_response, load_aliases
from staking import BettingConstraints


def test_arbitrage_and_ev_smoke():
    raw = [
        {
            "id": "m1",
            "sport_key": "soccer_test",
            "commence_time": "2026-06-11T19:00:00Z",
            "home_team": "Mexico",
            "away_team": "South Africa",
            "bookmakers": [
                {
                    "key": "book_a",
                    "title": "Book A",
                    "last_update": "2026-06-03T14:50:00Z",
                    "markets": [{"key": "h2h", "outcomes": [{"name": "Mexico", "price": 2.2}, {"name": "Draw", "price": 4.2}, {"name": "South Africa", "price": 7.0}]}],
                },
                {
                    "key": "book_b",
                    "title": "Book B",
                    "last_update": "2026-06-03T14:50:00Z",
                    "markets": [{"key": "h2h", "outcomes": [{"name": "Mexico", "price": 2.1}, {"name": "Draw", "price": 4.6}, {"name": "South Africa", "price": 8.0}]}],
                },
            ],
        }
    ]
    odds = flatten_the_odds_api_response(raw, fetched_at="2026-06-03T15:00:00Z", aliases=load_aliases(None), max_age_minutes=30)
    arbs = find_arbitrage_opportunities(odds, bankroll=1000, required_outcomes_by_market={"h2h": 3})
    assert not arbs.empty
    assert arbs["guaranteed_profit"].iloc[0] > 0

    model = pd.DataFrame(
        [
            {"model_event_id": "g1", "event_name": "Mexico vs South Africa", "market_key": "h2h", "market_type": "match_winner_3way", "outcome": "Mexico", "p_model": 0.62, "team_pair_key": "mexico||south africa"},
            {"model_event_id": "g1", "event_name": "Mexico vs South Africa", "market_key": "h2h", "market_type": "match_winner_3way", "outcome": "Draw", "p_model": 0.22, "team_pair_key": "mexico||south africa"},
            {"model_event_id": "g1", "event_name": "Mexico vs South Africa", "market_key": "h2h", "market_type": "match_winner_3way", "outcome": "South Africa", "p_model": 0.16, "team_pair_key": "mexico||south africa"},
        ]
    )
    ev = compute_expected_value_rows(model, odds, constraints=BettingConstraints(bankroll=1000, min_edge=0.01))
    assert not ev.empty
    assert (ev["expected_value"] > 0).all()
