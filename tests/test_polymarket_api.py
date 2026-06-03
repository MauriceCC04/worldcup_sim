from __future__ import annotations

import pandas as pd

from polymarket_api import flatten_polymarket_events, find_prediction_market_arbitrage


def test_flatten_multiside_polymarket_market_to_decimal_odds():
    events = [
        {
            "id": "evt1",
            "slug": "world-cup-winner",
            "title": "2026 World Cup winner",
            "markets": [
                {
                    "id": "m1",
                    "question": "Who will win the 2026 World Cup?",
                    "outcomes": '["Spain", "Brazil"]',
                    "clobTokenIds": '["tok_spain", "tok_brazil"]',
                }
            ],
        }
    ]
    books = {
        "tok_spain": {"asset_id": "tok_spain", "timestamp": "1893456000", "asks": [{"price": "0.20", "size": "100"}], "bids": [{"price": "0.18", "size": "100"}]},
        "tok_brazil": {"asset_id": "tok_brazil", "timestamp": "1893456000", "asks": [{"price": "0.25", "size": "100"}], "bids": [{"price": "0.23", "size": "100"}]},
    }
    rows = flatten_polymarket_events(
        events,
        market_configs=[{"slug": "world-cup-winner", "market_key": "outrights"}],
        books_by_token=books,
        max_snapshot_age_seconds=None,
    )
    assert set(rows["outcome"]) == {"Spain", "Brazil"}
    spain = rows[rows["outcome"] == "Spain"].iloc[0]
    assert spain["best_ask_price"] == 0.20
    assert spain["decimal_odds"] == 5.0
    assert spain["implied_probability"] == 0.20


def test_binary_yes_mapping_skips_no_token():
    events = [
        {
            "id": "evt2",
            "slug": "will-spain-win-world-cup",
            "title": "Will Spain win the 2026 World Cup?",
            "markets": [
                {"id": "m2", "question": "Will Spain win?", "outcomes": '["Yes", "No"]', "clobTokenIds": '["yes_tok", "no_tok"]'}
            ],
        }
    ]
    books = {"yes_tok": {"asset_id": "yes_tok", "timestamp": "1893456000", "asks": [{"price": "0.20", "size": "10"}], "bids": []}}
    rows = flatten_polymarket_events(
        events,
        market_configs=[{"slug": "will-spain-win-world-cup", "market_key": "outrights", "binary_yes_outcome": "Spain"}],
        books_by_token=books,
        max_snapshot_age_seconds=None,
    )
    assert rows["outcome"].tolist() == ["Spain"]


def test_prediction_market_buy_all_arbitrage():
    rows = pd.DataFrame(
        [
            {"event_id": "e", "market_id": "m", "market_key": "h2h", "event_name": "A vs B", "outcome": "A", "best_ask_price": 0.30, "token_id": "a", "is_stale": False},
            {"event_id": "e", "market_id": "m", "market_key": "h2h", "event_name": "A vs B", "outcome": "Draw", "best_ask_price": 0.30, "token_id": "d", "is_stale": False},
            {"event_id": "e", "market_id": "m", "market_key": "h2h", "event_name": "A vs B", "outcome": "B", "best_ask_price": 0.30, "token_id": "b", "is_stale": False},
        ]
    )
    arbs = find_prediction_market_arbitrage(rows, bankroll=90.0, required_outcomes_by_market={"h2h": 3})
    assert len(arbs) == 3
    assert round(float(arbs["arbitrage_margin"].iloc[0]), 6) == 0.1
    assert round(float(arbs["guaranteed_profit"].iloc[0]), 6) == 10.0
