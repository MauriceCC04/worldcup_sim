from __future__ import annotations

"""End-to-end Polymarket analysis for World Cup model outputs.

This is read-only. It discovers configured Polymarket events, reads CLOB books,
aligns buyable YES prices with the repository's model probabilities, and exports
positive-EV and buy-all-outcomes arbitrage rows. It never places orders.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from expected_value import compute_expected_value_rows
from model_probability_loader import load_model_probabilities
from odds_normalization import load_aliases, utc_now_iso
from polymarket_api import (
    PolymarketClient,
    find_prediction_market_arbitrage,
    flatten_polymarket_events,
    load_saved_polymarket_payload,
    token_ids_from_events,
)
from staking import BettingConstraints

LOGGER = logging.getLogger("run_polymarket_analysis")

DEFAULT_CONFIG: dict[str, Any] = {
    "api_provider": "polymarket",
    "gamma_base_url": "https://gamma-api.polymarket.com",
    "clob_base_url": "https://clob.polymarket.com",
    "bankroll": 1000.0,
    "markets": [
        {
            "slug": "[Ask user: provide Polymarket event slug for the World Cup winner market]",
            "market_key": "outrights",
            "outcome_map": {},
            "question_contains": None,
        }
    ],
    "staking": {
        "stake_method": "fractional_kelly",
        "kelly_fraction": 0.25,
        "flat_stake": 10.0,
        "edge_stake_multiplier": 100.0,
        "max_stake_per_bet": 50.0,
        "max_exposure_per_event": 100.0,
        "max_total_exposure": 250.0,
        "min_edge": 0.02,
        "min_ev": 0.0,
        "min_decimal_odds": 1.01,
    },
    "arbitrage": {
        "bankroll": 1000.0,
        "min_arb_margin": 0.0,
        "required_outcomes_by_market": {"outrights": 48, "h2h": 3},
    },
    "min_top_ask_cost": 5.0,
    "max_snapshot_age_seconds": 300.0,
    "include_stale": False,
    "include_knockout_match_log": False,
    "jurisdiction_note": "[Ask user: specify region/jurisdiction and legal constraints]",
}


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return dict(DEFAULT_CONFIG)
    p = Path(path)
    if not p.exists():
        LOGGER.warning("Config file %s not found; using defaults", p)
        return dict(DEFAULT_CONFIG)
    return deep_update(DEFAULT_CONFIG, json.loads(p.read_text(encoding="utf-8")))


def build_constraints(config: dict[str, Any], bankroll_override: float | None) -> BettingConstraints:
    staking_cfg = dict(config.get("staking", {}))
    bankroll = float(bankroll_override if bankroll_override is not None else config.get("bankroll", 1000.0))
    return BettingConstraints(bankroll=bankroll, **staking_cfg)


def compact_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "opportunity_type",
        "event_name",
        "market_question",
        "market_key",
        "outcome",
        "bookmaker",
        "token_id",
        "best_ask_price",
        "best_bid_price",
        "spread",
        "top_ask_cost",
        "decimal_odds",
        "p_model",
        "implied_probability",
        "no_vig_implied_probability",
        "edge",
        "no_vig_edge",
        "expected_value",
        "expected_roi",
        "arbitrage_margin",
        "recommended_stake",
        "expected_profit",
        "guaranteed_profit",
        "guaranteed_roi",
        "timestamp",
        "warning_flags",
        "risk_note",
    ]
    present = [c for c in columns if c in df.columns]
    return df[present]


def write_outputs(opportunities: pd.DataFrame, csv_path: str | Path, json_path: str | Path) -> None:
    csv_p = Path(csv_path)
    json_p = Path(json_path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.parent.mkdir(parents=True, exist_ok=True)
    out = compact_columns(opportunities)
    out.to_csv(csv_p, index=False)
    out.to_json(json_p, orient="records", indent=2)
    LOGGER.info("Wrote %s rows to %s and %s", len(out), csv_p, json_p)


def fetch_or_load_polymarket(config: dict[str, Any], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    if args.raw_polymarket_json:
        all_events: list[dict[str, Any]] = []
        all_books: dict[str, dict[str, Any]] = {}
        for path in args.raw_polymarket_json:
            events, books = load_saved_polymarket_payload(path)
            all_events.extend(events)
            all_books.update(books)
        return all_events, all_books, utc_now_iso()

    if not args.fetch_polymarket:
        raise SystemExit("No Polymarket data provided. Pass --raw-polymarket-json or --fetch-polymarket.")

    client = PolymarketClient(
        gamma_base_url=str(config.get("gamma_base_url", "https://gamma-api.polymarket.com")),
        clob_base_url=str(config.get("clob_base_url", "https://clob.polymarket.com")),
        raw_dir=args.raw_dir,
        min_seconds_between_requests=float(config.get("min_seconds_between_requests", 0.25)),
    )
    events: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for market_cfg in config.get("markets", []):
        slug = str(market_cfg["slug"])
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        LOGGER.info("Fetching Polymarket event slug %s", slug)
        events.extend(client.fetch_event_by_slug(slug))
    token_ids = token_ids_from_events(events, config.get("markets", []))
    LOGGER.info("Fetching %s Polymarket CLOB order books", len(token_ids))
    books_by_token = client.fetch_books(token_ids)
    client.save_raw_payload({"events": events, "books_by_token": books_by_token}, "polymarket_worldcup")
    return events, books_by_token, utc_now_iso()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Polymarket World Cup markets for model EV and prediction-market arbitrage.")
    parser.add_argument("--config", default="configs/polymarket_config.json")
    parser.add_argument("--predictions", default="outputs/worldcup2026_predictions.csv")
    parser.add_argument("--metadata", default="outputs/worldcup2026_predictions.csv.metadata.json")
    parser.add_argument("--match-log", default="outputs/worldcup2026_transition_match_log_example.csv")
    parser.add_argument("--aliases", default="data/name_aliases.csv")
    parser.add_argument("--raw-polymarket-json", nargs="*", help="Saved Polymarket payload JSON files")
    parser.add_argument("--fetch-polymarket", action="store_true", help="Call public Polymarket Gamma/CLOB APIs")
    parser.add_argument("--raw-dir", default="outputs/raw_polymarket")
    parser.add_argument("--out-csv", default="outputs/polymarket_opportunities.csv")
    parser.add_argument("--out-json", default="outputs/polymarket_opportunities.json")
    parser.add_argument("--bankroll", type=float, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper()), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    constraints = build_constraints(config, args.bankroll)
    aliases = load_aliases(args.aliases)

    events, books_by_token, fetched_at = fetch_or_load_polymarket(config, args)
    poly_rows = flatten_polymarket_events(
        events,
        market_configs=config.get("markets", []),
        books_by_token=books_by_token,
        aliases=aliases,
        fetched_at=fetched_at,
        min_top_ask_cost=float(config.get("min_top_ask_cost", 0.0)),
        max_snapshot_age_seconds=config.get("max_snapshot_age_seconds", 300.0),
    )
    LOGGER.info("Loaded %d normalized Polymarket rows", len(poly_rows))

    model_probs = load_model_probabilities(
        predictions_path=args.predictions,
        metadata_path=args.metadata,
        match_log_path=args.match_log,
        aliases_path=args.aliases,
        include_match_log=True,
        include_knockout_match_log=bool(config.get("include_knockout_match_log", False)),
    )
    LOGGER.info("Loaded %d model probability rows", len(model_probs))

    ev = compute_expected_value_rows(
        model_probs,
        poly_rows,
        constraints=constraints,
        include_stale=bool(config.get("include_stale", False)),
        allowed_markets={str(m.get("market_key", "outrights")) for m in config.get("markets", [])},
    )
    if not ev.empty:
        ev["opportunity_type"] = "polymarket_positive_ev"
        ev["risk_note"] = "positive EV on Polymarket is model-dependent and requires fill at or below best ask"

    arb_cfg = dict(config.get("arbitrage", {}))
    arbs = find_prediction_market_arbitrage(
        poly_rows,
        bankroll=float(arb_cfg.get("bankroll", config.get("bankroll", 1000.0))),
        min_margin=float(arb_cfg.get("min_arb_margin", 0.0)),
        required_outcomes_by_market=arb_cfg.get("required_outcomes_by_market", {}),
        include_stale=bool(config.get("include_stale", False)),
    )

    opportunities = pd.concat([arbs, ev], ignore_index=True, sort=False)
    if not opportunities.empty:
        if "timestamp" not in opportunities.columns:
            opportunities["timestamp"] = pd.NA
        for fallback in ["market_last_update", "fetched_at"]:
            if fallback in opportunities.columns:
                opportunities["timestamp"] = opportunities["timestamp"].fillna(opportunities[fallback])
        sort_cols = [c for c in ["guaranteed_roi", "expected_profit", "expected_roi", "edge"] if c in opportunities.columns]
        opportunities = opportunities.sort_values(sort_cols, ascending=False, na_position="last").reset_index(drop=True)

    write_outputs(opportunities, args.out_csv, args.out_json)
    preview = compact_columns(opportunities).head(20)
    if preview.empty:
        print("No Polymarket arbitrage or positive-EV opportunities found under the current filters.")
    else:
        with pd.option_context("display.max_columns", 60, "display.width", 240):
            print(preview.to_string(index=False))
    print("\nSafety: analytical output only. No order placement. Comply with local law, age requirements, Polymarket rules, and market-resolution terms.")


if __name__ == "__main__":
    main()
