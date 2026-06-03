from __future__ import annotations

"""End-to-end betting-market analysis for World Cup model outputs.

This script fetches or loads bookmaker odds, aligns them to the repository's
model-implied probabilities, reports pure arbitrage and positive-EV bets, and
exports CSV/JSON.  It does not place bets.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from arbitrage import find_arbitrage_opportunities
from expected_value import compute_expected_value_rows
from model_probability_loader import load_model_probabilities
from odds_api import TheOddsAPIClient, load_saved_odds_payload
from odds_normalization import add_bookmaker_implied_probabilities, flatten_the_odds_api_response, load_aliases, utc_now_iso
from staking import BettingConstraints

LOGGER = logging.getLogger("run_betting_analysis")

DEFAULT_CONFIG: dict[str, Any] = {
    "api_provider": "the_odds_api",
    "api_key_env": "ODDS_API_KEY",
    "requests": [
        {
            "name": "world_cup_matches",
            "sport_key": "[Ask user: specify The Odds API sport key for World Cup match markets]",
            "regions": "eu,uk",
            "bookmakers": None,
            "markets": "h2h",
            "odds_format": "decimal",
        },
        {
            "name": "world_cup_outrights",
            "sport_key": "[Ask user: specify The Odds API sport key for World Cup outright winner market]",
            "regions": "eu,uk",
            "bookmakers": None,
            "markets": "outrights",
            "odds_format": "decimal",
        },
    ],
    "bankroll": 1000.0,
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
        "required_outcomes_by_market": {"h2h": 3, "outrights": 48},
    },
    "max_odds_age_minutes": 30.0,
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
    user_cfg = json.loads(p.read_text(encoding="utf-8"))
    return deep_update(DEFAULT_CONFIG, user_cfg)


def build_constraints(config: dict[str, Any], args: argparse.Namespace) -> BettingConstraints:
    staking_cfg = dict(config.get("staking", {}))
    bankroll = float(args.bankroll if args.bankroll is not None else config.get("bankroll", 1000.0))
    return BettingConstraints(bankroll=bankroll, **staking_cfg)


def load_or_fetch_odds(config: dict[str, Any], args: argparse.Namespace) -> tuple[list[dict[str, Any]], str]:
    if args.raw_odds_json:
        payloads: list[dict[str, Any]] = []
        for p in args.raw_odds_json:
            payloads.extend(load_saved_odds_payload(p))
        return payloads, utc_now_iso()

    if not args.fetch_odds:
        raise SystemExit("No odds provided. Pass --raw-odds-json saved_response.json or --fetch-odds to call the API.")

    client = TheOddsAPIClient(
        api_key_env=str(config.get("api_key_env", "ODDS_API_KEY")),
        raw_dir=args.raw_dir,
        min_seconds_between_requests=float(config.get("min_seconds_between_requests", 1.0)),
    )
    payloads = []
    fetched_at = utc_now_iso()
    for req in config.get("requests", []):
        LOGGER.info("Fetching odds request %s", req.get("name", req.get("sport_key")))
        payloads.extend(
            client.fetch_odds(
                sport_key=str(req["sport_key"]),
                regions=req.get("regions"),
                bookmakers=req.get("bookmakers"),
                markets=str(req.get("markets", "h2h")),
                odds_format=str(req.get("odds_format", "decimal")),
                commence_time_from=req.get("commence_time_from"),
                commence_time_to=req.get("commence_time_to"),
                include_links=bool(req.get("include_links", False)),
                include_sids=bool(req.get("include_sids", False)),
                include_bet_limits=bool(req.get("include_bet_limits", False)),
            )
        )
    return payloads, fetched_at


def compact_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "opportunity_type",
        "event_name",
        "market_key",
        "outcome",
        "bookmaker",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze World Cup betting odds for arbitrage and model-based EV.")
    parser.add_argument("--config", default="configs/betting_config.example.json")
    parser.add_argument("--predictions", default="outputs/worldcup2026_predictions.csv")
    parser.add_argument("--metadata", default="outputs/worldcup2026_predictions.csv.metadata.json")
    parser.add_argument("--match-log", default="outputs/worldcup2026_transition_match_log_example.csv")
    parser.add_argument("--aliases", default="data/name_aliases.csv")
    parser.add_argument("--raw-odds-json", nargs="*", help="Saved The Odds API response JSON files")
    parser.add_argument("--fetch-odds", action="store_true", help="Call the configured odds API. This may consume quota.")
    parser.add_argument("--raw-dir", default="outputs/raw_odds")
    parser.add_argument("--out-csv", default="outputs/betting_opportunities.csv")
    parser.add_argument("--out-json", default="outputs/betting_opportunities.json")
    parser.add_argument("--bankroll", type=float, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper()), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    constraints = build_constraints(config, args)

    aliases = load_aliases(args.aliases)
    raw_events, fetched_at = load_or_fetch_odds(config, args)
    odds = flatten_the_odds_api_response(
        raw_events,
        fetched_at=fetched_at,
        odds_format="decimal",
        aliases=aliases,
        max_age_minutes=float(config.get("max_odds_age_minutes", 30.0)),
    )
    odds = add_bookmaker_implied_probabilities(odds)
    LOGGER.info("Loaded %d normalized odds rows across %d events", len(odds), odds["event_id"].nunique() if not odds.empty else 0)

    model_probs = load_model_probabilities(
        predictions_path=args.predictions,
        metadata_path=args.metadata,
        match_log_path=args.match_log,
        aliases_path=args.aliases,
        include_match_log=True,
        include_knockout_match_log=bool(config.get("include_knockout_match_log", False)),
    )
    LOGGER.info("Loaded %d model probability rows", len(model_probs))

    arb_cfg = dict(config.get("arbitrage", {}))
    arbs = find_arbitrage_opportunities(
        odds,
        bankroll=float(arb_cfg.get("bankroll", config.get("bankroll", 1000.0))),
        min_arb_margin=float(arb_cfg.get("min_arb_margin", 0.0)),
        include_stale=bool(config.get("include_stale", False)),
        required_outcomes_by_market=arb_cfg.get("required_outcomes_by_market", {"h2h": 3}),
    )
    ev = compute_expected_value_rows(
        model_probs,
        odds,
        constraints=constraints,
        include_stale=bool(config.get("include_stale", False)),
        allowed_markets={"h2h", "outrights"},
    )

    opportunities = pd.concat([arbs, ev], ignore_index=True, sort=False)
    if not opportunities.empty:
        if "timestamp" not in opportunities.columns:
            opportunities["timestamp"] = pd.NA
        for fallback_col in ["market_last_update", "bookmaker_last_update", "fetched_at"]:
            if fallback_col in opportunities.columns:
                opportunities["timestamp"] = opportunities["timestamp"].fillna(opportunities[fallback_col])
        opportunities = opportunities.sort_values(
            [c for c in ["guaranteed_roi", "expected_profit", "expected_roi", "edge"] if c in opportunities.columns],
            ascending=False,
            na_position="last",
        ).reset_index(drop=True)
    write_outputs(opportunities, args.out_csv, args.out_json)

    preview = compact_columns(opportunities).head(20)
    if preview.empty:
        print("No arbitrage or positive-EV opportunities found under the current filters.")
    else:
        with pd.option_context("display.max_columns", 50, "display.width", 220):
            print(preview.to_string(index=False))

    print("\nSafety: analytical output only. Do not place bets automatically. Comply with local law, age requirements, and betting-site terms.")


if __name__ == "__main__":
    main()
