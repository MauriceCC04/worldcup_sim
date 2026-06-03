from __future__ import annotations

"""Normalize bookmaker odds into a model-comparable tabular schema.

The functions here are intentionally provider-light.  The production fetcher in
``odds_api.py`` targets The Odds API, but downstream arbitrage / EV code should
only depend on the normalized DataFrame columns documented below.
"""

from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping
import re

import pandas as pd

DRAW_NAMES = {"draw", "tie", "x"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc_timestamp(value: Any) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_text(value: Any) -> str:
    """Return a lower-case alphanumeric key for names and market labels."""
    text = str(value or "").strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_aliases(path: str | Path | None) -> dict[str, str]:
    """Load source,target aliases using the repository's data/name_aliases.csv schema."""
    aliases: dict[str, str] = {"draw": "Draw", "tie": "Draw", "x": "Draw"}
    if not path:
        return aliases
    alias_path = Path(path)
    if not alias_path.exists():
        return aliases
    df = pd.read_csv(alias_path)
    if not {"source", "target"}.issubset(df.columns):
        raise ValueError(f"Alias file {alias_path} must contain source,target columns")
    for _, row in df.iterrows():
        source = str(row["source"]).strip()
        target = str(row["target"]).strip()
        if source and target:
            aliases[normalize_text(source)] = target
            aliases[normalize_text(target)] = target
    return aliases


def canonical_name(name: Any, aliases: Mapping[str, str] | None = None) -> str:
    text = str(name or "").strip()
    if not text:
        return ""
    key = normalize_text(text)
    if key in DRAW_NAMES:
        return "Draw"
    if aliases and key in aliases:
        return aliases[key]
    return text


def pair_key(team_a: Any, team_b: Any, aliases: Mapping[str, str] | None = None) -> str:
    a = canonical_name(team_a, aliases)
    b = canonical_name(team_b, aliases)
    return "||".join(sorted([normalize_text(a), normalize_text(b)]))


def odds_to_decimal(price: Any, odds_format: str | None = None) -> float:
    """Convert decimal, American, or fractional odds to decimal odds.

    ``odds_format`` may be ``decimal``, ``american``, ``fractional`` or None.
    When None, strings containing '/' are treated as fractional; numeric values
    with absolute value >= 100 and not already plausible decimal odds are treated
    as American.  The live fetcher requests decimal odds, so this heuristic is a
    safety net for imported/saved bookmaker files.
    """
    if price is None or (isinstance(price, float) and pd.isna(price)):
        raise ValueError("missing odds price")
    fmt = (odds_format or "").lower().strip()
    if isinstance(price, str):
        raw = price.strip()
        if not raw:
            raise ValueError("empty odds price")
        if fmt in {"fractional", "fraction"} or "/" in raw:
            frac = Fraction(raw)
            dec = 1.0 + float(frac)
            if dec <= 1.0:
                raise ValueError(f"invalid fractional odds {price!r}")
            return dec
        price_value = float(raw)
    else:
        price_value = float(price)

    if fmt == "american" or (fmt == "" and abs(price_value) >= 100 and price_value % 1 == 0):
        if price_value > 0:
            return 1.0 + price_value / 100.0
        if price_value < 0:
            return 1.0 + 100.0 / abs(price_value)
        raise ValueError("American odds cannot be zero")

    dec = float(price_value)
    if dec <= 1.0:
        raise ValueError(f"decimal odds must be > 1.0, got {price!r}")
    return dec


def infer_market_type(market_key: str, n_outcomes: int | None = None) -> str:
    key = str(market_key or "").lower()
    if key in {"outrights", "outrights_lay"}:
        return "tournament_winner"
    if key in {"h2h", "moneyline"}:
        if n_outcomes == 3:
            return "match_winner_3way"
        if n_outcomes == 2:
            return "match_winner_2way"
        return "match_winner"
    if key in {"h2h_lay"}:
        return "exchange_lay"
    if "winner" in key and "group" in key:
        return "group_winner"
    return key or "unknown"


def is_stale(last_update: Any, fetched_at: Any, max_age_minutes: float) -> bool:
    last_dt = parse_utc_timestamp(last_update)
    fetched_dt = parse_utc_timestamp(fetched_at) or datetime.now(timezone.utc)
    if last_dt is None:
        return True
    age_minutes = (fetched_dt - last_dt).total_seconds() / 60.0
    return age_minutes > float(max_age_minutes)


def flatten_the_odds_api_response(
    events: list[dict[str, Any]],
    *,
    fetched_at: str | None = None,
    odds_format: str = "decimal",
    aliases: Mapping[str, str] | None = None,
    max_age_minutes: float = 30.0,
) -> pd.DataFrame:
    """Flatten The Odds API event JSON into one row per bookmaker outcome."""
    rows: list[dict[str, Any]] = []
    fetched = fetched_at or utc_now_iso()
    for event in events or []:
        event_id = str(event.get("id", "")).strip()
        sport_key = event.get("sport_key")
        commence_time = event.get("commence_time")
        home_team = canonical_name(event.get("home_team"), aliases)
        away_team = canonical_name(event.get("away_team"), aliases)
        if home_team and away_team:
            event_name = f"{away_team} vs {home_team}"
            event_pair_key = pair_key(home_team, away_team, aliases)
        else:
            event_name = str(event.get("sport_title") or event_id or "outright market")
            event_pair_key = ""

        for book in event.get("bookmakers", []) or []:
            bookmaker_key = str(book.get("key", "")).strip()
            bookmaker = str(book.get("title") or bookmaker_key).strip()
            last_update = book.get("last_update")
            stale = is_stale(last_update, fetched, max_age_minutes)
            for market in book.get("markets", []) or []:
                market_key = str(market.get("key", "")).strip()
                market_last_update = market.get("last_update") or last_update
                market_stale = is_stale(market_last_update, fetched, max_age_minutes)
                outcomes = market.get("outcomes", []) or []
                market_type = infer_market_type(market_key, len(outcomes))
                for outcome in outcomes:
                    try:
                        dec = odds_to_decimal(outcome.get("price"), odds_format=odds_format)
                    except Exception as exc:
                        rows.append(
                            {
                                "event_id": event_id,
                                "sport_key": sport_key,
                                "event_name": event_name,
                                "commence_time": commence_time,
                                "home_team": home_team,
                                "away_team": away_team,
                                "team_pair_key": event_pair_key,
                                "bookmaker_key": bookmaker_key,
                                "bookmaker": bookmaker,
                                "bookmaker_last_update": last_update,
                                "market_last_update": market_last_update,
                                "market_key": market_key,
                                "market_type": market_type,
                                "outcome": canonical_name(outcome.get("name"), aliases),
                                "outcome_point": outcome.get("point"),
                                "decimal_odds": None,
                                "raw_price": outcome.get("price"),
                                "fetched_at": fetched,
                                "is_stale": True,
                                "warning_flags": f"invalid_odds:{type(exc).__name__}",
                            }
                        )
                        continue
                    flags: list[str] = []
                    if stale or market_stale:
                        flags.append("stale_odds")
                    if outcome.get("name") is None:
                        flags.append("missing_outcome_name")
                    rows.append(
                        {
                            "event_id": event_id,
                            "sport_key": sport_key,
                            "event_name": event_name,
                            "commence_time": commence_time,
                            "home_team": home_team,
                            "away_team": away_team,
                            "team_pair_key": event_pair_key,
                            "bookmaker_key": bookmaker_key,
                            "bookmaker": bookmaker,
                            "bookmaker_last_update": last_update,
                            "market_last_update": market_last_update,
                            "market_key": market_key,
                            "market_type": market_type,
                            "outcome": canonical_name(outcome.get("name"), aliases),
                            "outcome_point": outcome.get("point"),
                            "decimal_odds": dec,
                            "raw_price": outcome.get("price"),
                            "fetched_at": fetched,
                            "is_stale": bool(stale or market_stale),
                            "warning_flags": ";".join(flags),
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "sport_key",
                "event_name",
                "commence_time",
                "home_team",
                "away_team",
                "team_pair_key",
                "bookmaker_key",
                "bookmaker",
                "bookmaker_last_update",
                "market_last_update",
                "market_key",
                "market_type",
                "outcome",
                "outcome_point",
                "decimal_odds",
                "raw_price",
                "fetched_at",
                "is_stale",
                "warning_flags",
            ]
        )
    return df


def add_bookmaker_implied_probabilities(odds: pd.DataFrame) -> pd.DataFrame:
    """Add implied, no-vig implied, and overround columns per bookmaker market."""
    if odds.empty:
        return odds.copy()
    df = odds.copy()
    df["decimal_odds"] = pd.to_numeric(df["decimal_odds"], errors="coerce")
    df["implied_probability"] = 1.0 / df["decimal_odds"]
    group_cols = ["event_id", "bookmaker_key", "market_key"]
    df["bookmaker_overround"] = df.groupby(group_cols)["implied_probability"].transform("sum")
    df["no_vig_implied_probability"] = df["implied_probability"] / df["bookmaker_overround"]
    return df


def validate_probability_groups(
    probs: pd.DataFrame,
    *,
    group_cols: list[str],
    probability_col: str,
    tolerance: float = 1e-6,
) -> pd.DataFrame:
    """Return groups whose probabilities do not sum to one within tolerance."""
    if probs.empty:
        return pd.DataFrame(columns=group_cols + ["probability_sum", "abs_error"])
    sums = probs.groupby(group_cols, dropna=False)[probability_col].sum().reset_index(name="probability_sum")
    sums["abs_error"] = (sums["probability_sum"] - 1.0).abs()
    return sums[sums["abs_error"] > tolerance].sort_values("abs_error", ascending=False)
