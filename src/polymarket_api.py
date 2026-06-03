from __future__ import annotations

"""Read-only Polymarket market-data adapter for betting analysis.

This module intentionally does not create, sign, or post orders. It only:

* discovers configured events/markets through the public Gamma API;
* reads CLOB order books through public endpoints;
* converts buyable YES prices into the same normalized schema used by the
  bookmaker betting-analysis modules.

Polymarket prices are share costs between 0 and 1. Buying a YES share at ask
price c pays 1 USDC if the outcome resolves true and 0 otherwise, so its
sportsbook-style decimal equivalent is 1 / c. EV per 1 USDC of cost is then
p_model / c - 1, equivalent to p_model * decimal_odds - 1.
"""

import ast
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd
import requests

from odds_normalization import canonical_name, normalize_text, pair_key, utc_now_iso

LOGGER = logging.getLogger(__name__)

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"
YES_KEYS = {"yes", "y"}
NO_KEYS = {"no", "n"}


@dataclass(frozen=True)
class PolymarketMarketConfig:
    """Configuration for aligning one Polymarket event/market to model output.

    slug:
        Polymarket event slug from https://polymarket.com/event/<slug>.
    market_key:
        Model-compatible market key, usually ``outrights`` or ``h2h``.
    binary_yes_outcome:
        For binary markets whose outcomes are Yes/No, map YES to this model
        outcome, for example ``Spain`` for "Will Spain win the World Cup?".
        The NO token is skipped by default because it is a complement, not a
        mutually exclusive team outcome.
    home_team, away_team:
        Required for h2h alignment when the Polymarket event is a binary market
        rather than a standard three-way market.
    outcome_map:
        Optional mapping from Polymarket outcome labels to repository/model team
        names. Use this to resolve naming differences or verbose labels.
    question_contains:
        Optional substring filter when a slug returns multiple markets.
    include_no_tokens:
        Include NO token rows. Usually keep false for sports-model comparison;
        a NO token requires mapping to a complementary model probability.
    """

    slug: str
    market_key: str
    binary_yes_outcome: str | None = None
    home_team: str | None = None
    away_team: str | None = None
    outcome_map: Mapping[str, str] | None = None
    question_contains: str | None = None
    include_no_tokens: bool = False

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "PolymarketMarketConfig":
        return cls(
            slug=str(cfg["slug"]),
            market_key=str(cfg.get("market_key", "outrights")),
            binary_yes_outcome=cfg.get("binary_yes_outcome") or cfg.get("model_outcome"),
            home_team=cfg.get("home_team"),
            away_team=cfg.get("away_team"),
            outcome_map=cfg.get("outcome_map") or {},
            question_contains=cfg.get("question_contains"),
            include_no_tokens=bool(cfg.get("include_no_tokens", False)),
        )


class PolymarketClient:
    """Small read-only client for public Polymarket Gamma and CLOB endpoints."""

    def __init__(
        self,
        *,
        gamma_base_url: str = GAMMA_BASE_URL,
        clob_base_url: str = CLOB_BASE_URL,
        raw_dir: str | Path = "outputs/raw_polymarket",
        timeout: float = 20.0,
        min_seconds_between_requests: float = 0.25,
    ) -> None:
        self.gamma_base_url = gamma_base_url.rstrip("/")
        self.clob_base_url = clob_base_url.rstrip("/")
        self.raw_dir = Path(raw_dir)
        self.timeout = float(timeout)
        self.min_seconds_between_requests = float(min_seconds_between_requests)
        self._last_request_at = 0.0
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json", "User-Agent": "worldcup-sim-betting-analysis/1.0"})

    def _sleep_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_seconds_between_requests:
            time.sleep(self.min_seconds_between_requests - elapsed)

    def _request_json(self, method: str, url: str, **kwargs: Any) -> Any:
        self._sleep_for_rate_limit()
        resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
        self._last_request_at = time.monotonic()
        if resp.status_code == 429:
            raise RuntimeError(f"Polymarket API rate limit reached for {url}")
        resp.raise_for_status()
        return resp.json()

    def fetch_event_by_slug(self, slug: str) -> list[dict[str, Any]]:
        """Return Gamma events for a slug; Gamma returns a list for query lookups."""
        url = f"{self.gamma_base_url}/events"
        data = self._request_json("GET", url, params={"slug": slug})
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
        return []

    def fetch_events(self, *, active: bool = True, closed: bool = False, limit: int = 100, offset: int = 0, **params: Any) -> list[dict[str, Any]]:
        url = f"{self.gamma_base_url}/events"
        query = {"active": str(active).lower(), "closed": str(closed).lower(), "limit": limit, "offset": offset}
        query.update({k: v for k, v in params.items() if v is not None})
        data = self._request_json("GET", url, params=query)
        return data if isinstance(data, list) else []

    def fetch_books(self, token_ids: Iterable[str], *, batch_size: int = 250) -> dict[str, dict[str, Any]]:
        """Fetch CLOB order books for token IDs using POST /books."""
        tokens = [str(t) for t in token_ids if str(t).strip()]
        books_by_token: dict[str, dict[str, Any]] = {}
        url = f"{self.clob_base_url}/books"
        for start in range(0, len(tokens), batch_size):
            chunk = tokens[start : start + batch_size]
            payload = [{"token_id": token_id} for token_id in chunk]
            data = self._request_json("POST", url, json=payload)
            if isinstance(data, list):
                for book in data:
                    token_id = str(book.get("asset_id") or book.get("token_id") or "")
                    if token_id:
                        books_by_token[token_id] = book
        return books_by_token

    def save_raw_payload(self, payload: Any, prefix: str) -> Path:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix)[:80] or "polymarket"
        path = self.raw_dir / f"{safe_prefix}_{utc_now_iso().replace(':', '').replace('-', '')}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        LOGGER.info("Stored raw Polymarket payload at %s", path)
        return path


def _jsonish_list(value: Any) -> list[Any]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        # Last-resort split for simple comma-delimited strings.
        return [part.strip().strip('"\'') for part in text.split(",") if part.strip()]
    return []


def _to_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(out):
        return None
    return out


def _book_timestamp_to_iso(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        # Polymarket book timestamps are often epoch seconds or milliseconds.
        raw = float(text)
        if raw > 10_000_000_000:
            raw /= 1000.0
        return datetime.fromtimestamp(raw, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OSError):
        pass
    if text.endswith("Z"):
        return text
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    except ValueError:
        return None


def _best_level(levels: Any, *, want: str) -> tuple[float | None, float | None]:
    parsed = levels if isinstance(levels, list) else []
    candidates: list[tuple[float, float]] = []
    for level in parsed:
        price = _to_float(level.get("price") if isinstance(level, dict) else None)
        size = _to_float(level.get("size") if isinstance(level, dict) else None)
        if price is None or size is None:
            continue
        if 0 < price < 1 and size > 0:
            candidates.append((price, size))
    if not candidates:
        return None, None
    if want == "ask":
        return min(candidates, key=lambda x: x[0])
    return max(candidates, key=lambda x: x[0])


def extract_market_tokens(market: Mapping[str, Any]) -> list[dict[str, str]]:
    """Extract outcome labels and token IDs from a Gamma market object.

    Gamma objects have appeared in multiple shapes over time. This function
    handles common forms: ``tokens`` objects, or paired ``outcomes`` and
    ``clobTokenIds`` arrays serialized either as lists or JSON strings.
    """
    tokens = market.get("tokens")
    out: list[dict[str, str]] = []
    if isinstance(tokens, list):
        for token in tokens:
            if not isinstance(token, Mapping):
                continue
            token_id = str(token.get("token_id") or token.get("tokenId") or token.get("id") or "").strip()
            outcome = str(token.get("outcome") or token.get("name") or token.get("label") or "").strip()
            if token_id and outcome:
                out.append({"outcome": outcome, "token_id": token_id})
        if out:
            return out

    outcomes = _jsonish_list(market.get("outcomes") or market.get("shortOutcomes"))
    token_ids = _jsonish_list(market.get("clobTokenIds") or market.get("clobTokenIDs") or market.get("tokenIds"))
    for outcome, token_id in zip(outcomes, token_ids):
        if str(outcome).strip() and str(token_id).strip():
            out.append({"outcome": str(outcome).strip(), "token_id": str(token_id).strip()})
    return out


def _infer_binary_yes_outcome_from_question(question: str, cfg: PolymarketMarketConfig, aliases: Mapping[str, str] | None) -> str | None:
    """Infer team/outcome from binary questions like 'Will Spain win ...?'."""
    text = str(question or "").strip()
    patterns = [
        r"(?i)^will\s+(.+?)\s+win\s+the\s+2026\s+fifa\s+world\s+cup\??$",
        r"(?i)^will\s+(.+?)\s+win\s+the\s+world\s+cup\??$",
        r"(?i)^will\s+(.+?)\s+win\s+.*world\s+cup.*\??$",
    ]
    inferred: str | None = None
    for pattern in patterns:
        match = re.match(pattern, text)
        if match:
            inferred = match.group(1).strip(" ?")
            break
    if not inferred:
        return None
    if cfg.outcome_map:
        key = normalize_text(inferred)
        inferred = cfg.outcome_map.get(inferred) or cfg.outcome_map.get(key) or inferred
    return canonical_name(inferred, aliases)


def _map_polymarket_outcome(raw_outcome: str, cfg: PolymarketMarketConfig, aliases: Mapping[str, str] | None, question: str = "") -> tuple[str | None, list[str]]:
    flags: list[str] = []
    raw_key = normalize_text(raw_outcome)
    if raw_key in NO_KEYS and not cfg.include_no_tokens:
        return None, ["skipped_no_token"]
    if raw_key in YES_KEYS:
        if cfg.binary_yes_outcome:
            return canonical_name(cfg.binary_yes_outcome, aliases), flags
        inferred = _infer_binary_yes_outcome_from_question(question, cfg, aliases)
        if inferred:
            flags.append("inferred_yes_outcome_from_question")
            return inferred, flags
        flags.append("unmapped_binary_yes_token")
        return None, flags
    if raw_key in NO_KEYS:
        flags.append("included_no_token_requires_complement_probability")
        return canonical_name(f"No: {cfg.binary_yes_outcome or raw_outcome}", aliases), flags

    mapped = None
    if cfg.outcome_map:
        mapped = cfg.outcome_map.get(raw_outcome) or cfg.outcome_map.get(raw_key)
    return canonical_name(mapped or raw_outcome, aliases), flags


def flatten_polymarket_events(
    events: list[dict[str, Any]],
    *,
    market_configs: Iterable[PolymarketMarketConfig | Mapping[str, Any]],
    books_by_token: Mapping[str, Mapping[str, Any]] | None = None,
    aliases: Mapping[str, str] | None = None,
    fetched_at: str | None = None,
    min_top_ask_cost: float = 0.0,
    max_snapshot_age_seconds: float | None = 300.0,
) -> pd.DataFrame:
    """Flatten Polymarket Gamma + CLOB books into normalized odds rows.

    Multiple config entries may point at the same event slug. Keep all configs
    per slug, infer YES outcomes from questions when no explicit binary mapping
    is supplied, and de-duplicate rows by event/market/token/outcome.
    """
    fetched = fetched_at or utc_now_iso()
    cfgs = [c if isinstance(c, PolymarketMarketConfig) else PolymarketMarketConfig.from_dict(c) for c in market_configs]
    cfgs_by_slug: dict[str, list[PolymarketMarketConfig]] = {}
    for cfg in cfgs:
        cfgs_by_slug.setdefault(cfg.slug, []).append(cfg)

    books = dict(books_by_token or {})
    rows: list[dict[str, Any]] = []
    fetched_dt = datetime.now(timezone.utc)
    seen: set[tuple[str, str, str, str, str]] = set()

    for event in events or []:
        slug = str(event.get("slug") or "").strip()
        matching_cfgs = cfgs_by_slug.get(slug, [])
        if not matching_cfgs:
            continue
        event_id = str(event.get("id") or event.get("conditionId") or slug)
        event_title = str(event.get("title") or event.get("question") or slug)
        markets = event.get("markets") if isinstance(event.get("markets"), list) else [event]

        for market in markets:
            if not isinstance(market, Mapping):
                continue
            question = str(market.get("question") or market.get("title") or event_title)
            market_id = str(market.get("id") or market.get("conditionId") or event_id)
            tokens = extract_market_tokens(market)

            for cfg in matching_cfgs:
                if cfg.question_contains and normalize_text(cfg.question_contains) not in normalize_text(question):
                    continue
                team_pair = pair_key(cfg.home_team, cfg.away_team, aliases) if cfg.home_team and cfg.away_team else ""

                for token in tokens:
                    raw_outcome = token["outcome"]
                    token_id = token["token_id"]
                    outcome, flags = _map_polymarket_outcome(raw_outcome, cfg, aliases, question=question)
                    if outcome is None:
                        LOGGER.info("Skipping Polymarket token %s/%s: %s", slug, raw_outcome, ";".join(flags))
                        continue

                    dedupe_key = (event_id, market_id, token_id, cfg.market_key, normalize_text(outcome))
                    if dedupe_key in seen:
                        continue
                    seen.add(dedupe_key)

                    book = books.get(token_id, {})
                    best_ask, best_ask_size = _best_level(book.get("asks"), want="ask")
                    best_bid, best_bid_size = _best_level(book.get("bids"), want="bid")
                    last_trade = _to_float(book.get("last_trade_price"))
                    snapshot_ts = _book_timestamp_to_iso(book.get("timestamp"))
                    warning_flags = list(flags)
                    if best_ask is None:
                        warning_flags.append("missing_best_ask")
                        decimal_odds = None
                        top_ask_cost = None
                    else:
                        decimal_odds = 1.0 / best_ask
                        top_ask_cost = best_ask * float(best_ask_size or 0.0)
                        if top_ask_cost < min_top_ask_cost:
                            warning_flags.append("thin_top_ask_liquidity")

                    is_stale = False
                    if snapshot_ts and max_snapshot_age_seconds is not None:
                        try:
                            dt = datetime.fromisoformat(snapshot_ts.replace("Z", "+00:00"))
                            age = (fetched_dt - dt.astimezone(timezone.utc)).total_seconds()
                            if age > float(max_snapshot_age_seconds):
                                is_stale = True
                                warning_flags.append("stale_orderbook_snapshot")
                        except ValueError:
                            warning_flags.append("unparseable_orderbook_timestamp")
                            is_stale = True
                    elif not snapshot_ts:
                        warning_flags.append("missing_orderbook_timestamp")

                    rows.append(
                        {
                            "event_id": event_id,
                            "event_name": event_title,
                            "market_id": market_id,
                            "market_question": question,
                            "market_key": cfg.market_key,
                            "market_type": "prediction_market_yes_share",
                            "team_pair_key": team_pair,
                            "home_team": canonical_name(cfg.home_team, aliases) if cfg.home_team else "",
                            "away_team": canonical_name(cfg.away_team, aliases) if cfg.away_team else "",
                            "bookmaker_key": "polymarket",
                            "bookmaker": "Polymarket",
                            "outcome": outcome,
                            "polymarket_raw_outcome": raw_outcome,
                            "token_id": token_id,
                            "best_ask_price": best_ask,
                            "best_ask_size": best_ask_size,
                            "best_bid_price": best_bid,
                            "best_bid_size": best_bid_size,
                            "spread": (best_ask - best_bid) if best_ask is not None and best_bid is not None else None,
                            "top_ask_cost": top_ask_cost,
                            "last_trade_price": last_trade,
                            "decimal_odds": decimal_odds,
                            "raw_price": best_ask,
                            "implied_probability": best_ask,
                            "fetched_at": fetched,
                            "market_last_update": snapshot_ts or fetched,
                            "bookmaker_last_update": snapshot_ts or fetched,
                            "is_stale": is_stale,
                            "warning_flags": ";".join(dict.fromkeys(warning_flags)),
                            "risk_note": "Polymarket YES-share price; EV depends on fill at or below best ask and market resolution rules",
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "event_name",
                "market_id",
                "market_key",
                "team_pair_key",
                "bookmaker_key",
                "bookmaker",
                "outcome",
                "token_id",
                "best_ask_price",
                "decimal_odds",
                "implied_probability",
                "fetched_at",
                "market_last_update",
                "is_stale",
                "warning_flags",
            ]
        )
    df["bookmaker_overround"] = df.groupby(["event_id", "market_id", "market_key"])["implied_probability"].transform("sum")
    df["no_vig_implied_probability"] = df["implied_probability"] / df["bookmaker_overround"]
    return df

def token_ids_from_events(events: list[dict[str, Any]], market_configs: Iterable[PolymarketMarketConfig | Mapping[str, Any]]) -> list[str]:
    cfgs = [c if isinstance(c, PolymarketMarketConfig) else PolymarketMarketConfig.from_dict(c) for c in market_configs]
    allowed_slugs = {cfg.slug for cfg in cfgs}
    out: list[str] = []
    for event in events or []:
        if str(event.get("slug") or "") not in allowed_slugs:
            continue
        markets = event.get("markets") if isinstance(event.get("markets"), list) else [event]
        for market in markets:
            if isinstance(market, Mapping):
                out.extend(tok["token_id"] for tok in extract_market_tokens(market))
    return sorted(set(out))


def find_prediction_market_arbitrage(
    polymarket_rows: pd.DataFrame,
    *,
    bankroll: float,
    min_margin: float = 0.0,
    required_outcomes_by_market: Mapping[str, int] | None = None,
    include_stale: bool = False,
) -> pd.DataFrame:
    """Detect buy-all-outcomes arbitrage within complete Polymarket markets.

    For a complete mutually-exclusive set, buying one YES share of every outcome
    costs sum(ask_i) and pays exactly 1. A buy-side arbitrage exists when
    sum(ask_i) < 1. This function does not model sell/short arbitrage.
    """
    if bankroll <= 0:
        raise ValueError("bankroll must be positive")
    if polymarket_rows.empty:
        return pd.DataFrame()
    df = polymarket_rows.copy()
    df["best_ask_price"] = pd.to_numeric(df.get("best_ask_price"), errors="coerce")
    df = df.dropna(subset=["best_ask_price"])
    if not include_stale and "is_stale" in df.columns:
        df = df[~df["is_stale"].fillna(True)]
    required = dict(required_outcomes_by_market or {})
    rows: list[dict[str, Any]] = []
    group_cols = ["event_id", "market_id", "market_key"]
    for (event_id, market_id, market_key), group in df.groupby(group_cols, dropna=False):
        # One best/cheapest token row per outcome.
        idx = group.groupby("outcome")["best_ask_price"].idxmin()
        best = group.loc[idx].copy().sort_values("outcome")
        expected = required.get(str(market_key))
        if expected is not None and len(best) != expected:
            LOGGER.info("Skipping Polymarket arb %s/%s: expected %s outcomes, found %s", event_id, market_id, expected, len(best))
            continue
        if len(best) < 2:
            continue
        cost_one_set = float(best["best_ask_price"].sum())
        margin = 1.0 - cost_one_set
        if margin <= min_margin:
            continue
        shares_each = bankroll / cost_one_set
        guaranteed_payout = shares_each
        guaranteed_profit = guaranteed_payout - bankroll
        guaranteed_roi = guaranteed_profit / bankroll
        opportunity_id = f"polymarket_arb:{event_id}:{market_id}"
        for _, leg in best.iterrows():
            stake = shares_each * float(leg["best_ask_price"])
            rows.append(
                {
                    "opportunity_id": opportunity_id,
                    "opportunity_type": "prediction_market_arbitrage",
                    "event_id": event_id,
                    "event_name": leg.get("event_name"),
                    "market_id": market_id,
                    "market_key": market_key,
                    "market_type": leg.get("market_type"),
                    "outcome": leg.get("outcome"),
                    "bookmaker": "Polymarket",
                    "bookmaker_key": "polymarket",
                    "token_id": leg.get("token_id"),
                    "best_ask_price": float(leg["best_ask_price"]),
                    "decimal_odds": 1.0 / float(leg["best_ask_price"]),
                    "implied_probability": float(leg["best_ask_price"]),
                    "arbitrage_margin": margin,
                    "recommended_stake": stake,
                    "guaranteed_payout": guaranteed_payout,
                    "guaranteed_profit": guaranteed_profit,
                    "guaranteed_roi": guaranteed_roi,
                    "expected_profit": guaranteed_profit,
                    "timestamp": leg.get("market_last_update") or leg.get("fetched_at"),
                    "warning_flags": leg.get("warning_flags", ""),
                    "risk_note": "buy-all-outcomes arbitrage only if the outcome set is complete and all shares fill at quoted asks",
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["guaranteed_roi", "arbitrage_margin"], ascending=False).reset_index(drop=True)


def load_saved_polymarket_payload(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load saved Polymarket data.

    Accepts either:
      * a raw Gamma events list;
      * {"events": [...], "books_by_token": {...}};
      * {"events": [...], "books": [...]}.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict):
        return [], {}
    events = data.get("events") if isinstance(data.get("events"), list) else []
    books_by_token: dict[str, dict[str, Any]] = {}
    if isinstance(data.get("books_by_token"), dict):
        books_by_token = {str(k): v for k, v in data["books_by_token"].items() if isinstance(v, dict)}
    elif isinstance(data.get("books"), list):
        for book in data["books"]:
            if isinstance(book, dict):
                token_id = str(book.get("asset_id") or book.get("token_id") or "")
                if token_id:
                    books_by_token[token_id] = book
    return events, books_by_token
