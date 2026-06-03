from __future__ import annotations

"""Pure arbitrage detection across bookmakers for mutually exclusive markets."""

import logging
from typing import Mapping

import pandas as pd

from odds_normalization import add_bookmaker_implied_probabilities

LOGGER = logging.getLogger(__name__)


def find_arbitrage_opportunities(
    odds: pd.DataFrame,
    *,
    bankroll: float,
    min_arb_margin: float = 0.0,
    include_stale: bool = False,
    required_outcomes_by_market: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Return one row per outcome leg for each detected arbitrage.

    The function chooses the best available decimal odds for each outcome within
    each event/market.  An opportunity exists when sum(1 / best_odds_i) < 1.
    """
    if bankroll <= 0:
        raise ValueError("bankroll must be positive for arbitrage sizing")
    if odds.empty:
        return pd.DataFrame()

    df = add_bookmaker_implied_probabilities(odds)
    df = df.copy()
    df["decimal_odds"] = pd.to_numeric(df["decimal_odds"], errors="coerce")
    df = df.dropna(subset=["decimal_odds"])
    if not include_stale and "is_stale" in df.columns:
        before = len(df)
        df = df[~df["is_stale"].fillna(True)]
        if before != len(df):
            LOGGER.info("Skipped %d stale odds rows for arbitrage analysis", before - len(df))

    rows: list[dict[str, object]] = []
    group_cols = ["event_id", "market_key"]
    required_outcomes_by_market = dict(required_outcomes_by_market or {})

    for (event_id, market_key), group in df.groupby(group_cols, dropna=False):
        if group.empty:
            continue
        expected_count = required_outcomes_by_market.get(str(market_key))
        # Select one best priced row per outcome.
        idx = group.groupby("outcome")["decimal_odds"].idxmax()
        best = group.loc[idx].copy().sort_values("outcome")
        if expected_count is not None and len(best) != expected_count:
            LOGGER.info(
                "Skipping %s/%s: expected %s outcomes, found %s",
                event_id,
                market_key,
                expected_count,
                len(best),
            )
            continue
        if len(best) < 2:
            continue
        inv_sum = float((1.0 / best["decimal_odds"]).sum())
        arb_margin = 1.0 - inv_sum
        if arb_margin <= min_arb_margin:
            continue
        opportunity_id = f"arb:{event_id}:{market_key}"
        guaranteed_payout = bankroll / inv_sum
        guaranteed_profit = guaranteed_payout - bankroll
        guaranteed_roi = guaranteed_profit / bankroll
        for _, leg in best.iterrows():
            stake = bankroll * ((1.0 / float(leg["decimal_odds"])) / inv_sum)
            rows.append(
                {
                    "opportunity_id": opportunity_id,
                    "opportunity_type": "arbitrage",
                    "event_id": event_id,
                    "event_name": leg.get("event_name"),
                    "market_key": market_key,
                    "market_type": leg.get("market_type"),
                    "outcome": leg.get("outcome"),
                    "bookmaker": leg.get("bookmaker"),
                    "bookmaker_key": leg.get("bookmaker_key"),
                    "decimal_odds": float(leg["decimal_odds"]),
                    "implied_probability": 1.0 / float(leg["decimal_odds"]),
                    "no_vig_implied_probability": leg.get("no_vig_implied_probability"),
                    "arbitrage_margin": arb_margin,
                    "recommended_stake": stake,
                    "guaranteed_payout": guaranteed_payout,
                    "guaranteed_profit": guaranteed_profit,
                    "guaranteed_roi": guaranteed_roi,
                    "expected_profit": guaranteed_profit,
                    "fetched_at": leg.get("fetched_at"),
                    "timestamp": leg.get("market_last_update") or leg.get("bookmaker_last_update") or leg.get("fetched_at"),
                    "warning_flags": leg.get("warning_flags", ""),
                    "risk_note": "guaranteed only if all quoted odds remain available and stake limits allow all legs",
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["guaranteed_roi", "arbitrage_margin"], ascending=False).reset_index(drop=True)
