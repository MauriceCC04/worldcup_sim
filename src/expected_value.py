from __future__ import annotations

"""Compare model probabilities to bookmaker odds and compute positive EV bets."""

import logging
from typing import Iterable

import pandas as pd

from odds_normalization import add_bookmaker_implied_probabilities, canonical_name, normalize_text
from staking import BettingConstraints, apply_staking_constraints

LOGGER = logging.getLogger(__name__)


def _prepare_model(model_probs: pd.DataFrame) -> pd.DataFrame:
    df = model_probs.copy()
    df["outcome_key"] = df["outcome"].map(normalize_text)
    df["market_key"] = df["market_key"].astype(str)
    df["team_pair_key"] = df.get("team_pair_key", "").fillna("")
    return df


def _prepare_odds(odds: pd.DataFrame) -> pd.DataFrame:
    df = add_bookmaker_implied_probabilities(odds)
    df = df.copy()
    df["outcome"] = df["outcome"].map(canonical_name)
    df["outcome_key"] = df["outcome"].map(normalize_text)
    df["market_key"] = df["market_key"].astype(str)
    df["team_pair_key"] = df.get("team_pair_key", "").fillna("")
    return df


def align_model_to_odds(model_probs: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Join model and odds rows without mixing incompatible markets.

    Match markets are joined by market key, sorted team pair, and outcome.  Outright
    winner markets are joined by market key and outcome only, because API providers
    often use a single synthetic event id for futures.
    """
    model = _prepare_model(model_probs)
    odds_df = _prepare_odds(odds)

    match_model = model[(model["market_key"] == "h2h") & (model["team_pair_key"] != "")]
    match_odds = odds_df[(odds_df["market_key"] == "h2h") & (odds_df["team_pair_key"] != "")]
    match_join = match_odds.merge(
        match_model,
        on=["market_key", "team_pair_key", "outcome_key"],
        suffixes=("", "_model"),
        how="inner",
    )

    outright_model = model[model["market_key"] == "outrights"]
    outright_odds = odds_df[odds_df["market_key"] == "outrights"]
    outright_join = outright_odds.merge(
        outright_model,
        on=["market_key", "outcome_key"],
        suffixes=("", "_model"),
        how="inner",
    )

    joined = pd.concat([match_join, outright_join], ignore_index=True, sort=False)
    if joined.empty:
        LOGGER.warning("No model probabilities aligned to odds. Check team aliases, market keys, and sport keys.")
        return joined

    if "outcome_model" in joined.columns:
        joined["model_outcome"] = joined["outcome_model"]
    else:
        joined["model_outcome"] = joined["outcome"]
    joined["model_event_name"] = joined.get("event_name_model", joined.get("event_name"))
    return joined


def compute_expected_value_rows(
    model_probs: pd.DataFrame,
    odds: pd.DataFrame,
    *,
    constraints: BettingConstraints,
    include_stale: bool = False,
    allowed_markets: Iterable[str] | None = None,
) -> pd.DataFrame:
    aligned = align_model_to_odds(model_probs, odds)
    if aligned.empty:
        return aligned

    df = aligned.copy()
    if allowed_markets is not None:
        allowed = set(allowed_markets)
        df = df[df["market_key"].isin(allowed)]
    if not include_stale and "is_stale" in df.columns:
        before = len(df)
        df = df[~df["is_stale"].fillna(True)]
        if before != len(df):
            LOGGER.info("Skipped %d stale odds rows for EV analysis", before - len(df))

    df["p_model"] = pd.to_numeric(df["p_model"], errors="coerce")
    df["decimal_odds"] = pd.to_numeric(df["decimal_odds"], errors="coerce")
    df = df.dropna(subset=["p_model", "decimal_odds"])
    df = df[df["decimal_odds"] >= constraints.min_decimal_odds]

    df["implied_probability"] = 1.0 / df["decimal_odds"]
    df["edge"] = df["p_model"] - df["implied_probability"]
    df["no_vig_edge"] = df["p_model"] - df.get("no_vig_implied_probability", df["implied_probability"])
    df["expected_value"] = df["p_model"] * df["decimal_odds"] - 1.0
    df["expected_roi"] = df["expected_value"]
    df = df[(df["expected_value"] > constraints.min_ev) & (df["edge"] >= constraints.min_edge)]

    if df.empty:
        return df
    df = apply_staking_constraints(df, constraints)
    df["opportunity_type"] = "positive_ev"
    df["risk_note"] = "positive EV is model-dependent, not guaranteed profit"
    sort_cols = ["expected_profit", "expected_roi", "edge"]
    df = df.sort_values(sort_cols, ascending=False).reset_index(drop=True)
    return df
