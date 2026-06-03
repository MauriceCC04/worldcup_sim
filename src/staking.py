from __future__ import annotations

"""Bankroll-aware stake sizing for positive-EV betting analysis."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class BettingConstraints:
    bankroll: float = 1000.0
    stake_method: str = "fractional_kelly"  # flat, proportional_edge, fractional_kelly
    flat_stake: float = 10.0
    edge_stake_multiplier: float = 100.0
    kelly_fraction: float = 0.25
    max_stake_per_bet: float = 50.0
    max_exposure_per_event: float = 100.0
    max_total_exposure: float = 250.0
    min_edge: float = 0.02
    min_ev: float = 0.0
    min_decimal_odds: float = 1.01

    def validate(self) -> None:
        if self.bankroll <= 0:
            raise ValueError("bankroll must be positive")
        if self.max_stake_per_bet < 0 or self.max_exposure_per_event < 0 or self.max_total_exposure < 0:
            raise ValueError("stake caps must be non-negative")
        if self.stake_method not in {"flat", "proportional_edge", "fractional_kelly"}:
            raise ValueError("stake_method must be flat, proportional_edge, or fractional_kelly")
        if not 0 <= self.kelly_fraction <= 1:
            raise ValueError("kelly_fraction must be between 0 and 1")


def full_kelly_fraction(decimal_odds: float, p_model: float) -> float:
    b = float(decimal_odds) - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - float(p_model)
    return max(0.0, (b * float(p_model) - q) / b)


def _initial_stake(row: pd.Series, constraints: BettingConstraints) -> float:
    if row.get("expected_value", 0.0) <= constraints.min_ev:
        return 0.0
    if row.get("edge", 0.0) < constraints.min_edge:
        return 0.0
    if row.get("decimal_odds", 0.0) < constraints.min_decimal_odds:
        return 0.0

    if constraints.stake_method == "flat":
        stake = constraints.flat_stake
    elif constraints.stake_method == "proportional_edge":
        stake = constraints.edge_stake_multiplier * float(row.get("edge", 0.0))
    else:
        kelly = full_kelly_fraction(float(row["decimal_odds"]), float(row["p_model"]))
        stake = constraints.bankroll * constraints.kelly_fraction * kelly
    return max(0.0, min(float(stake), constraints.max_stake_per_bet))


def apply_staking_constraints(ev_rows: pd.DataFrame, constraints: BettingConstraints) -> pd.DataFrame:
    """Add recommended_stake with per-bet, per-event, and total exposure caps."""
    constraints.validate()
    if ev_rows.empty:
        out = ev_rows.copy()
        out["recommended_stake"] = []
        return out

    df = ev_rows.copy()
    df["kelly_full_fraction"] = df.apply(lambda r: full_kelly_fraction(r["decimal_odds"], r["p_model"]), axis=1)
    df["recommended_stake"] = df.apply(lambda r: _initial_stake(r, constraints), axis=1)
    df["stake_warning_flags"] = ""

    # Scale down if a single event has too much exposure.
    event_col = "event_id" if "event_id" in df.columns else "event_name"
    for event_id, idx in df.groupby(event_col).groups.items():
        total = float(df.loc[idx, "recommended_stake"].sum())
        if total > constraints.max_exposure_per_event > 0:
            scale = constraints.max_exposure_per_event / total
            df.loc[idx, "recommended_stake"] *= scale
            df.loc[idx, "stake_warning_flags"] = df.loc[idx, "stake_warning_flags"].astype(str) + ";scaled_event_exposure"

    total_exposure = float(df["recommended_stake"].sum())
    if total_exposure > constraints.max_total_exposure > 0:
        scale = constraints.max_total_exposure / total_exposure
        df["recommended_stake"] *= scale
        df["stake_warning_flags"] = df["stake_warning_flags"].astype(str) + ";scaled_total_exposure"

    df["expected_profit"] = df["recommended_stake"] * df["expected_value"]
    df["stake_warning_flags"] = df["stake_warning_flags"].str.strip(";")
    return df
