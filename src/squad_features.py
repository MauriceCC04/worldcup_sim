from __future__ import annotations

"""Optional team/squad feature support.

The core model works without this file. If you provide a CSV with one row per
team and numeric columns, the training and prediction code expands every match
row with focal-team, opponent-team, and difference features.

Required column:
    team

Example columns:
    squad_market_value, avg_age, goalkeeper_strength, attack_strength,
    injury_penalty
"""

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

TEAM_COL = "team"


def _clean_feature_name(name: str) -> str:
    out = []
    for ch in str(name).strip():
        if ch.isalnum():
            out.append(ch.lower())
        else:
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "feature"



def normalize_squad_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Normalize an in-memory team feature frame to the same format as load_squad_features."""
    if TEAM_COL not in df.columns:
        raise ValueError("Squad feature frame must contain a 'team' column.")
    out = df.copy()
    out[TEAM_COL] = out[TEAM_COL].astype(str)
    rename = {col: _clean_feature_name(col) for col in out.columns if col != TEAM_COL}
    out = out.rename(columns=rename)
    numeric_cols: list[str] = []
    for col in out.columns:
        if col == TEAM_COL:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].notna().any():
            numeric_cols.append(col)
    out = out[[TEAM_COL] + numeric_cols].drop_duplicates(subset=[TEAM_COL], keep="last")
    if numeric_cols:
        out[numeric_cols] = out[numeric_cols].fillna(0.0)
    return out, numeric_cols


def merge_squad_feature_frames(frames: Sequence[pd.DataFrame | None]) -> tuple[pd.DataFrame | None, list[str]]:
    """Outer-merge multiple team-level feature frames on team.

    Later frames overwrite duplicate numeric column names after suffixing is
    avoided by pre-normalization. This is useful for combining manual team-level
    adjustments with generated player-pool aggregates.
    """
    normalized: list[pd.DataFrame] = []
    for frame in frames:
        if frame is None or frame.empty:
            continue
        nf, _ = normalize_squad_feature_frame(frame)
        normalized.append(nf)
    if not normalized:
        return None, []
    merged = normalized[0]
    for frame in normalized[1:]:
        overlap = [c for c in frame.columns if c != TEAM_COL and c in merged.columns]
        if overlap:
            frame = frame.rename(columns={c: f"{c}_extra" for c in overlap})
        merged = merged.merge(frame, on=TEAM_COL, how="outer")
    return normalize_squad_feature_frame(merged)


def load_squad_features(path: Path | None) -> tuple[pd.DataFrame | None, list[str]]:
    if path is None:
        return None, []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Squad feature CSV not found: {path}")
    df = pd.read_csv(path)
    return normalize_squad_feature_frame(df)


def expanded_squad_feature_names(base_cols: Sequence[str]) -> list[str]:
    names: list[str] = []
    for col in base_cols:
        c = _clean_feature_name(col)
        names.extend([f"squad_focal_{c}", f"squad_opp_{c}", f"squad_diff_{c}"])
    return names


def squad_lookup(df: pd.DataFrame | None, base_cols: Sequence[str]) -> dict[str, dict[str, float]]:
    if df is None or not base_cols:
        return {}
    out: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        out[str(row[TEAM_COL])] = {col: float(row.get(col, 0.0) or 0.0) for col in base_cols}
    return out


def squad_feature_row(
    focal_team: str,
    opponent_team: str,
    lookup: Mapping[str, Mapping[str, float]],
    base_cols: Sequence[str],
) -> dict[str, float]:
    if not base_cols:
        return {}
    focal = lookup.get(str(focal_team), {})
    opp = lookup.get(str(opponent_team), {})
    row: dict[str, float] = {}
    for col in base_cols:
        c = _clean_feature_name(col)
        fv = float(focal.get(col, 0.0) or 0.0)
        ov = float(opp.get(col, 0.0) or 0.0)
        row[f"squad_focal_{c}"] = fv
        row[f"squad_opp_{c}"] = ov
        row[f"squad_diff_{c}"] = fv - ov
    return row


def add_squad_features_to_training(
    training: pd.DataFrame,
    squad_df: pd.DataFrame | None,
    squad_cols: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    if squad_df is None or not squad_cols:
        return training, []
    lookup = squad_lookup(squad_df, squad_cols)
    added_names = expanded_squad_feature_names(squad_cols)
    rows = []
    for _, row in training.iterrows():
        rows.append(squad_feature_row(str(row["team"]), str(row["opponent"]), lookup, squad_cols))
    extra = pd.DataFrame(rows, index=training.index)
    out = pd.concat([training.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
    out[added_names] = out[added_names].fillna(0.0)
    return out, added_names
