from __future__ import annotations

"""Load the repository's World Cup model outputs into betting-market rows."""

import json
import warnings
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from odds_normalization import canonical_name, load_aliases, pair_key, validate_probability_groups

STAGE_PROBABILITY_COLUMNS = [
    "p_reach_r32",
    "p_reach_r16",
    "p_reach_qf",
    "p_reach_sf",
    "p_reach_final",
    "p_champion",
]


def _read_metadata(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def validate_tournament_predictions(predictions: pd.DataFrame, tolerance: float = 1e-6) -> dict[str, float]:
    expected = {
        "p_reach_r32": 32.0,
        "p_reach_r16": 16.0,
        "p_reach_qf": 8.0,
        "p_reach_sf": 4.0,
        "p_reach_final": 2.0,
        "p_champion": 1.0,
    }
    missing = [col for col in expected if col not in predictions.columns]
    if missing:
        raise ValueError(f"Missing tournament probability columns: {missing}")
    observed = {col: float(predictions[col].sum()) for col in expected}
    bad = {col: (observed[col], target) for col, target in expected.items() if abs(observed[col] - target) > tolerance}
    if bad:
        raise ValueError(f"Stage probability totals failed validation: {bad}")
    return observed


def load_outright_probabilities(
    predictions_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    aliases: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    pred = pd.read_csv(predictions_path)
    validate_tournament_predictions(pred)
    meta = _read_metadata(metadata_path)
    generated_at = meta.get("generated_at")
    calibrated = bool(meta.get("model_metrics", {}).get("metrics", {}).get("best_mean_wdl_brier") is not None)
    rows: list[dict[str, Any]] = []
    for _, row in pred.iterrows():
        team = canonical_name(row["team"], aliases)
        flags: list[str] = []
        if not calibrated:
            flags.append("calibration_status_unknown")
        rows.append(
            {
                "model_event_id": "worldcup2026:champion",
                "event_name": "World Cup 2026 Winner",
                "market_key": "outrights",
                "market_type": "tournament_winner",
                "outcome": team,
                "p_model": float(row["p_champion"]),
                "stage": "champion",
                "group": row.get("group"),
                "team_a": None,
                "team_b": None,
                "team_pair_key": "",
                "fixture_index": None,
                "match_no": None,
                "model_generated_at": generated_at,
                "model_source": str(predictions_path),
                "model_warning_flags": ";".join(flags),
            }
        )
    return pd.DataFrame(rows)


def load_match_log_probabilities(
    match_log_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    aliases: Mapping[str, str] | None = None,
    include_knockout: bool = False,
) -> pd.DataFrame:
    log = pd.read_csv(match_log_path)
    meta = _read_metadata(metadata_path)
    generated_at = meta.get("generated_at")
    required = {"stage", "team_a", "team_b", "p_team_a_win_90", "p_draw_90", "p_team_b_win_90", "p_team_a_advances", "p_team_b_advances"}
    missing = sorted(required - set(log.columns))
    if missing:
        raise ValueError(f"Match log {match_log_path} is missing columns: {missing}")

    rows: list[dict[str, Any]] = []
    for _, row in log.iterrows():
        stage = str(row["stage"]).strip().lower()
        if stage == "knockout" and not include_knockout:
            continue
        team_a = canonical_name(row["team_a"], aliases)
        team_b = canonical_name(row["team_b"], aliases)
        pkey = pair_key(team_a, team_b, aliases)
        group = row.get("group")
        fixture_index = row.get("fixture_index")
        match_no = row.get("match_no")

        if stage == "group":
            market_key = "h2h"
            market_type = "match_winner_3way"
            event_id = f"worldcup2026:group:{group}:{int(fixture_index) if pd.notna(fixture_index) else 'na'}:{pkey}"
            outcomes = [
                (team_a, float(row["p_team_a_win_90"])),
                ("Draw", float(row["p_draw_90"])),
                (team_b, float(row["p_team_b_win_90"])),
            ]
            flags = ""
        elif stage == "knockout":
            market_key = "h2h_advance"
            market_type = "match_advancement_2way"
            event_id = f"worldcup2026:knockout:{row.get('round')}:{int(match_no) if pd.notna(match_no) else 'na'}:{pkey}"
            outcomes = [
                (team_a, float(row["p_team_a_advances"])),
                (team_b, float(row["p_team_b_advances"])),
            ]
            flags = "knockout_match_log_is_one_simulated_path"
        else:
            continue

        for outcome, p_model in outcomes:
            rows.append(
                {
                    "model_event_id": event_id,
                    "event_name": f"{team_a} vs {team_b}",
                    "market_key": market_key,
                    "market_type": market_type,
                    "outcome": outcome,
                    "p_model": p_model,
                    "stage": stage,
                    "group": group,
                    "team_a": team_a,
                    "team_b": team_b,
                    "team_pair_key": pkey,
                    "fixture_index": fixture_index,
                    "match_no": match_no,
                    "model_generated_at": generated_at,
                    "model_source": str(match_log_path),
                    "model_warning_flags": flags,
                }
            )
    df = pd.DataFrame(rows)
    bad = validate_probability_groups(df, group_cols=["model_event_id", "market_key"], probability_col="p_model")
    if not bad.empty:
        raise ValueError(f"Model match probabilities do not sum to one: {bad.head().to_dict(orient='records')}")
    return df


def load_model_probabilities(
    *,
    predictions_path: str | Path,
    metadata_path: str | Path | None = None,
    match_log_path: str | Path | None = None,
    aliases_path: str | Path | None = None,
    include_match_log: bool = True,
    include_knockout_match_log: bool = False,
) -> pd.DataFrame:
    aliases = load_aliases(aliases_path)
    frames = [load_outright_probabilities(predictions_path, metadata_path=metadata_path, aliases=aliases)]
    if include_match_log and match_log_path and Path(match_log_path).exists():
        frames.append(
            load_match_log_probabilities(
                match_log_path,
                metadata_path=metadata_path,
                aliases=aliases,
                include_knockout=include_knockout_match_log,
            )
        )
    frames = [frame for frame in frames if not frame.empty]
    if frames:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            out = pd.concat(frames, ignore_index=True)
    else:
        out = pd.DataFrame()
    out["p_model"] = pd.to_numeric(out["p_model"], errors="coerce")
    if out["p_model"].isna().any() or not out["p_model"].between(0.0, 1.0).all():
        raise ValueError("Model probabilities must be numeric and between 0 and 1")
    return out
