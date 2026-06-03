from __future__ import annotations

"""Merge real roster rows with richer external player data.

The roster fetcher gives us reliable names, teams, positions, caps, goals and clubs.
This module adds data from independent CSV sources such as FBref/soccerdata,
StatsBomb Open Data aggregates, Transfermarkt-style market values, ClubElo club
ratings, projected lineups and injury/suspension files.

The contract is intentionally CSV-first so that licensed/private datasets can be
used without changing the model code.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from player_features import apply_team_aliases_to_frame, parse_money_to_eur
except Exception:  # pragma: no cover
    apply_team_aliases_to_frame = None  # type: ignore
    parse_money_to_eur = None  # type: ignore


TARGET_ALIASES: dict[str, list[str]] = {
    "team": ["team", "national_team", "country", "nation", "squad"],
    "player": ["player", "player_name", "name", "full_name", "footballer"],
    "club": ["club", "squad", "club_team", "team_club"],
    "position": ["position", "pos", "role"],
    "age": ["age"],
    "caps": ["caps", "international_caps", "nt_caps"],
    "intl_goals": ["intl_goals", "international_goals", "national_team_goals", "goals_nt"],
    "market_value_eur": ["market_value_eur", "market_value", "value_eur", "transfermarkt_value", "tm_value", "market_value_millions"],
    "club_minutes": ["club_minutes", "minutes", "minutes_played", "min", "playing_time_min", "season_minutes", "minutes_2025_26"],
    "top5_league_minutes": ["top5_league_minutes", "top_5_league_minutes", "big5_minutes", "top5_minutes"],
    "champions_league_minutes": ["champions_league_minutes", "ucl_minutes", "cl_minutes", "europe_minutes"],
    "club_elo": ["club_elo", "elo", "club_rating", "club_strength"],
    "player_rating": ["player_rating", "overall", "rating", "score"],
    "projected_starter": ["projected_starter", "starter", "starting_xi", "xi", "is_starter"],
    "available": ["available", "is_available"],
    "injured": ["injured", "is_injured", "injury"],
    "suspended": ["suspended", "is_suspended", "suspension"],
    "injury_severity": ["injury_severity", "injury_penalty", "injury_risk", "minutes_restriction"],
    "xg": ["xg", "npxg", "expected_goals"],
    "xa": ["xa", "expected_assists", "xag"],
    "goals": ["goals", "club_goals", "season_goals", "gls"],
    "assists": ["assists", "club_assists", "season_assists", "ast"],
    "shots": ["shots", "shots_total", "sh"],
    "key_passes": ["key_passes", "kp", "chances_created", "sca"],
    "tackles": ["tackles", "tkl"],
    "interceptions": ["interceptions", "int"],
    "clearances": ["clearances", "clr"],
    "aerials_won": ["aerials_won", "aerial_duels_won", "aerials"],
    "save_pct": ["save_pct", "save_percentage", "gk_save_pct", "save_percent"],
    "goals_prevented": ["goals_prevented", "psxg_minus_ga", "post_shot_xg_minus_goals", "psxg_plus_minus"],
    "set_piece_xg": ["set_piece_xg", "set_piece_goals", "set_piece_threat"],
}

NUMERIC_TARGETS = [
    "age", "caps", "intl_goals", "market_value_eur", "club_minutes", "top5_league_minutes",
    "champions_league_minutes", "club_elo", "player_rating", "injury_severity", "xg", "xa",
    "goals", "assists", "shots", "key_passes", "tackles", "interceptions", "clearances",
    "aerials_won", "save_pct", "goals_prevented", "set_piece_xg",
]
BOOL_TARGETS = ["projected_starter", "available", "injured", "suspended"]

BOOL_TRUE = {"1", "true", "t", "yes", "y", "starter", "available"}
BOOL_FALSE = {"0", "false", "f", "no", "n", "", "nan", "none", "out", "unavailable"}


def clean_col(name: object) -> str:
    text = str(name).strip().lower()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    cleaned = re.sub(r"_+", "_", "".join(out)).strip("_")
    return cleaned


def norm_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def first_present(columns: Iterable[str], aliases: Iterable[str]) -> str | None:
    colset = set(columns)
    for alias in aliases:
        c = clean_col(alias)
        if c in colset:
            return c
    return None


def coerce_bool(value: object, default: float | None = None) -> float | None:
    if pd.isna(value):
        return default
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value > 0)
    text = str(value).strip().lower()
    if text in BOOL_TRUE:
        return 1.0
    if text in BOOL_FALSE:
        return 0.0
    if any(tok in text for tok in ["inj", "out", "susp", "ban"]):
        return 1.0
    return default


def standardize_external_csv(path: Path, source_name: str, aliases_csv: Path | None) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [clean_col(c) for c in raw.columns]
    if raw.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=raw.index)
    for target, aliases in TARGET_ALIASES.items():
        col = first_present(raw.columns, aliases)
        if col is not None:
            out[target] = raw[col]

    if "player" not in out.columns and "club" not in out.columns:
        raise ValueError(f"{path} must include either a player/name column or a club column.")
    if "team" in out.columns and apply_team_aliases_to_frame is not None:
        out = apply_team_aliases_to_frame(out, aliases_csv, team_col="team")

    if "player" in out.columns:
        out["player_key"] = out["player"].map(norm_text)
    if "team" in out.columns:
        out["team_key"] = out["team"].map(norm_text)
    else:
        out["team_key"] = ""
    if "club" in out.columns:
        out["club_key"] = out["club"].map(norm_text)

    for col in NUMERIC_TARGETS:
        if col in out.columns:
            if col == "market_value_eur" and parse_money_to_eur is not None:
                out[col] = out[col].map(lambda v: parse_money_to_eur(v, "auto"))
            else:
                out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in BOOL_TARGETS:
        if col in out.columns:
            out[col] = out[col].map(lambda v: coerce_bool(v, np.nan))

    # If several rows per player are present, sum event/count stats and take max/mean for quality stats.
    if "player_key" in out.columns:
        group_cols = ["team_key", "player_key"] if out["team_key"].astype(bool).any() else ["player_key"]
    elif "club_key" in out.columns:
        group_cols = ["club_key"]
    else:
        raise ValueError(f"{path} does not contain usable player or club keys.")
    aggregations: dict[str, str] = {}
    for col in out.columns:
        if col in group_cols:
            continue
        if col in ["team", "player", "club", "position"]:
            aggregations[col] = "first"
        elif col in ["goals", "assists", "shots", "key_passes", "tackles", "interceptions", "clearances", "aerials_won", "xg", "xa", "set_piece_xg", "club_minutes", "top5_league_minutes", "champions_league_minutes"]:
            aggregations[col] = "sum"
        elif col in ["market_value_eur", "club_elo", "player_rating", "save_pct", "goals_prevented"]:
            aggregations[col] = "max"
        elif col in BOOL_TARGETS:
            aggregations[col] = "max"
        else:
            aggregations[col] = "first"

    out = out.groupby(group_cols, as_index=False).agg(aggregations)
    out["source_" + source_name] = 1.0
    return out


def merge_external(base: pd.DataFrame, ext: pd.DataFrame, source_name: str, overwrite: bool = True) -> tuple[pd.DataFrame, dict[str, object]]:
    if ext.empty:
        return base, {"source": source_name, "rows": 0, "matched_rows": 0, "matched_players": 0}

    out = base.copy()
    if "player_key" not in out.columns:
        out["player_key"] = out["player"].map(norm_text)
    if "team_key" not in out.columns:
        out["team_key"] = out["team"].map(norm_text)
    if "club" in out.columns and "club_key" not in out.columns:
        out["club_key"] = out["club"].map(norm_text)

    if "club_key" in ext.columns and "player_key" not in ext.columns:
        key_cols = ["club_key"]
    else:
        key_cols = ["team_key", "player_key"] if "team_key" in ext.columns and ext["team_key"].astype(bool).any() else ["player_key"]
    # Avoid unsafe player-only merges when the same player name appears for several teams.
    if key_cols == ["player_key"]:
        dupes = ext[ext["player_key"].duplicated(keep=False)]["player_key"].unique().tolist()
        if dupes:
            ext = ext[~ext["player_key"].isin(dupes)].copy()

    merge_cols = [c for c in ext.columns if c not in ["team", "player"]]
    merged = out.merge(ext[merge_cols], on=key_cols, how="left", suffixes=("", f"__{source_name}"))

    source_flag = "source_" + source_name
    matched_mask = merged.get(source_flag, pd.Series(0, index=merged.index)).fillna(0).astype(float) > 0
    matched_players = int(matched_mask.sum())

    for col in TARGET_ALIASES.keys():
        if col in ["team", "player"]:
            continue
        ext_col = col + f"__{source_name}"
        if ext_col not in merged.columns:
            continue
        if col not in merged.columns:
            merged[col] = merged[ext_col]
        elif overwrite:
            merged[col] = np.where(merged[ext_col].notna(), merged[ext_col], merged[col])
        else:
            base_empty = merged[col].isna() | (merged[col] == 0) | (merged[col].astype(str).str.lower().isin(["", "nan", "none"]))
            merged[col] = np.where(base_empty & merged[ext_col].notna(), merged[ext_col], merged[col])

    if source_flag in merged.columns:
        merged[source_flag] = merged[source_flag].fillna(0.0)

    drop_cols = [c for c in merged.columns if c.endswith(f"__{source_name}")]
    merged = merged.drop(columns=drop_cols)
    report = {
        "source": source_name,
        "rows": int(len(ext)),
        "matched_rows": matched_players,
        "matched_players_pct": float(matched_players / max(len(out), 1)),
        "match_keys": "+".join(key_cols),
    }
    return merged, report


def enrich_player_pool(
    base_csv: Path,
    out_csv: Path,
    aliases_csv: Path | None = None,
    performance_csv: Path | None = None,
    market_values_csv: Path | None = None,
    club_ratings_csv: Path | None = None,
    lineups_csv: Path | None = None,
    extra_csvs: list[Path] | None = None,
    report_out: Path | None = None,
    overwrite: bool = True,
) -> pd.DataFrame:
    base = pd.read_csv(base_csv)
    if apply_team_aliases_to_frame is not None and "team" in base.columns:
        base = apply_team_aliases_to_frame(base, aliases_csv, team_col="team")
    base["player_key"] = base["player"].map(norm_text)
    base["team_key"] = base["team"].map(norm_text)

    sources: list[tuple[str, Path | None]] = [
        ("performance", performance_csv),
        ("market", market_values_csv),
        ("clubelo", club_ratings_csv),
        ("lineups", lineups_csv),
    ]
    for i, p in enumerate(extra_csvs or [], start=1):
        sources.append((f"extra{i}", p))

    reports: list[dict[str, object]] = []
    out = base
    for source_name, path in sources:
        if path is None:
            continue
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"External data source not found: {path}")
        ext = standardize_external_csv(path, source_name=source_name, aliases_csv=aliases_csv)
        out, report = merge_external(out, ext, source_name=source_name, overwrite=overwrite)
        reports.append(report)

    out = out.drop(columns=[c for c in ["player_key", "team_key", "club_key"] if c in out.columns])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    if report_out:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(reports).to_csv(report_out, index=False)
        summary = {
            "base_players": int(len(base)),
            "output_players": int(len(out)),
            "sources": reports,
        }
        report_out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich a real World Cup roster with performance, market, club, lineup and injury-adjacent data.")
    parser.add_argument("--base", type=Path, required=True, help="Base player-pool CSV, usually from fetch_real_worldcup_squads.py")
    parser.add_argument("--out", type=Path, required=True, help="Enriched model-ready player-pool CSV")
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--performance", type=Path, default=None, help="Player performance CSV, e.g. FBref/soccerdata/StatsBomb aggregate")
    parser.add_argument("--market-values", type=Path, default=None, help="Transfermarkt-style player values CSV")
    parser.add_argument("--club-ratings", type=Path, default=None, help="Club strength CSV with club, club_elo")
    parser.add_argument("--lineups", type=Path, default=None, help="Projected lineups CSV with team, player, projected_starter")
    parser.add_argument("--extra", type=Path, action="append", default=[], help="Additional CSV source with compatible player/team columns; may be repeated")
    parser.add_argument("--report", type=Path, default=Path("reports/player_data_enrichment_report.csv"))
    parser.add_argument("--fill-only", action="store_true", help="Only fill missing/zero fields; do not overwrite existing nonzero values")
    args = parser.parse_args()

    out = enrich_player_pool(
        base_csv=args.base,
        out_csv=args.out,
        aliases_csv=args.aliases,
        performance_csv=args.performance,
        market_values_csv=args.market_values,
        club_ratings_csv=args.club_ratings,
        lineups_csv=args.lineups,
        extra_csvs=args.extra,
        report_out=args.report,
        overwrite=not args.fill_only,
    )
    print(f"Saved enriched player pool: {args.out} ({len(out)} players)")
    if args.report:
        print(f"Saved enrichment report: {args.report}")


if __name__ == "__main__":
    main()
