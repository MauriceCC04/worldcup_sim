from __future__ import annotations

"""Player-level squad feature builder.

This module turns a *real player pool* CSV into the team-level squad feature
file consumed by model_selection.py and train_match_model.py.

The builder is intentionally CSV-first rather than scraper-first: you can export
players from Transfermarkt/FBref/StatsBomb/Opta/private notebooks, normalize the
column names here, and keep the ML pipeline reproducible.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


TEAM_ALIASES = ["team", "national_team", "country", "nation", "squad", "association"]
PLAYER_ALIASES = ["player", "player_name", "name", "full_name"]
POSITION_ALIASES = ["position", "pos", "role"]

COLUMN_ALIASES: dict[str, list[str]] = {
    "team": TEAM_ALIASES,
    "player": PLAYER_ALIASES,
    "position": POSITION_ALIASES,
    "age": ["age"],
    "caps": ["caps", "international_caps", "nt_caps"],
    "intl_goals": ["intl_goals", "international_goals", "national_team_goals", "goals_nt"],
    "market_value_eur": ["market_value_eur", "market_value", "value_eur", "transfermarkt_value", "tm_value", "market_value_millions"],
    "club_minutes": ["club_minutes", "minutes", "minutes_club", "season_minutes", "minutes_2025_26"],
    "top5_league_minutes": ["top5_league_minutes", "top_5_league_minutes", "top5_minutes"],
    "champions_league_minutes": ["champions_league_minutes", "ucl_minutes", "europe_minutes", "cl_minutes"],
    "club_elo": ["club_elo", "club_rating", "club_strength"],
    "player_rating": ["player_rating", "overall", "rating", "score"],
    "projected_starter": ["projected_starter", "starter", "starting_xi", "xi"],
    "available": ["available", "is_available"],
    "injured": ["injured", "is_injured", "injury"],
    "suspended": ["suspended", "is_suspended", "suspension"],
    "injury_severity": ["injury_severity", "injury_penalty", "injury_risk", "minutes_restriction"],
    "xg": ["xg", "npxg", "expected_goals"],
    "xa": ["xa", "expected_assists"],
    "goals": ["goals", "club_goals", "season_goals"],
    "assists": ["assists", "club_assists", "season_assists"],
    "shots": ["shots", "shots_total"],
    "key_passes": ["key_passes", "chances_created"],
    "tackles": ["tackles"],
    "interceptions": ["interceptions"],
    "clearances": ["clearances"],
    "aerials_won": ["aerials_won", "aerial_duels_won"],
    "save_pct": ["save_pct", "save_percentage", "gk_save_pct"],
    "goals_prevented": ["goals_prevented", "psxg_minus_ga", "post_shot_xg_minus_goals"],
    "set_piece_xg": ["set_piece_xg", "set_piece_goals", "set_piece_threat"],
}

BOOL_TRUE = {"1", "true", "t", "yes", "y", "starter", "available"}
BOOL_FALSE = {"0", "false", "f", "no", "n", "", "nan", "none", "out", "unavailable"}


@dataclass(frozen=True)
class PlayerFeatureConfig:
    value_scale: str = "auto"  # auto, eur, million_eur
    starter_mode: str = "explicit_or_score"  # explicit, score, explicit_or_score
    squad_size: int = 26
    starter_count: int = 11
    bench_start: int = 12


def _clean_col(name: object) -> str:
    out = []
    for ch in str(name).strip():
        if ch.isalnum():
            out.append(ch.lower())
        else:
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned


def _first_present(columns: Sequence[str], aliases: Sequence[str]) -> str | None:
    colset = set(columns)
    for alias in aliases:
        clean = _clean_col(alias)
        if clean in colset:
            return clean
    return None


def _coerce_bool(value: object, default: float = 0.0) -> float:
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
    if any(token in text for token in ["inj", "out", "susp", "ban"]):
        return 1.0
    return default


def parse_money_to_eur(value: object, value_scale: str = "auto") -> float:
    """Parse money strings such as '€85m', '1.2bn', '750k', or numeric values.

    If value_scale='auto', numeric values below 10,000 are interpreted as
    millions of euros. This is convenient for hand-maintained CSVs where users
    often write 85 for EUR 85m. Use value_scale='eur' to disable that behavior.
    """
    if pd.isna(value):
        return 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        val = float(value)
        if value_scale == "million_eur":
            return max(0.0, val * 1_000_000.0)
        if value_scale == "auto" and 0.0 < abs(val) < 10_000.0:
            return max(0.0, val * 1_000_000.0)
        return max(0.0, val)

    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "-", "n/a"}:
        return 0.0
    for token in ["€", "$", "£", ",", "eur", "euro", "euros"]:
        text = text.replace(token, "")
    text = text.strip()
    multiplier = 1.0
    if text.endswith("bn") or text.endswith("b"):
        multiplier = 1_000_000_000.0
        text = text.rstrip("bn").rstrip("b")
    elif text.endswith("m"):
        multiplier = 1_000_000.0
        text = text[:-1]
    elif text.endswith("k"):
        multiplier = 1_000.0
        text = text[:-1]
    try:
        val = float(text)
    except ValueError:
        return 0.0
    if value_scale == "million_eur" and multiplier == 1.0:
        multiplier = 1_000_000.0
    if value_scale == "auto" and multiplier == 1.0 and 0.0 < abs(val) < 10_000.0:
        multiplier = 1_000_000.0
    return max(0.0, val * multiplier)


def _to_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


def _normalize_position(pos: object) -> str:
    text = str(pos or "").strip().upper().replace("-", " ").replace("/", " ")
    if not text or text == "NAN":
        return "UNK"
    if "GK" in text or "GOALKEEP" in text:
        return "GK"
    if any(tok in text.split() for tok in ["CB", "LB", "RB", "LWB", "RWB", "DF", "DEF"]):
        return "DEF"
    if any(tok in text.split() for tok in ["DM", "CDM", "CM", "AM", "CAM", "LM", "RM", "MF", "MID"]):
        return "MID"
    if any(tok in text.split() for tok in ["ST", "CF", "LW", "RW", "FW", "FWD", "SS", "W"]):
        return "FWD"
    if any(word in text for word in ["DEFENDER", "BACK"]):
        return "DEF"
    if any(word in text for word in ["MIDFIELD"]):
        return "MID"
    if any(word in text for word in ["FORWARD", "WINGER", "STRIKER"]):
        return "FWD"
    return "UNK"


def apply_team_aliases_to_frame(df: pd.DataFrame, aliases_csv: Path | None, team_col: str = "team") -> pd.DataFrame:
    if aliases_csv is None or not Path(aliases_csv).exists() or team_col not in df.columns:
        return df
    aliases = pd.read_csv(aliases_csv)
    if not {"source", "target"}.issubset(aliases.columns):
        raise ValueError("Alias CSV must contain source,target columns.")
    mapping = {str(row["source"]): str(row["target"]) for _, row in aliases.iterrows()}
    out = df.copy()
    out[team_col] = out[team_col].replace(mapping)
    return out


def _standardize_player_columns(players: pd.DataFrame, config: PlayerFeatureConfig) -> pd.DataFrame:
    raw = players.copy()
    raw.columns = [_clean_col(c) for c in raw.columns]
    normalized: dict[str, pd.Series] = {}
    for target, aliases in COLUMN_ALIASES.items():
        col = _first_present(list(raw.columns), aliases)
        if col is not None:
            normalized[target] = raw[col]

    missing_required = [col for col in ["team", "player"] if col not in normalized]
    if missing_required:
        raise ValueError(
            "Player CSV must contain columns for: " + ", ".join(missing_required) +
            ". Accepted aliases include team/national_team/country and player/name/player_name."
        )

    out = pd.DataFrame({"team": normalized["team"].astype(str), "player": normalized["player"].astype(str)})
    out["position"] = normalized.get("position", pd.Series("UNK", index=raw.index)).map(_normalize_position)

    for col in [
        "age", "caps", "intl_goals", "club_minutes", "top5_league_minutes", "champions_league_minutes",
        "club_elo", "player_rating", "injury_severity", "xg", "xa", "goals", "assists", "shots",
        "key_passes", "tackles", "interceptions", "clearances", "aerials_won", "save_pct",
        "goals_prevented", "set_piece_xg",
    ]:
        out[col] = _to_numeric(normalized.get(col, pd.Series(0.0, index=raw.index)))

    out["market_value_eur"] = normalized.get("market_value_eur", pd.Series(0.0, index=raw.index)).map(lambda v: parse_money_to_eur(v, config.value_scale))
    out["projected_starter"] = normalized.get("projected_starter", pd.Series(np.nan, index=raw.index)).map(lambda v: _coerce_bool(v, default=np.nan))
    out["available"] = normalized.get("available", pd.Series(1.0, index=raw.index)).map(lambda v: _coerce_bool(v, default=1.0))
    out["injured"] = normalized.get("injured", pd.Series(0.0, index=raw.index)).map(lambda v: _coerce_bool(v, default=0.0))
    out["suspended"] = normalized.get("suspended", pd.Series(0.0, index=raw.index)).map(lambda v: _coerce_bool(v, default=0.0))

    # Clamp obviously bounded columns.
    out["injury_severity"] = out["injury_severity"].clip(lower=0.0, upper=1.0)
    out["save_pct"] = np.where(out["save_pct"] > 1.0, out["save_pct"] / 100.0, out["save_pct"])
    out["save_pct"] = pd.Series(out["save_pct"]).clip(lower=0.0, upper=1.0)
    return out.dropna(subset=["team", "player"])


def apply_injury_updates(players: pd.DataFrame, injuries_csv: Path | None, aliases_csv: Path | None = None) -> pd.DataFrame:
    if injuries_csv is None:
        return players
    injuries_csv = Path(injuries_csv)
    if not injuries_csv.exists():
        raise FileNotFoundError(f"Injury/suspension CSV not found: {injuries_csv}")
    updates = pd.read_csv(injuries_csv)
    if updates.empty:
        return players
    updates.columns = [_clean_col(c) for c in updates.columns]
    team_col = _first_present(list(updates.columns), TEAM_ALIASES)
    player_col = _first_present(list(updates.columns), PLAYER_ALIASES)
    if team_col is None or player_col is None:
        raise ValueError("Injury CSV must include team and player columns.")
    updates = updates.rename(columns={team_col: "team", player_col: "player"})
    updates = apply_team_aliases_to_frame(updates, aliases_csv, team_col="team")
    updates["team_key"] = updates["team"].astype(str).str.lower().str.strip()
    updates["player_key"] = updates["player"].astype(str).str.lower().str.strip()

    out = players.copy()
    out["team_key"] = out["team"].astype(str).str.lower().str.strip()
    out["player_key"] = out["player"].astype(str).str.lower().str.strip()
    out = out.merge(updates, on=["team_key", "player_key"], how="left", suffixes=("", "_update"))

    def update_bool(row: pd.Series, base_col: str) -> float:
        update_col = base_col + "_update"
        status = str(row.get("status", "")).lower()
        if update_col in row and not pd.isna(row[update_col]):
            return _coerce_bool(row[update_col], default=float(row[base_col]))
        if base_col == "injured" and any(tok in status for tok in ["inj", "out", "doubt", "question"]):
            return 1.0
        if base_col == "suspended" and any(tok in status for tok in ["susp", "ban"]):
            return 1.0
        if base_col == "available" and any(tok in status for tok in ["out", "susp", "ban"]):
            return 0.0
        return float(row[base_col])

    for col in ["available", "injured", "suspended"]:
        out[col] = out.apply(lambda r: update_bool(r, col), axis=1)
    if "injury_severity_update" in out.columns:
        out["injury_severity"] = np.where(
            out["injury_severity_update"].notna(),
            pd.to_numeric(out["injury_severity_update"], errors="coerce").fillna(out["injury_severity"]),
            out["injury_severity"],
        )
    if "minutes_restriction" in out.columns:
        out["injury_severity"] = np.maximum(out["injury_severity"], pd.to_numeric(out["minutes_restriction"], errors="coerce").fillna(0.0))
    out["injury_severity"] = pd.to_numeric(out["injury_severity"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    keep_cols = [c for c in players.columns]
    return out[keep_cols]


def add_player_scores(players: pd.DataFrame, config: PlayerFeatureConfig) -> pd.DataFrame:
    df = players.copy()
    value_score = np.log1p(df["market_value_eur"].clip(lower=0.0)) / np.log1p(120_000_000.0)
    value_score = pd.Series(value_score).clip(0.0, 1.35)
    minutes_score = np.sqrt(df["club_minutes"].clip(lower=0.0) / 3500.0).clip(0.0, 1.35)
    caps_score = np.log1p(df["caps"].clip(lower=0.0)) / np.log1p(150.0)
    club_score = ((df["club_elo"].replace(0, np.nan).fillna(1650.0) - 1500.0) / 450.0).clip(-0.5, 1.4)

    inferred = 50.0 + 27.0 * value_score + 10.0 * minutes_score + 8.0 * caps_score + 5.0 * club_score
    if (df["player_rating"] > 0).any():
        # Use user-provided rating where available, but keep inferred score for missing values.
        rating = df["player_rating"].where(df["player_rating"] > 0, inferred)
        # If ratings look like 0-1 probabilities, rescale. Otherwise keep 0-100 style.
        if float(rating.max()) <= 1.5:
            rating = 40.0 + 60.0 * rating
        df["player_score"] = rating.astype(float)
    else:
        df["player_score"] = inferred.astype(float)

    # Availability: suspended players contribute 0; injured players are reduced by severity.
    df["availability_factor"] = df["available"].clip(0.0, 1.0)
    df["availability_factor"] *= (1.0 - df["suspended"].clip(0.0, 1.0))
    df["availability_factor"] *= (1.0 - df["injured"].clip(0.0, 1.0) * df["injury_severity"].clip(0.0, 1.0))
    df["availability_factor"] = df["availability_factor"].clip(0.0, 1.0)
    df["available_player_score"] = df["player_score"] * df["availability_factor"]

    # Position-specific components combine generic quality with relevant stats.
    per90_denom = np.maximum(df["club_minutes"].to_numpy(dtype=float), 450.0) / 90.0
    attacking_signal = (df["goals"] + df["assists"] + df["xg"] + df["xa"] + 0.2 * df["shots"] + 0.4 * df["key_passes"]) / per90_denom
    defensive_signal = (df["tackles"] + df["interceptions"] + 0.5 * df["clearances"] + 0.4 * df["aerials_won"]) / per90_denom
    gk_signal = 20.0 * df["save_pct"] + 3.0 * df["goals_prevented"]
    df["attack_component"] = df["available_player_score"] + 8.0 * pd.Series(attacking_signal).clip(0.0, 8.0)
    df["defense_component"] = df["available_player_score"] + 5.0 * pd.Series(defensive_signal).clip(0.0, 8.0)
    df["goalkeeper_component"] = df["available_player_score"] + gk_signal.fillna(0.0)
    df["midfield_component"] = df["available_player_score"] + 3.0 * pd.Series(attacking_signal).clip(0.0, 8.0) + 3.0 * pd.Series(defensive_signal).clip(0.0, 8.0)
    return df


def _top_mean(s: pd.Series, n: int, default: float = 0.0) -> float:
    vals = pd.to_numeric(s, errors="coerce").dropna().sort_values(ascending=False).head(n)
    if vals.empty:
        return default
    return float(vals.mean())


def _top_sum(s: pd.Series, n: int, default: float = 0.0) -> float:
    vals = pd.to_numeric(s, errors="coerce").dropna().sort_values(ascending=False).head(n)
    if vals.empty:
        return default
    return float(vals.sum())


def _safe_weighted_average(values: pd.Series, weights: pd.Series, default: float = 0.0) -> float:
    v = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    if w.sum() <= 0:
        return float(default)
    return float(np.average(v, weights=w))


def infer_projected_starters(df: pd.DataFrame, config: PlayerFeatureConfig) -> pd.DataFrame:
    out = df.copy()
    explicit = out["projected_starter"].notna().any()
    if config.starter_mode == "explicit" and explicit:
        out["starter_weight"] = out["projected_starter"].fillna(0.0).clip(0.0, 1.0)
        return out
    if config.starter_mode == "explicit_or_score" and explicit:
        out["starter_weight"] = out["projected_starter"].fillna(0.0).clip(0.0, 1.0)
        # If fewer than 8 starters are marked, fill remaining likely starters by score.
        for team, idx in out.groupby("team").groups.items():
            marked = float(out.loc[idx, "starter_weight"].sum())
            remaining = max(0, config.starter_count - int(round(marked)))
            if remaining > 0:
                candidates = out.loc[idx][out.loc[idx, "starter_weight"] <= 0].sort_values("available_player_score", ascending=False).head(remaining).index
                out.loc[candidates, "starter_weight"] = 1.0
        return out
    out["starter_weight"] = 0.0
    for team, idx in out.groupby("team").groups.items():
        top_idx = out.loc[idx].sort_values("available_player_score", ascending=False).head(config.starter_count).index
        out.loc[top_idx, "starter_weight"] = 1.0
    return out


def aggregate_team_squad_features(players: pd.DataFrame, config: PlayerFeatureConfig | None = None) -> pd.DataFrame:
    config = config or PlayerFeatureConfig()
    if players.empty:
        raise ValueError("Player pool is empty; cannot build squad features.")
    df = add_player_scores(players, config)
    df = infer_projected_starters(df, config)

    rows: list[dict[str, float | str]] = []
    for team, g in df.groupby("team", sort=True):
        g = g.sort_values("available_player_score", ascending=False).head(config.squad_size).copy()
        starters = g[g["starter_weight"] > 0].sort_values("available_player_score", ascending=False).head(config.starter_count)
        bench = g.drop(starters.index, errors="ignore").sort_values("available_player_score", ascending=False)
        available = g[g["availability_factor"] > 0.05]
        pos = {p: g[g["position"] == p] for p in ["GK", "DEF", "MID", "FWD", "UNK"]}
        starters_available = float((starters["availability_factor"] > 0.5).mean()) if len(starters) else 0.0

        row: dict[str, float | str] = {
            "team": team,
            "n_players": float(len(g)),
            "n_available": float(len(available)),
            "n_projected_starters": float(len(starters)),
            "availability_rate": float(len(available) / max(len(g), 1)),
            "starter_availability_rate": starters_available,
            "injury_penalty": float(np.average(g["injured"] * g["injury_severity"], weights=np.maximum(g["player_score"], 1.0))) if len(g) else 0.0,
            "suspension_penalty": float(np.average(g["suspended"], weights=np.maximum(g["player_score"], 1.0))) if len(g) else 0.0,
            "squad_market_value": float(g["market_value_eur"].sum()),
            "available_squad_market_value": float((g["market_value_eur"] * g["availability_factor"]).sum()),
            "starting_xi_market_value": float(starters["market_value_eur"].sum()),
            "log_squad_market_value": float(np.log1p(g["market_value_eur"].sum())),
            "log_available_squad_market_value": float(np.log1p((g["market_value_eur"] * g["availability_factor"]).sum())),
            "log_starting_xi_market_value": float(np.log1p(starters["market_value_eur"].sum())),
            "avg_age": float(g["age"].replace(0, np.nan).mean()) if g["age"].replace(0, np.nan).notna().any() else 0.0,
            "weighted_avg_age": _safe_weighted_average(g["age"], g["available_player_score"], 0.0),
            "avg_caps": float(g["caps"].mean()),
            "total_caps": float(g["caps"].sum()),
            "total_international_goals": float(g["intl_goals"].sum()),
            "club_minutes_total": float(g["club_minutes"].sum()),
            "top11_club_minutes": _top_sum(g["club_minutes"], 11),
            "top5_league_minutes": float(g["top5_league_minutes"].sum()),
            "champions_league_minutes": float(g["champions_league_minutes"].sum()),
            "team_player_score_avg": float(g["available_player_score"].mean()),
            "team_player_score_top11": _top_mean(g["available_player_score"], 11),
            "team_player_score_top23": _top_mean(g["available_player_score"], 23),
            "starting_xi_score": float(starters["available_player_score"].mean()) if len(starters) else _top_mean(g["available_player_score"], 11),
            "bench_depth_score": float(bench.head(12)["available_player_score"].mean()) if len(bench) else 0.0,
            "depth_score": _top_mean(g["available_player_score"], min(23, len(g))),
            "goalkeeper_strength": _top_mean(pos["GK"]["goalkeeper_component"], 2),
            "defense_strength": _top_mean(pos["DEF"]["defense_component"], 8),
            "midfield_strength": _top_mean(pos["MID"]["midfield_component"], 8),
            "attack_strength": _top_mean(pos["FWD"]["attack_component"], 6),
            "gk_depth_score": _top_mean(pos["GK"]["available_player_score"], 3),
            "defense_depth_score": _top_mean(pos["DEF"]["available_player_score"], 8),
            "midfield_depth_score": _top_mean(pos["MID"]["available_player_score"], 8),
            "attack_depth_score": _top_mean(pos["FWD"]["available_player_score"], 6),
            "set_piece_strength": _top_sum(g["set_piece_xg"], 8),
            "n_gk": float(len(pos["GK"])),
            "n_def": float(len(pos["DEF"])),
            "n_mid": float(len(pos["MID"])),
            "n_fwd": float(len(pos["FWD"])),
        }
        # Make missing position groups less damaging by falling back to top-score aggregates.
        if row["goalkeeper_strength"] == 0.0:
            row["goalkeeper_strength"] = _top_mean(g["available_player_score"], 1)
        if row["defense_strength"] == 0.0:
            row["defense_strength"] = _top_mean(g["available_player_score"], 8)
        if row["midfield_strength"] == 0.0:
            row["midfield_strength"] = _top_mean(g["available_player_score"], 8)
        if row["attack_strength"] == 0.0:
            row["attack_strength"] = _top_mean(g["available_player_score"], 6)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("team").reset_index(drop=True)


def load_player_pool(
    players_csv: Path,
    aliases_csv: Path | None = None,
    injuries_csv: Path | None = None,
    config: PlayerFeatureConfig | None = None,
) -> pd.DataFrame:
    config = config or PlayerFeatureConfig()
    players_csv = Path(players_csv)
    if not players_csv.exists():
        raise FileNotFoundError(f"Player pool CSV not found: {players_csv}")
    raw = pd.read_csv(players_csv)
    raw = apply_team_aliases_to_frame(raw, aliases_csv, team_col=_first_present([_clean_col(c) for c in raw.columns], TEAM_ALIASES) or "team")
    players = _standardize_player_columns(raw, config)
    players = apply_team_aliases_to_frame(players, aliases_csv, team_col="team")
    players = apply_injury_updates(players, injuries_csv, aliases_csv=aliases_csv)
    return players


def build_team_squad_features_from_players(
    players_csv: Path,
    aliases_csv: Path | None = None,
    injuries_csv: Path | None = None,
    config: PlayerFeatureConfig | None = None,
) -> pd.DataFrame:
    players = load_player_pool(players_csv, aliases_csv=aliases_csv, injuries_csv=injuries_csv, config=config)
    return aggregate_team_squad_features(players, config=config)


def load_expected_teams(path: Path | None) -> list[str]:
    if path is None or not Path(path).exists():
        return []
    df = pd.read_csv(path)
    if "team" not in df.columns:
        raise ValueError("Teams CSV must contain a team column.")
    return [str(x) for x in df["team"].dropna().unique().tolist()]


def coverage_report(features: pd.DataFrame, expected_teams: Sequence[str]) -> pd.DataFrame:
    observed = set(features["team"].astype(str)) if "team" in features.columns else set()
    rows = []
    for team in expected_teams:
        rows.append({"team": team, "has_squad_features": team in observed})
    return pd.DataFrame(rows)
