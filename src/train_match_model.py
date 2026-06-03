"""Train a machine-learning expected-goals model for the World Cup simulator.

This script expects the public international-results CSV format used by
martj42/international_results:

    date,home_team,away_team,home_score,away_score,tournament,city,country,neutral

It builds pre-match features with rolling Elo ratings, rolling goals-for/goals-
against form, rest days, venue flags, and tournament type. It then trains a
PoissonRegressor to predict goals for a focal team.

Usage:
    python src/train_match_model.py \
        --matches data/results.csv \
        --out-dir models \
        --since 2010-01-01 \
        --cutoff 2026-06-01
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from match_models import DEFAULT_TEAM_STATE, FEATURES
from squad_features import add_squad_features_to_training, load_squad_features, merge_squad_feature_frames
from player_features import PlayerFeatureConfig, build_team_squad_features_from_players

HOST_NATIONS = {"Mexico", "Canada", "United States"}


@dataclass
class TeamState:
    rating: float = 1500.0
    gf_ema: float = DEFAULT_TEAM_STATE["gf_ema"]
    ga_ema: float = DEFAULT_TEAM_STATE["ga_ema"]
    matches: int = 0
    last_date: pd.Timestamp | None = None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "t", "yes", "y"}


def apply_name_aliases(matches: pd.DataFrame, aliases_csv: Path | None) -> pd.DataFrame:
    if aliases_csv is None or not aliases_csv.exists():
        return matches
    aliases = pd.read_csv(aliases_csv)
    if not {"source", "target"}.issubset(aliases.columns):
        raise ValueError("Alias CSV must contain source,target columns.")
    mapping = {str(row["source"]): str(row["target"]) for _, row in aliases.iterrows()}
    out = matches.copy()
    for col in ["home_team", "away_team"]:
        if col in out.columns:
            out[col] = out[col].replace(mapping)
    return out


def _is_competitive(tournament: str) -> float:
    t = str(tournament).lower()
    if "friendly" in t:
        return 0.0
    return 1.0


def _is_qualifier(tournament: str) -> float:
    t = str(tournament).lower()
    return float("qualification" in t or "qualifier" in t)


def _is_world_cup(tournament: str) -> float:
    return float(str(tournament).strip().lower() == "fifa world cup")


def _k_factor(tournament: str) -> float:
    t = str(tournament).lower()
    if t == "fifa world cup":
        return 60.0
    if "continental" in t or "nations league" in t:
        return 35.0
    if "qualification" in t or "qualifier" in t:
        return 40.0
    if "friendly" in t:
        return 15.0
    return 25.0


def _match_weight(tournament: str, date: pd.Timestamp, cutoff: pd.Timestamp) -> float:
    # Downweight friendlies and very old matches. Recent competitive matches matter most.
    competitive = _is_competitive(tournament)
    base = 0.65 if competitive == 0.0 else 1.0
    age_years = max(0.0, (cutoff - date).days / 365.25)
    recency = 0.55 + 0.45 * math.exp(-age_years / 4.0)
    if _is_world_cup(tournament):
        base *= 1.25
    if _is_qualifier(tournament):
        base *= 1.10
    return float(base * recency)


def _result_score(goals_for: int, goals_against: int) -> float:
    if goals_for > goals_against:
        return 1.0
    if goals_for == goals_against:
        return 0.5
    return 0.0


def _elo_expected(rating_a: float, rating_b: float, home_advantage: float = 0.0) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(rating_a + home_advantage - rating_b) / 400.0))


def _rest_days(state: TeamState, match_date: pd.Timestamp) -> float:
    if state.last_date is None:
        return 30.0
    days = (match_date - state.last_date).days
    return float(np.clip(days, 0, 90))


def _feature_dict(
    focal: TeamState,
    opponent: TeamState,
    rest_focal: float,
    rest_opp: float,
    neutral: bool,
    is_home: bool,
    tournament: str,
) -> Dict[str, float]:
    return {
        "rating_diff": focal.rating - opponent.rating,
        "focal_gf_ema": focal.gf_ema,
        "focal_ga_ema": focal.ga_ema,
        "opp_gf_ema": opponent.gf_ema,
        "opp_ga_ema": opponent.ga_ema,
        "rest_days_diff": rest_focal - rest_opp,
        "neutral": float(neutral),
        "is_home": float(is_home),
        "competitive": _is_competitive(tournament),
        "world_cup": _is_world_cup(tournament),
        "qualifier": _is_qualifier(tournament),
    }


def build_training_frame(
    raw_matches: pd.DataFrame,
    since: str = "2010-01-01",
    cutoff: str = "2026-06-01",
    ema_alpha: float = 0.12,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "tournament",
        "neutral",
    }
    missing = sorted(required - set(raw_matches.columns))
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    matches = raw_matches.copy()
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    matches["home_score"] = matches["home_score"].astype(int)
    matches["away_score"] = matches["away_score"].astype(int)
    matches["neutral"] = matches["neutral"].map(_as_bool)

    since_ts = pd.Timestamp(since)
    cutoff_ts = pd.Timestamp(cutoff)
    matches = matches[(matches["date"] >= since_ts) & (matches["date"] < cutoff_ts)]
    matches = matches.sort_values("date").reset_index(drop=True)

    states: Dict[str, TeamState] = defaultdict(TeamState)
    rows: List[Dict[str, object]] = []

    for match_id, (_, m) in enumerate(matches.iterrows()):
        date = m["date"]
        home = str(m["home_team"])
        away = str(m["away_team"])
        hg = int(m["home_score"])
        ag = int(m["away_score"])
        tournament = str(m.get("tournament", ""))
        neutral = bool(m["neutral"])

        hs = states[home]
        as_ = states[away]
        rest_home = _rest_days(hs, date)
        rest_away = _rest_days(as_, date)

        home_features = _feature_dict(hs, as_, rest_home, rest_away, neutral, not neutral, tournament)
        away_features = _feature_dict(as_, hs, rest_away, rest_home, neutral, False, tournament)

        rows.append({
            "match_id": match_id,
            "side": "home",
            "date": date,
            "team": home,
            "opponent": away,
            "goals_for": hg,
            "weight": _match_weight(tournament, date, cutoff_ts),
            **home_features,
        })
        rows.append({
            "match_id": match_id,
            "side": "away",
            "date": date,
            "team": away,
            "opponent": home,
            "goals_for": ag,
            "weight": _match_weight(tournament, date, cutoff_ts),
            **away_features,
        })

        # Elo update from pre-match ratings.
        home_adv = 0.0 if neutral else 70.0
        expected_home = _elo_expected(hs.rating, as_.rating, home_advantage=home_adv)
        score_home = _result_score(hg, ag)
        k = _k_factor(tournament)
        margin_multiplier = math.log(abs(hg - ag) + 1.0) + 1.0
        delta = k * margin_multiplier * (score_home - expected_home)
        hs.rating += delta
        as_.rating -= delta

        # Update rolling scoring/defending form after the match.
        hs.gf_ema = (1 - ema_alpha) * hs.gf_ema + ema_alpha * hg
        hs.ga_ema = (1 - ema_alpha) * hs.ga_ema + ema_alpha * ag
        as_.gf_ema = (1 - ema_alpha) * as_.gf_ema + ema_alpha * ag
        as_.ga_ema = (1 - ema_alpha) * as_.ga_ema + ema_alpha * hg
        hs.matches += 1
        as_.matches += 1
        hs.last_date = date
        as_.last_date = date

    training = pd.DataFrame(rows)
    team_state_rows = []
    for team, s in sorted(states.items()):
        rest = 30.0 if s.last_date is None else float(np.clip((cutoff_ts - s.last_date).days, 0, 90))
        team_state_rows.append({
            "team": team,
            "rating": s.rating,
            "gf_ema": s.gf_ema,
            "ga_ema": s.ga_ema,
            "rest_days": rest,
            "matches": s.matches,
            "last_date": s.last_date.date().isoformat() if s.last_date is not None else "",
        })
    team_state = pd.DataFrame(team_state_rows)
    return training, team_state


def train_poisson_model(
    matches_csv: Path,
    out_dir: Path,
    since: str,
    cutoff: str,
    validation_start: str | None = None,
    aliases_csv: Path | None = None,
    squad_features_csv: Path | None = None,
    player_features_csv: Path | None = None,
    injuries_csv: Path | None = None,
    player_value_scale: str = "auto",
) -> None:
    raw = pd.read_csv(matches_csv)
    raw = apply_name_aliases(raw, aliases_csv)
    training, team_state = build_training_frame(raw, since=since, cutoff=cutoff)
    if training.empty:
        raise ValueError("No matches remained after date filtering. Adjust --since/--cutoff.")
    manual_squad_df, _manual_cols = load_squad_features(squad_features_csv)
    player_squad_df = None
    if player_features_csv is not None:
        player_squad_df = build_team_squad_features_from_players(
            player_features_csv,
            aliases_csv=aliases_csv,
            injuries_csv=injuries_csv,
            config=PlayerFeatureConfig(value_scale=player_value_scale),
        )
    squad_df, squad_cols = merge_squad_feature_frames([manual_squad_df, player_squad_df])
    squad_feature_names: list[str] = []
    if squad_df is not None and squad_cols:
        training, squad_feature_names = add_squad_features_to_training(training, squad_df, squad_cols)
    features = list(FEATURES) + list(squad_feature_names)

    if validation_start is None:
        cutoff_ts = pd.Timestamp(cutoff)
        validation_start_ts = cutoff_ts - pd.DateOffset(years=2)
    else:
        validation_start_ts = pd.Timestamp(validation_start)

    train_mask = training["date"] < validation_start_ts
    if train_mask.sum() < 100 or (~train_mask).sum() < 20:
        # Small datasets may not have enough data for a temporal split.
        rng = np.random.default_rng(7)
        train_mask = pd.Series(rng.random(len(training)) < 0.8, index=training.index)

    x_train = training.loc[train_mask, features]
    y_train = training.loc[train_mask, "goals_for"].astype(float)
    w_train = training.loc[train_mask, "weight"].astype(float)
    x_valid = training.loc[~train_mask, features]
    y_valid = training.loc[~train_mask, "goals_for"].astype(float)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                features,
            )
        ],
        remainder="drop",
    )
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", PoissonRegressor(alpha=0.03, max_iter=1500)),
    ])
    pipeline.fit(x_train, y_train, model__sample_weight=w_train)

    preds = np.clip(pipeline.predict(x_valid), 1e-6, None)
    metrics = {
        "n_training_rows": int(len(training)),
        "n_train_rows": int(train_mask.sum()),
        "n_validation_rows": int((~train_mask).sum()),
        "since": since,
        "cutoff": cutoff,
        "validation_start": validation_start_ts.date().isoformat(),
        "validation_mae_goals": float(mean_absolute_error(y_valid, preds)),
        "validation_poisson_deviance": float(mean_poisson_deviance(y_valid, preds)),
        "features": features,
        "squad_features": list(squad_cols),
        "player_features_csv": str(player_features_csv) if player_features_csv else None,
        "injuries_csv": str(injuries_csv) if injuries_csv else None,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / "goals_for_poisson.joblib")
    team_state.to_csv(out_dir / "team_state.csv", index=False)
    if squad_df is not None and squad_cols:
        squad_df.to_csv(out_dir / "squad_features.csv", index=False)
        (out_dir / "squad_feature_columns.json").write_text(json.dumps(list(squad_cols), indent=2))
    (out_dir / "features.json").write_text(json.dumps(features, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("Saved trained model artifacts to", out_dir)
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an expected-goals model from historical international results.")
    parser.add_argument("--matches", type=Path, required=True, help="CSV in martj42/international_results results.csv format.")
    parser.add_argument("--out-dir", type=Path, default=Path("models"), help="Directory for trained artifacts.")
    parser.add_argument("--since", default="2010-01-01", help="Earliest match date to use.")
    parser.add_argument("--cutoff", default="2026-06-01", help="Use matches before this date.")
    parser.add_argument("--validation-start", default=None, help="First date for validation split. Defaults to cutoff minus two years.")
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"), help="Optional source,target team-name alias CSV.")
    parser.add_argument("--squad-features", type=Path, default=None, help="Optional team-level squad/player feature CSV with a team column and numeric features.")
    parser.add_argument("--player-features", type=Path, default=None, help="Optional player-level CSV. If supplied, team squad features are built automatically and merged with --squad-features.")
    parser.add_argument("--injuries", type=Path, default=None, help="Optional injury/suspension CSV applied to --player-features before aggregation.")
    parser.add_argument("--player-value-scale", choices=["auto", "eur", "million_eur"], default="auto")
    args = parser.parse_args()
    train_poisson_model(args.matches, args.out_dir, args.since, args.cutoff, args.validation_start, args.aliases, args.squad_features, args.player_features, args.injuries, args.player_value_scale)


if __name__ == "__main__":
    main()
