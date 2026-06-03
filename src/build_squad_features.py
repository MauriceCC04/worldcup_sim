from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from player_features import (
    PlayerFeatureConfig,
    build_team_squad_features_from_players,
    coverage_report,
    load_expected_teams,
    load_player_pool,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build team-level squad features from a real player-level CSV.")
    parser.add_argument("--players", type=Path, required=True, help="Player pool CSV with one row per player.")
    parser.add_argument("--out", type=Path, default=Path("data/team_squad_features_2026_built.csv"))
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--injuries", type=Path, default=None, help="Optional player injury/suspension update CSV.")
    parser.add_argument("--teams", type=Path, default=Path("data/teams_2026_seed.csv"), help="Optional team list for coverage reporting.")
    parser.add_argument("--coverage-out", type=Path, default=None)
    parser.add_argument("--value-scale", choices=["auto", "eur", "million_eur"], default="auto")
    parser.add_argument("--starter-mode", choices=["explicit", "score", "explicit_or_score"], default="explicit_or_score")
    parser.add_argument("--squad-size", type=int, default=26)
    parser.add_argument("--starter-count", type=int, default=11)
    parser.add_argument("--write-normalized-players", type=Path, default=None, help="Optional path to save normalized player rows for auditing.")
    parser.add_argument("--strict-coverage", action="store_true", help="Fail if any expected World Cup team has no player rows.")
    args = parser.parse_args()

    config = PlayerFeatureConfig(value_scale=args.value_scale, starter_mode=args.starter_mode, squad_size=args.squad_size, starter_count=args.starter_count)
    players = load_player_pool(args.players, aliases_csv=args.aliases, injuries_csv=args.injuries, config=config)
    features = build_team_squad_features_from_players(args.players, aliases_csv=args.aliases, injuries_csv=args.injuries, config=config)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.out, index=False)
    print(f"Saved squad features for {len(features)} teams to {args.out}")

    if args.write_normalized_players:
        args.write_normalized_players.parent.mkdir(parents=True, exist_ok=True)
        players.to_csv(args.write_normalized_players, index=False)
        print(f"Saved normalized player pool to {args.write_normalized_players}")

    expected = load_expected_teams(args.teams)
    if expected:
        cov = coverage_report(features, expected)
        missing = cov[~cov["has_squad_features"]]
        coverage_path = args.coverage_out or args.out.with_name(args.out.stem + "_coverage.csv")
        coverage_path.parent.mkdir(parents=True, exist_ok=True)
        cov.to_csv(coverage_path, index=False)
        print(f"Coverage: {int(cov['has_squad_features'].sum())}/{len(cov)} expected teams have squad features.")
        if not missing.empty:
            print("Missing teams:")
            print(missing["team"].to_string(index=False))
            if args.strict_coverage:
                raise SystemExit("Strict coverage failed: at least one expected team has no squad features.")

    display_cols = [
        "team", "squad_market_value", "starting_xi_market_value", "availability_rate",
        "goalkeeper_strength", "defense_strength", "midfield_strength", "attack_strength", "depth_score",
    ]
    print(features[[c for c in display_cols if c in features.columns]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
