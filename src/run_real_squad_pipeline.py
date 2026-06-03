from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def maybe_add(cmd: list[str], flag: str, path: Path | None) -> None:
    if path is not None:
        cmd.extend([flag, str(path)])


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command pipeline: fetch squads, enrich player data, train, simulate, and optionally plot calibration.")
    parser.add_argument("--sims", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--matches", type=Path, default=Path("data/results.csv"))
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--teams", type=Path, default=Path("data/tournaments/worldcup_2026_groups.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/selected"))
    parser.add_argument("--predictions", type=Path, default=Path("outputs/worldcup2026_predictions.csv"))
    parser.add_argument("--since", default="2010-01-01")
    parser.add_argument("--cutoff", default="2026-06-01")
    parser.add_argument("--source-url", default="https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads")
    parser.add_argument("--skip-fetch", action="store_true", help="Use existing data/player_pool_real.csv if present.")
    parser.add_argument("--strict-squads", action="store_true")
    parser.add_argument("--no-trim-overfull-squads", action="store_true", help="Do not auto-trim overfull/preliminary source lists to 26 players before strict validation.")

    parser.add_argument("--performance", type=Path, default=None, help="Optional player-performance CSV, e.g. FBref/soccerdata/StatsBomb aggregate.")
    parser.add_argument("--market-values", type=Path, default=None, help="Optional Transfermarkt-style values CSV.")
    parser.add_argument("--club-ratings", type=Path, default=None, help="Optional club ratings CSV. If absent, the pipeline can fetch ClubElo with --fetch-clubelo.")
    parser.add_argument("--projected-lineups", type=Path, default=None, help="Optional projected lineups CSV.")
    parser.add_argument("--fetch-clubelo", action="store_true", help="Fetch ClubElo ratings for clubs in the roster and use them in enrichment.")
    parser.add_argument("--clubelo-date", default="2026-06-01")
    parser.add_argument("--club-aliases", type=Path, default=Path("data/external/club_aliases.csv"))
    parser.add_argument("--plot-calibration", action="store_true", help="Generate calibration plots after training if matplotlib is installed.")
    parser.add_argument("--third-place-allocation", type=Path, default=None, help="Optional official 2026 third-place allocation CSV.")
    parser.add_argument("--strict-third-place-allocation", action="store_true", help="Fail if the third-place allocation CSV is missing or invalid.")
    parser.add_argument("--require-third-place-allocation", action="store_true", help="Production alias for --strict-third-place-allocation.")
    args = parser.parse_args()

    py = sys.executable

    if not args.matches.exists():
        run([py, "src/download_results.py", "--out", str(args.matches)])

    raw_pool = Path("data/player_pool_real.csv")
    enriched_pool = Path("data/player_pool_enriched.csv")
    injuries = Path("data/injuries_suspensions.csv")
    squad_features = Path("data/team_squad_features.csv")

    if not args.skip_fetch:
        fetch_cmd = [
            py, "src/fetch_real_worldcup_squads.py",
            "--url", args.source_url,
            "--out", str(raw_pool),
            "--raw-out", "data/player_pool_raw.csv",
            "--injuries-out", str(injuries),
            "--validation-out", "reports/squad_validation.csv",
            "--aliases", str(args.aliases),
        ]
        if not args.no_trim_overfull_squads:
            fetch_cmd.append("--trim-overfull-squads")
        if args.strict_squads:
            fetch_cmd.append("--strict")
        run(fetch_cmd)

    club_ratings = args.club_ratings
    if args.fetch_clubelo:
        club_ratings = Path("data/external/club_ratings.csv")
        run([
            py, "src/fetch_clubelo_ratings.py",
            "--players", str(raw_pool),
            "--out", str(club_ratings),
            "--club-aliases", str(args.club_aliases),
            "--date", args.clubelo_date,
        ])

    enrich_cmd = [
        py, "src/enrich_player_pool.py",
        "--base", str(raw_pool),
        "--out", str(enriched_pool),
        "--aliases", str(args.aliases),
        "--report", "reports/player_data_enrichment_report.csv",
    ]
    maybe_add(enrich_cmd, "--performance", args.performance)
    maybe_add(enrich_cmd, "--market-values", args.market_values)
    maybe_add(enrich_cmd, "--club-ratings", club_ratings)
    maybe_add(enrich_cmd, "--lineups", args.projected_lineups)
    run(enrich_cmd)

    run([
        py, "src/build_squad_features.py",
        "--players", str(enriched_pool),
        "--injuries", str(injuries),
        "--teams", str(args.teams),
        "--aliases", str(args.aliases),
        "--out", str(squad_features),
        "--write-normalized-players", "outputs/normalized_players.csv",
        "--strict-coverage",
    ])

    run([
        py, "src/model_selection.py",
        "--matches", str(args.matches),
        "--out-dir", str(args.model_dir),
        "--since", args.since,
        "--cutoff", args.cutoff,
        "--aliases", str(args.aliases),
        "--top-k", "5",
        "--selection-mode", "diverse",
        "--selection-score", "combined",
        "--ensemble-method", "weighted",
        "--squad-features", str(squad_features),
    ])

    simulate_cmd = [
        py, "src/transition_worldcup2026_prod.py",
        "--sims", str(args.sims),
        "--seed", str(args.seed),
        "--model-dir", str(args.model_dir),
        "--out", str(args.predictions),
        "--example-match-log", "outputs/worldcup2026_transition_match_log_example.csv",
    ]
    if args.third_place_allocation is not None:
        simulate_cmd.extend(["--third-place-allocation", str(args.third_place_allocation)])
    if args.strict_third_place_allocation or args.require_third_place_allocation:
        simulate_cmd.append("--strict-third-place-allocation")
    run(simulate_cmd)

    if args.plot_calibration:
        run([
            py, "src/plot_calibration.py",
            "--oof", str(args.model_dir / "oof_wdl_predictions.csv"),
            "--out-dir", "outputs/calibration",
        ])

    print("\nPipeline complete.")
    print(f"Predictions: {args.predictions}")
    print("Raw rosters: data/player_pool_raw.csv")
    print("Enriched player pool: data/player_pool_enriched.csv")
    print("Squad features: data/team_squad_features.csv")
    print("Model artifacts: " + str(args.model_dir))


if __name__ == "__main__":
    main()
