from __future__ import annotations

"""V2 transition tournament backtests.

Adds the modelling improvements identified after validating outputs:

1. historical host handling,
2. metadata JSON,
3. filtered training artifacts,
4. optional extra tournament definitions,
5. calibration/ranking plots,
6. squad/player coverage audits.
"""

import argparse
import json
import math
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

import match_models
from model_selection import run_model_selection
from tournament_definitions import TOURNAMENTS_32, TournamentDefinition
from train_match_model import apply_name_aliases
from transition_worldcup32 import run_worldcup32_transition_simulations

STAGE_COLUMNS = [
    ("r16", "p_reach_r16", "actual_reached_r16"),
    ("qf", "p_reach_qf", "actual_reached_qf"),
    ("sf", "p_reach_sf", "actual_reached_sf"),
    ("final", "p_reach_final", "actual_reached_final"),
    ("champion", "p_champion", "actual_champion"),
]

HISTORICAL_HOSTS: dict[int, tuple[str, ...]] = {
    2014: ("Brazil",),
    2018: ("Russia",),
    2022: ("Qatar",),
}


@contextmanager
def temporary_hosts(hosts: Sequence[str]) -> Iterator[None]:
    """Temporarily replace match model host teams.

    RatingPoissonModel and TrainedPoissonModel read match_models.HOSTS at
    prediction time, including during precompute_matchups. This context lets
    historical backtests use Brazil/Russia/Qatar instead of the 2026 hosts.
    """
    old_hosts = set(match_models.HOSTS)
    match_models.HOSTS = set(hosts)
    try:
        yield
    finally:
        match_models.HOSTS = old_hosts


def completed_matches_before(matches: pd.DataFrame, since: str, cutoff: str) -> pd.DataFrame:
    out = matches.copy()
    if "date" not in out.columns:
        raise ValueError("Matches CSV must contain a date column.")
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    mask = out["date"].notna() & (out["date"] >= pd.Timestamp(since)) & (out["date"] < pd.Timestamp(cutoff))
    score_cols = [col for col in ["home_score", "away_score"] if col in out.columns]
    if len(score_cols) != 2:
        raise ValueError("Matches CSV must contain home_score and away_score columns.")
    mask &= out[score_cols].notna().all(axis=1)
    return out.loc[mask].copy()


def attach_actual_outcomes(pred: pd.DataFrame, tournament: TournamentDefinition) -> pd.DataFrame:
    out = pred.copy()
    r16 = set(tournament.r16_teams)
    qf = set(tournament.qf_teams)
    sf = set(tournament.semifinalists)
    finalists = set(tournament.finalists)
    out["year"] = tournament.year
    out["actual_reached_r16"] = out["team"].isin(r16)
    out["actual_reached_qf"] = out["team"].isin(qf)
    out["actual_reached_sf"] = out["team"].isin(sf)
    out["actual_reached_final"] = out["team"].isin(finalists)
    out["actual_champion"] = out["team"].eq(tournament.champion)
    return out[["year"] + [c for c in out.columns if c != "year"]]


def brier_binary(pred: Iterable[float], actual: Iterable[bool | int | float]) -> float:
    p = np.asarray(list(pred), dtype=float)
    y = np.asarray(list(actual), dtype=float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def summarize_backtest(pred: pd.DataFrame, tournament: TournamentDefinition, hosts: Sequence[str]) -> dict[str, object]:
    ranked = pred.sort_values("p_champion", ascending=False).reset_index(drop=True)
    champion_idx = ranked.index[ranked["team"] == tournament.champion].tolist()
    champion_rank = int(champion_idx[0]) + 1 if champion_idx else None
    champion_prob = float(ranked.loc[ranked["team"] == tournament.champion, "p_champion"].iloc[0]) if champion_idx else float("nan")
    top4 = set(ranked.head(4)["team"])
    top8 = set(ranked.head(8)["team"])
    semifinalists = set(tournament.semifinalists)
    finalists = set(tournament.finalists)
    row: dict[str, object] = {
        "year": tournament.year,
        "hosts": ";".join(hosts),
        "champion": tournament.champion,
        "actual_champion_rank": champion_rank,
        "champion_pre_tournament_probability": champion_prob,
        "champion_log_score": float(-math.log(max(1e-12, champion_prob))) if not math.isnan(champion_prob) else float("nan"),
        "champion_in_top4": tournament.champion in top4,
        "champion_in_top8": tournament.champion in top8,
        "top4_hit_rate_semifinalists": float(len(semifinalists & top4) / 4.0),
        "top8_hit_rate_semifinalists": float(len(semifinalists & top8) / 4.0),
        "top8_hit_rate_finalists": float(len(finalists & top8) / 2.0),
    }
    for stage, prob_col, actual_col in STAGE_COLUMNS:
        row[f"{stage}_brier"] = brier_binary(pred[prob_col], pred[actual_col])
    return row


def stage_calibration(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for stage, prob_col, actual_col in STAGE_COLUMNS:
        work = df[[prob_col, actual_col]].dropna().copy()
        work[prob_col] = work[prob_col].clip(0.0, 1.0)
        work["bucket"] = pd.cut(work[prob_col], bins=edges, include_lowest=True)
        for bucket, g in work.groupby("bucket", observed=True):
            mean_pred = float(g[prob_col].mean())
            actual_rate = float(g[actual_col].astype(float).mean())
            err = abs(mean_pred - actual_rate)
            rows.append({
                "stage": stage,
                "bucket": str(bucket),
                "count": int(len(g)),
                "mean_predicted": mean_pred,
                "actual_frequency": actual_rate,
                "calibration_error": err,
                "weighted_abs_error": err * len(g) / max(1, len(work)),
            })
    return pd.DataFrame(rows)


def ranking_summary(all_predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year, pred in all_predictions.groupby("year"):
        ranked = pred.sort_values("p_champion", ascending=False).reset_index(drop=True)
        for k in [1, 2, 4, 8, 16]:
            top = ranked.head(k)
            rows.append({
                "year": int(year),
                "top_k": k,
                "champion_hit": bool(top["actual_champion"].astype(bool).any()),
                "finalists_hit": int(top["actual_reached_final"].astype(bool).sum()),
                "semifinalists_hit": int(top["actual_reached_sf"].astype(bool).sum()),
                "qf_hit": int(top["actual_reached_qf"].astype(bool).sum()),
                "r16_hit": int(top["actual_reached_r16"].astype(bool).sum()),
            })
    return pd.DataFrame(rows)


def load_extra_tournaments(path: Path | None) -> dict[int, TournamentDefinition]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("tournaments", [])
    out: dict[int, TournamentDefinition] = {}
    for item in items:
        t = TournamentDefinition(
            year=int(item["year"]),
            cutoff=str(item["cutoff"]),
            groups={str(k): list(v) for k, v in item["groups"].items()},
            champion=str(item["champion"]),
            finalists=tuple(item["finalists"]),
            semifinalists=tuple(item["semifinalists"]),
            r16_teams=tuple(item["r16_teams"]),
            qf_teams=tuple(item["qf_teams"]),
        )
        out[t.year] = t
    return out


def hosts_for_tournament(year: int, extra_hosts: Mapping[int, Sequence[str]] | None = None) -> tuple[str, ...]:
    if extra_hosts and year in extra_hosts:
        return tuple(extra_hosts[year])
    return HISTORICAL_HOSTS.get(year, ())


def load_extra_hosts(path: Path | None) -> dict[int, tuple[str, ...]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(year): tuple(hosts) for year, hosts in raw.items()}


def write_squad_coverage_report(player_pool: Path | None, squad_features: Path | None, out_dir: Path) -> None:
    rows: list[dict[str, object]] = []
    if player_pool and player_pool.exists():
        players = pd.read_csv(player_pool)
        if "team" in players.columns:
            for team, g in players.groupby("team"):
                row: dict[str, object] = {"source": "player_pool", "team": team, "n_players": int(len(g))}
                for col in ["projected_starter", "club_minutes", "top5_league_minutes", "champions_league_minutes", "market_value_eur", "intl_caps", "intl_goals"]:
                    if col in g.columns:
                        numeric = pd.to_numeric(g[col], errors="coerce")
                        row[f"{col}_missing"] = int(numeric.isna().sum())
                        row[f"{col}_zero"] = int((numeric.fillna(0) == 0).sum())
                rows.append(row)
    if squad_features and squad_features.exists():
        squads = pd.read_csv(squad_features)
        if "team" in squads.columns:
            for _, r in squads.iterrows():
                rows.append({
                    "source": "team_squad_features",
                    "team": r["team"],
                    "n_players": int(r.get("n_players", 0)),
                    "n_available": int(r.get("n_available", 0)),
                    "n_projected_starters": int(r.get("n_projected_starters", 0)),
                    "availability_rate": float(r.get("availability_rate", np.nan)),
                })
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "squad_coverage_report.csv", index=False)


def make_plots(out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    calib_path = out_dir / "stage_calibration.csv"
    summary_path = out_dir / "backtest_summary.csv"
    ranking_path = out_dir / "ranking_summary.csv"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if calib_path.exists():
        calib = pd.read_csv(calib_path)
        for stage, g in calib.groupby("stage"):
            if g.empty:
                continue
            fig = plt.figure()
            ax = fig.add_subplot(111)
            ax.scatter(g["mean_predicted"], g["actual_frequency"])
            ax.plot([0, 1], [0, 1], linestyle="--")
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Actual frequency")
            ax.set_title(f"Stage calibration: {stage}")
            fig.tight_layout()
            fig.savefig(plots_dir / f"calibration_{stage}.png", dpi=160)
            plt.close(fig)

    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.bar(summary["year"].astype(str), summary["actual_champion_rank"])
        ax.set_xlabel("Tournament year")
        ax.set_ylabel("Actual champion rank by title probability")
        ax.set_title("Champion pre-tournament rank")
        fig.tight_layout()
        fig.savefig(plots_dir / "champion_rank_by_year.png", dpi=160)
        plt.close(fig)

    if ranking_path.exists():
        ranking = pd.read_csv(ranking_path)
        agg = ranking.groupby("top_k", as_index=False)["semifinalists_hit"].mean()
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(agg["top_k"], agg["semifinalists_hit"], marker="o")
        ax.set_xlabel("Top-k by title probability")
        ax.set_ylabel("Average semifinalists captured")
        ax.set_title("Ranking quality")
        fig.tight_layout()
        fig.savefig(plots_dir / "ranking_semifinalists_hit.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 backtest for transition-engine tournament probabilities.")
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--years", nargs="*", type=int, default=[2014, 2018, 2022])
    parser.add_argument("--since", default="2002-01-01")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/backtests_transition_v2"))
    parser.add_argument("--models-root", type=Path, default=Path("models/transition_backtests_v2"))
    parser.add_argument("--sims", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selection-mode", choices=["best", "diverse"], default="diverse")
    parser.add_argument("--selection-score", choices=["combined", "poisson", "wdl"], default="combined")
    parser.add_argument("--ensemble-method", choices=["weighted", "stacked"], default="weighted")
    parser.add_argument("--include-slow", action="store_true")
    parser.add_argument("--include-external", action="store_true")
    parser.add_argument("--reuse-models", action="store_true")
    parser.add_argument("--squad-features", type=Path, default=None)
    parser.add_argument("--player-pool", type=Path, default=None)
    parser.add_argument("--extra-tournaments-json", type=Path, default=None)
    parser.add_argument("--extra-hosts-json", type=Path, default=None)
    parser.add_argument("--plot-calibration", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.models_root.mkdir(parents=True, exist_ok=True)

    tournaments = dict(TOURNAMENTS_32)
    tournaments.update(load_extra_tournaments(args.extra_tournaments_json))
    extra_hosts = load_extra_hosts(args.extra_hosts_json)

    raw = pd.read_csv(args.matches)
    raw = apply_name_aliases(raw, args.aliases)
    raw_path = args.out_dir / "_matches_aliases_applied_raw.csv"
    raw.to_csv(raw_path, index=False)

    all_predictions: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    metadata: dict[str, Any] = {
        "script": "backtest_transition_tournaments_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "years": args.years,
        "sims": args.sims,
        "seed": args.seed,
        "since": args.since,
        "models_root": str(args.models_root),
        "selection_mode": args.selection_mode,
        "selection_score": args.selection_score,
        "ensemble_method": args.ensemble_method,
        "raw_aliases_applied_csv": str(raw_path),
        "tournaments": {},
    }

    for year in args.years:
        if year not in tournaments:
            raise ValueError(f"No tournament definition for {year}. Available: {sorted(tournaments)}")
        tournament = tournaments[year]
        hosts = hosts_for_tournament(year, extra_hosts)
        filtered = completed_matches_before(raw, since=args.since, cutoff=tournament.cutoff)
        filtered_path = args.out_dir / f"_matches_training_filtered_{year}.csv"
        filtered.to_csv(filtered_path, index=False)
        model_dir = args.models_root / f"worldcup_{year}"

        metadata["tournaments"][str(year)] = {
            "cutoff": tournament.cutoff,
            "hosts": list(hosts),
            "training_rows": int(len(filtered)),
            "training_csv": str(filtered_path),
            "model_dir": str(model_dir),
        }

        with temporary_hosts(hosts):
            if not (args.reuse_models and (model_dir / "score_ensemble.joblib").exists()):
                run_model_selection(
                    matches_csv=filtered_path,
                    out_dir=model_dir,
                    since=args.since,
                    cutoff=tournament.cutoff,
                    aliases_csv=None,
                    top_k=args.top_k,
                    include_slow=args.include_slow,
                    include_external=args.include_external,
                    random_state=args.seed,
                    selection_mode=args.selection_mode,
                    selection_score=args.selection_score,
                    squad_features_csv=args.squad_features,
                    ensemble_method=args.ensemble_method,
                )
            pred = run_worldcup32_transition_simulations(tournament.groups, model_dir=model_dir, sims=args.sims, seed=args.seed + year)

        pred = attach_actual_outcomes(pred, tournament)
        pred["hosts"] = ";".join(hosts)
        pred.to_csv(args.out_dir / f"worldcup_{year}_predictions.csv", index=False)
        all_predictions.append(pred)
        summary_rows.append(summarize_backtest(pred, tournament, hosts))

    combined = pd.concat(all_predictions, ignore_index=True)
    combined.to_csv(args.out_dir / "all_predictions.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / "backtest_summary.csv", index=False)
    stage_calibration(combined).to_csv(args.out_dir / "stage_calibration.csv", index=False)
    ranking_summary(combined).to_csv(args.out_dir / "ranking_summary.csv", index=False)
    write_squad_coverage_report(args.player_pool, args.squad_features, args.out_dir)
    (args.out_dir / "backtest_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.plot_calibration:
        make_plots(args.out_dir)
    print(summary.to_string(index=False))
    print(f"\nSaved V2 transition backtest outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
