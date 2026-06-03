from __future__ import annotations

"""Backtest tournament-level probabilities with the transition engine."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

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


def brier_binary(pred, actual) -> float:
    p = np.asarray(list(pred), dtype=float)
    y = np.asarray(list(actual), dtype=float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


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
    cols = ["year"] + [c for c in out.columns if c != "year"]
    return out[cols]


def summarize_backtest(pred: pd.DataFrame, tournament: TournamentDefinition) -> dict[str, object]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest transition-engine World Cup tournament probabilities.")
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--years", nargs="*", type=int, default=[2014, 2018, 2022])
    parser.add_argument("--since", default="2002-01-01")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/backtests_transition"))
    parser.add_argument("--models-root", type=Path, default=Path("models/transition_backtests"))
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
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.models_root.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.matches)
    raw = apply_name_aliases(raw, args.aliases)
    tmp_matches = args.out_dir / "_matches_aliases_applied.csv"
    raw.to_csv(tmp_matches, index=False)

    all_predictions: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for year in args.years:
        if year not in TOURNAMENTS_32:
            raise ValueError(f"No tournament definition for {year}. Available: {sorted(TOURNAMENTS_32)}")
        tournament = TOURNAMENTS_32[year]
        model_dir = args.models_root / f"worldcup_{year}"
        if not (args.reuse_models and (model_dir / "score_ensemble.joblib").exists()):
            run_model_selection(
                matches_csv=tmp_matches,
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
        pred.to_csv(args.out_dir / f"worldcup_{year}_predictions.csv", index=False)
        all_predictions.append(pred)
        summary_rows.append(summarize_backtest(pred, tournament))

    combined = pd.concat(all_predictions, ignore_index=True)
    combined.to_csv(args.out_dir / "all_predictions.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / "backtest_summary.csv", index=False)
    stage_calibration(combined).to_csv(args.out_dir / "stage_calibration.csv", index=False)
    ranking_summary(combined).to_csv(args.out_dir / "ranking_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved transition backtest outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
