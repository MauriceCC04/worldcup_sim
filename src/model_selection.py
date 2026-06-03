"""Temporal model selection for World Cup expected-goals prediction.

The selector trains several expected-goals models, evaluates them with rolling
time-based validation, scores both goal likelihood and W/D/L probability quality,
and saves either a weighted or stacked ensemble for the tournament simulator.

Example:
    python src/model_selection.py \
        --matches data/results.csv \
        --out-dir models/selected \
        --since 2010-01-01 \
        --cutoff 2026-06-01 \
        --selection-mode diverse \
        --selection-score combined
"""

from __future__ import annotations

import os
# Keep sklearn/numpy native thread pools conservative. This avoids occasional
# shutdown hangs on macOS/Python 3.14 after fitting several ensembles.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import math
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance
from sklearn.linear_model import Ridge

from ensemble import StackedGoalEnsemble, WeightedGoalEnsemble, decile_calibration_report, save_bundle, weights_from_scores
from feature_pipelines import CandidateSpec, candidate_goal_models
from match_models import FEATURES
from train_match_model import apply_name_aliases, build_training_frame
from download_results import DEFAULT_URL as DEFAULT_RESULTS_URL, download_bytes
from squad_features import add_squad_features_to_training, load_squad_features, merge_squad_feature_frames
from player_features import PlayerFeatureConfig, build_team_squad_features_from_players


MAX_GOALS_FOR_WDL = 8
EPS = 1e-12


def ensure_matches_csv(matches_csv: Path, download_if_missing: bool = False) -> Path:
    """Return an existing matches CSV, optionally downloading the public results file."""
    matches_csv = matches_csv.expanduser()
    if matches_csv.exists():
        return matches_csv

    if download_if_missing:
        matches_csv.parent.mkdir(parents=True, exist_ok=True)
        print(f"{matches_csv} was not found. Downloading public results CSV...")
        try:
            matches_csv.write_bytes(download_bytes(DEFAULT_RESULTS_URL))
        except Exception as exc:  # pragma: no cover - network-dependent
            raise FileNotFoundError(
                f"Could not download {matches_csv} automatically. Run:\n"
                f"  python src/download_results.py --out {matches_csv}\n"
                "Or manually download it with curl:\n"
                f"  curl -L {DEFAULT_RESULTS_URL} -o {matches_csv}\n"
                "Then rerun model_selection.py. Original error: " + str(exc)
            ) from exc
        print(f"Saved {matches_csv}")
        return matches_csv

    raise FileNotFoundError(
        f"Missing matches CSV: {matches_csv}\n\n"
        "Fix it by downloading the historical results file first:\n"
        f"  python src/download_results.py --out {matches_csv}\n\n"
        "Then rerun your model-selection command. You can also add "
        "--download-if-missing to model_selection.py to download it automatically."
    )


def _safe_poisson_deviance(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_pred_arr = np.clip(np.asarray(y_pred, dtype=float), 1e-6, None)
    return float(mean_poisson_deviance(y_true, y_pred_arr))


def _fit_estimator(estimator: object, X: pd.DataFrame, y: pd.Series, sample_weight: pd.Series | None = None) -> object:
    est = clone(estimator)
    if sample_weight is None:
        est.fit(X, y)
        return est
    try:
        if hasattr(est, "steps"):
            final_name = est.steps[-1][0]
            est.fit(X, y, **{f"{final_name}__sample_weight": sample_weight})
        else:
            est.fit(X, y, sample_weight=sample_weight)
    except TypeError:
        est.fit(X, y)
    return est


def temporal_goal_splits(training: pd.DataFrame, cutoff: str) -> list[tuple[str, pd.Series, pd.Series]]:
    """Create robust rolling validation folds from match dates."""
    dates = pd.to_datetime(training["date"])
    fold_defs = [
        ("validate_2015_2018", pd.Timestamp("2015-01-01"), pd.Timestamp("2019-01-01")),
        ("validate_2019_2022", pd.Timestamp("2019-01-01"), pd.Timestamp("2023-01-01")),
        ("validate_2023_cutoff", pd.Timestamp("2023-01-01"), pd.Timestamp(cutoff)),
    ]
    folds: list[tuple[str, pd.Series, pd.Series]] = []
    for name, start, end in fold_defs:
        train_mask = dates < start
        valid_mask = (dates >= start) & (dates < end)
        if int(train_mask.sum()) >= 200 and int(valid_mask.sum()) >= 50:
            folds.append((name, train_mask, valid_mask))

    if folds:
        return folds

    # Demo/small-data fallback: expanding windows over chronological quantiles.
    unique_dates = pd.Series(sorted(dates.dropna().unique()))
    if len(unique_dates) < 5:
        rng = np.random.default_rng(7)
        valid_mask = pd.Series(rng.random(len(training)) >= 0.8, index=training.index)
        return [("random_small_data_fallback", ~valid_mask, valid_mask)]

    q1, q2, q3 = unique_dates.quantile([0.55, 0.70, 0.85]).to_list()
    fallback_defs = [
        ("q55_q70", pd.Timestamp(q1), pd.Timestamp(q2)),
        ("q70_q85", pd.Timestamp(q2), pd.Timestamp(q3)),
        ("q85_cutoff", pd.Timestamp(q3), pd.Timestamp(cutoff)),
    ]
    for name, start, end in fallback_defs:
        train_mask = dates < start
        valid_mask = (dates >= start) & (dates < end)
        if int(train_mask.sum()) >= 50 and int(valid_mask.sum()) >= 20:
            folds.append((name, train_mask, valid_mask))
    if not folds:
        rng = np.random.default_rng(7)
        valid_mask = pd.Series(rng.random(len(training)) >= 0.8, index=training.index)
        folds.append(("random_small_data_fallback", ~valid_mask, valid_mask))
    return folds


def _poisson_probs(lam: float, max_goals: int = MAX_GOALS_FOR_WDL) -> np.ndarray:
    lam = float(np.clip(lam, 1e-6, 8.0))
    probs = np.array([math.exp(-lam) * lam**k / math.factorial(k) for k in range(max_goals + 1)], dtype=float)
    probs[-1] += max(0.0, 1.0 - probs.sum())
    return probs / probs.sum()


def _wdl_probs(lambda_home: float, lambda_away: float) -> np.ndarray:
    ph = _poisson_probs(lambda_home)
    pa = _poisson_probs(lambda_away)
    mat = np.outer(ph, pa)
    p_home_win = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away_win = float(np.triu(mat, k=1).sum())
    probs = np.array([p_home_win, p_draw, p_away_win], dtype=float)
    return probs / probs.sum()


def _match_id_series(training: pd.DataFrame) -> pd.Series:
    if "match_id" in training.columns:
        return training["match_id"]
    return pd.Series(np.arange(len(training)) // 2, index=training.index, name="match_id")


def _side_series(training: pd.DataFrame) -> pd.Series:
    if "side" in training.columns:
        return training["side"].astype(str)
    # build_training_frame appends home row first, away row second.
    return pd.Series(np.where(np.arange(len(training)) % 2 == 0, "home", "away"), index=training.index, name="side")


def wdl_metrics_from_row_predictions(training: pd.DataFrame, pred: pd.Series) -> dict[str, float]:
    """Evaluate W/D/L probabilities by pairing the two focal-team rows per match.

    The goal models predict lambda for one focal team. Each actual match has two
    rows: home-as-focal and away-as-focal. Pair them, derive W/D/L probabilities
    from the two lambdas, then score those probabilities against the true result.
    """
    eval_df = training.loc[pred.index, ["date", "team", "opponent", "goals_for"]].copy()
    eval_df["y_pred"] = np.clip(pred.astype(float), 1e-6, 8.0)
    eval_df["match_id"] = _match_id_series(training).loc[pred.index].to_numpy()
    eval_df["side"] = _side_series(training).loc[pred.index].to_numpy()

    log_losses: list[float] = []
    briers: list[float] = []
    home_win_probs: list[float] = []
    home_win_actuals: list[float] = []
    draw_probs: list[float] = []
    draw_actuals: list[float] = []

    for _, g in eval_df.groupby("match_id", sort=False):
        if len(g) != 2:
            continue
        home_rows = g[g["side"] == "home"]
        away_rows = g[g["side"] == "away"]
        if len(home_rows) == 1 and len(away_rows) == 1:
            home = home_rows.iloc[0]
            away = away_rows.iloc[0]
        else:
            # Robust fallback for old artifacts: original row order is home, away.
            ordered = g.sort_index()
            home = ordered.iloc[0]
            away = ordered.iloc[1]

        lambda_home = float(home["y_pred"])
        lambda_away = float(away["y_pred"])
        home_goals = float(home["goals_for"])
        away_goals = float(away["goals_for"])
        probs = _wdl_probs(lambda_home, lambda_away)
        if home_goals > away_goals:
            label = 0
        elif home_goals == away_goals:
            label = 1
        else:
            label = 2
        onehot = np.zeros(3, dtype=float)
        onehot[label] = 1.0
        log_losses.append(float(-np.log(np.clip(probs[label], EPS, 1.0))))
        briers.append(float(np.sum((probs - onehot) ** 2)))
        home_win_probs.append(float(probs[0]))
        home_win_actuals.append(float(label == 0))
        draw_probs.append(float(probs[1]))
        draw_actuals.append(float(label == 1))

    if not log_losses:
        return {
            "wdl_log_loss": np.nan,
            "wdl_brier": np.nan,
            "home_win_calibration_error": np.nan,
            "draw_calibration_error": np.nan,
            "n_wdl_matches": 0,
        }

    return {
        "wdl_log_loss": float(np.mean(log_losses)),
        "wdl_brier": float(np.mean(briers)),
        "home_win_calibration_error": float(abs(np.mean(home_win_probs) - np.mean(home_win_actuals))),
        "draw_calibration_error": float(abs(np.mean(draw_probs) - np.mean(draw_actuals))),
        "n_wdl_matches": int(len(log_losses)),
    }


def evaluate_candidate(
    spec: CandidateSpec,
    training: pd.DataFrame,
    folds: list[tuple[str, pd.Series, pd.Series]],
    features: Sequence[str],
) -> tuple[dict[str, object], list[pd.DataFrame]]:
    fold_rows: list[dict[str, object]] = []
    pred_frames: list[pd.DataFrame] = []
    X_all = training.loc[:, list(features)]
    y_all = training["goals_for"].astype(float)
    weights_all = training.get("weight", pd.Series(1.0, index=training.index)).astype(float)

    for fold_name, train_mask, valid_mask in folds:
        X_train = X_all.loc[train_mask]
        y_train = y_all.loc[train_mask]
        w_train = weights_all.loc[train_mask]
        X_valid = X_all.loc[valid_mask]
        y_valid = y_all.loc[valid_mask]

        if len(X_train) == 0 or len(X_valid) == 0:
            continue
        try:
            estimator = _fit_estimator(spec.estimator, X_train, y_train, w_train)
            pred = np.clip(estimator.predict(X_valid), 1e-6, 8.0)
            pred_series = pd.Series(pred, index=X_valid.index, name="y_pred")
            dev = _safe_poisson_deviance(y_valid, pred)
            mae = float(mean_absolute_error(y_valid, pred))
            wdl = wdl_metrics_from_row_predictions(training.loc[valid_mask], pred_series)
            fold_rows.append(
                {
                    "model": spec.name,
                    "family": spec.family,
                    "fold": fold_name,
                    "n_train": int(len(X_train)),
                    "n_valid_rows": int(len(X_valid)),
                    "n_valid_matches": int(wdl.get("n_wdl_matches", 0)),
                    "poisson_deviance": dev,
                    "mae_goals": mae,
                    "wdl_log_loss": float(wdl.get("wdl_log_loss", np.nan)),
                    "wdl_brier": float(wdl.get("wdl_brier", np.nan)),
                    "home_win_calibration_error": float(wdl.get("home_win_calibration_error", np.nan)),
                    "draw_calibration_error": float(wdl.get("draw_calibration_error", np.nan)),
                    "uses_pca": bool(spec.uses_pca),
                    "notes": spec.notes,
                }
            )
            pred_frames.append(
                pd.DataFrame(
                    {
                        "model": spec.name,
                        "fold": fold_name,
                        "date": training.loc[valid_mask, "date"].to_numpy(),
                        "match_id": _match_id_series(training).loc[valid_mask].to_numpy(),
                        "side": _side_series(training).loc[valid_mask].to_numpy(),
                        "team": training.loc[valid_mask, "team"].to_numpy(),
                        "opponent": training.loc[valid_mask, "opponent"].to_numpy(),
                        "y_true": y_valid.to_numpy(),
                        "y_pred": pred,
                    },
                    index=X_valid.index,
                )
            )
        except Exception as exc:  # keep one failed candidate from killing whole search
            fold_rows.append(
                {
                    "model": spec.name,
                    "family": spec.family,
                    "fold": fold_name,
                    "n_train": int(len(X_train)),
                    "n_valid_rows": int(len(X_valid)),
                    "n_valid_matches": 0,
                    "poisson_deviance": np.nan,
                    "mae_goals": np.nan,
                    "wdl_log_loss": np.nan,
                    "wdl_brier": np.nan,
                    "home_win_calibration_error": np.nan,
                    "draw_calibration_error": np.nan,
                    "uses_pca": bool(spec.uses_pca),
                    "notes": f"FAILED: {type(exc).__name__}: {exc}",
                }
            )
    if not fold_rows:
        raise RuntimeError(f"No folds evaluated for candidate {spec.name}.")
    fold_df = pd.DataFrame(fold_rows)
    valid = fold_df.dropna(subset=["poisson_deviance"])
    summary = {
        "model": spec.name,
        "family": spec.family,
        "uses_pca": bool(spec.uses_pca),
        "n_folds": int(valid["fold"].nunique()) if not valid.empty else 0,
        "mean_poisson_deviance": float(valid["poisson_deviance"].mean()) if not valid.empty else np.nan,
        "std_poisson_deviance": float(valid["poisson_deviance"].std(ddof=0)) if len(valid) > 1 else 0.0,
        "mean_mae_goals": float(valid["mae_goals"].mean()) if not valid.empty else np.nan,
        "mean_wdl_log_loss": float(valid["wdl_log_loss"].mean()) if not valid.empty else np.nan,
        "mean_wdl_brier": float(valid["wdl_brier"].mean()) if not valid.empty else np.nan,
        "mean_home_win_calibration_error": float(valid["home_win_calibration_error"].mean()) if not valid.empty else np.nan,
        "mean_draw_calibration_error": float(valid["draw_calibration_error"].mean()) if not valid.empty else np.nan,
        "notes": spec.notes if not valid.empty else "; ".join(fold_df["notes"].astype(str).unique()[:3]),
    }
    return summary, [fold_df] + pred_frames


def add_selection_score(report: pd.DataFrame) -> pd.DataFrame:
    """Add combined model-selection score.

    Lower is better. The terms are intentionally not z-scored so the score is
    stable across small runs and easy to inspect:
      50% expected-goals deviance
      30% W/D/L log loss
      20% W/D/L Brier score
    """
    out = report.copy()
    out["selection_score"] = (
        0.50 * out["mean_poisson_deviance"].astype(float)
        + 0.30 * out["mean_wdl_log_loss"].astype(float)
        + 0.20 * out["mean_wdl_brier"].astype(float)
    )
    # If W/D/L metrics are unavailable for any reason, fall back to goals-only.
    out["selection_score"] = out["selection_score"].fillna(out["mean_poisson_deviance"])
    return out


def select_ensemble_models(report: pd.DataFrame, top_k: int, score_col: str, mode: str) -> pd.DataFrame:
    """Select and weight ensemble members.

    mode='best' reproduces the old top-k behavior.
    mode='diverse' first takes the best candidate from each model family, then
    fills remaining slots by validation score. This prevents five near-identical
    Poisson variants from dominating when a slightly weaker but differently
    biased tree model may improve ensemble robustness.
    """
    if mode not in {"best", "diverse"}:
        raise ValueError("selection mode must be 'best' or 'diverse'.")
    clean = report.dropna(subset=[score_col]).sort_values(score_col, ascending=True).copy()
    if clean.empty:
        raise ValueError(f"Report has no valid {score_col} values.")
    if mode == "best":
        return weights_from_scores(clean, score_col=score_col, top_k=top_k)

    selected_indices: list[int] = []
    for _, family_group in clean.groupby("family", sort=False):
        selected_indices.append(int(family_group.index[0]))
        if len(selected_indices) >= top_k:
            break
    for idx in clean.index:
        if len(selected_indices) >= top_k:
            break
        if int(idx) not in selected_indices:
            selected_indices.append(int(idx))

    selected = clean.loc[selected_indices].sort_values(score_col, ascending=True).copy()
    losses = selected[score_col].astype(float).to_numpy()
    best = float(np.min(losses))
    temp = max(0.02, 0.20 * max(abs(best), 1e-6))
    raw = np.exp(-(losses - best) / temp)
    selected["ensemble_weight"] = raw / raw.sum()
    selected["selection_mode"] = mode
    return selected


def fit_selected_models(
    specs_by_name: dict[str, CandidateSpec],
    selected: pd.DataFrame,
    training: pd.DataFrame,
    features: Sequence[str],
) -> tuple[list[tuple[str, object]], list[float]]:
    X = training.loc[:, list(features)]
    y = training["goals_for"].astype(float)
    weights = training.get("weight", pd.Series(1.0, index=training.index)).astype(float)
    estimators: list[tuple[str, object]] = []
    ensemble_weights: list[float] = []
    for _, row in selected.iterrows():
        name = str(row["model"])
        spec = specs_by_name[name]
        fitted = _fit_estimator(spec.estimator, X, y, weights)
        estimators.append((name, fitted))
        ensemble_weights.append(float(row["ensemble_weight"]))
    return estimators, ensemble_weights


def estimate_lambda_multiplier(
    selected_names: Sequence[str],
    selected_weights: Sequence[float],
    oof_predictions: pd.DataFrame,
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    if oof_predictions.empty:
        return 1.0, pd.DataFrame(), pd.DataFrame()
    chosen = oof_predictions[oof_predictions["model"].isin(selected_names)].copy()
    if chosen.empty:
        return 1.0, pd.DataFrame(), pd.DataFrame()
    weight_map = {name: float(w) for name, w in zip(selected_names, selected_weights)}
    pivot = chosen.pivot_table(index=chosen.index, columns="model", values="y_pred", aggfunc="mean")
    y_true = chosen.groupby(chosen.index)["y_true"].first().reindex(pivot.index)
    aligned_names = [name for name in selected_names if name in pivot.columns]
    if not aligned_names:
        return 1.0, pd.DataFrame(), pd.DataFrame()
    weights = np.asarray([weight_map[name] for name in aligned_names], dtype=float)
    weights = weights / weights.sum()
    ensemble_pred = np.average(pivot[aligned_names].to_numpy(), axis=1, weights=weights)
    multiplier = float(np.clip(np.mean(y_true.to_numpy()) / max(np.mean(ensemble_pred), 1e-6), 0.65, 1.45))
    calibrated_pred = ensemble_pred * multiplier
    goal_calibration = decile_calibration_report(y_true.to_numpy(), calibrated_pred, n_bins=10)

    # W/D/L probabilities for the calibrated ensemble on out-of-fold rows.
    meta = chosen.groupby(chosen.index).first()[["date", "match_id", "side", "team", "opponent", "y_true"]]
    meta = meta.reindex(pivot.index).copy()
    meta["y_pred"] = calibrated_pred
    wdl_rows = []
    for _, g in meta.groupby("match_id", sort=False):
        if len(g) != 2:
            continue
        home_rows = g[g["side"] == "home"]
        away_rows = g[g["side"] == "away"]
        if len(home_rows) == 1 and len(away_rows) == 1:
            home = home_rows.iloc[0]
            away = away_rows.iloc[0]
        else:
            ordered = g.sort_index()
            home = ordered.iloc[0]
            away = ordered.iloc[1]
        probs = _wdl_probs(float(home["y_pred"]), float(away["y_pred"]))
        hg = float(home["y_true"])
        ag = float(away["y_true"])
        label = "home_win" if hg > ag else "draw" if hg == ag else "away_win"
        wdl_rows.append(
            {
                "match_id": home["match_id"],
                "date": home["date"],
                "home_team": home["team"],
                "away_team": away["team"],
                "home_goals": hg,
                "away_goals": ag,
                "actual_result": label,
                "p_home_win": float(probs[0]),
                "p_draw": float(probs[1]),
                "p_away_win": float(probs[2]),
            }
        )
    return multiplier, goal_calibration, pd.DataFrame(wdl_rows)


def run_model_selection(
    matches_csv: Path,
    out_dir: Path,
    since: str = "2010-01-01",
    cutoff: str = "2026-06-01",
    aliases_csv: Path | None = None,
    top_k: int = 5,
    include_slow: bool = False,
    include_external: bool = False,
    random_state: int = 7,
    download_if_missing: bool = False,
    selection_mode: str = "diverse",
    selection_score: str = "combined",
    squad_features_csv: Path | None = None,
    player_features_csv: Path | None = None,
    injuries_csv: Path | None = None,
    player_value_scale: str = "auto",
    ensemble_method: str = "weighted",
) -> None:
    matches_csv = ensure_matches_csv(matches_csv, download_if_missing=download_if_missing)
    raw = pd.read_csv(matches_csv)
    raw = apply_name_aliases(raw, aliases_csv)
    training, team_state = build_training_frame(raw, since=since, cutoff=cutoff)
    if training.empty:
        raise ValueError("No training rows produced after filtering.")

    manual_squad_df, _manual_squad_cols = load_squad_features(squad_features_csv)
    player_squad_df = None
    if player_features_csv is not None:
        player_config = PlayerFeatureConfig(value_scale=player_value_scale)
        player_squad_df = build_team_squad_features_from_players(
            player_features_csv,
            aliases_csv=aliases_csv,
            injuries_csv=injuries_csv,
            config=player_config,
        )
    squad_df, squad_cols = merge_squad_feature_frames([manual_squad_df, player_squad_df])
    squad_feature_names: list[str] = []
    if squad_df is not None and squad_cols:
        training, squad_feature_names = add_squad_features_to_training(training, squad_df, squad_cols)

    # Backwards-compatible pairing metadata for older trained bundles;
    # older training frames can still be paired by row order.
    if "match_id" not in training.columns:
        training["match_id"] = np.arange(len(training)) // 2
    if "side" not in training.columns:
        training["side"] = np.where(np.arange(len(training)) % 2 == 0, "home", "away")

    features = list(FEATURES) + list(squad_feature_names)
    folds = temporal_goal_splits(training, cutoff=cutoff)
    specs = candidate_goal_models(features=features, random_state=random_state, include_slow=include_slow, include_external=include_external)
    specs_by_name = {spec.name: spec for spec in specs}

    summaries: list[dict[str, object]] = []
    fold_reports: list[pd.DataFrame] = []
    pred_reports: list[pd.DataFrame] = []
    for spec in specs:
        summary, frames = evaluate_candidate(spec, training, folds, features)
        summaries.append(summary)
        if frames:
            fold_reports.append(frames[0])
            pred_reports.extend(frames[1:])

    report = add_selection_score(pd.DataFrame(summaries))
    if selection_score == "poisson":
        score_col = "mean_poisson_deviance"
    elif selection_score == "wdl":
        score_col = "mean_wdl_log_loss"
    elif selection_score == "combined":
        score_col = "selection_score"
    else:
        raise ValueError("selection_score must be one of: combined, poisson, wdl")

    report = report.sort_values(score_col, ascending=True).reset_index(drop=True)
    selected = select_ensemble_models(report, top_k=top_k, score_col=score_col, mode=selection_mode)
    estimators, ensemble_weights = fit_selected_models(specs_by_name, selected, training, features)

    oof_predictions = pd.concat(pred_reports, axis=0) if pred_reports else pd.DataFrame()
    multiplier, goal_calibration, oof_wdl_predictions = estimate_lambda_multiplier(selected["model"].astype(str).tolist(), ensemble_weights, oof_predictions)
    if ensemble_method == "stacked":
        if oof_predictions.empty:
            raise ValueError("Stacked ensemble requires out-of-fold predictions, but none were created.")
        chosen = oof_predictions[oof_predictions["model"].isin(selected["model"].astype(str))].copy()
        pivot = chosen.pivot_table(index=chosen.index, columns="model", values="y_pred", aggfunc="mean")
        selected_names = [name for name in selected["model"].astype(str).tolist() if name in pivot.columns]
        if len(selected_names) < 2:
            raise ValueError("Stacked ensemble requires at least two selected models with OOF predictions.")
        y_meta = chosen.groupby(chosen.index)["y_true"].first().reindex(pivot.index)
        meta_model = Ridge(alpha=1.0, random_state=random_state)
        meta_model.fit(pivot[selected_names].to_numpy(), y_meta.to_numpy())
        ensemble = StackedGoalEnsemble(estimators=estimators, meta_model=meta_model, lambda_multiplier=multiplier)
        ensemble.estimators_ = estimators
        ensemble.model_names_ = [name for name, _ in estimators]
    elif ensemble_method == "weighted":
        ensemble = WeightedGoalEnsemble(estimators=estimators, weights=ensemble_weights, lambda_multiplier=multiplier)
        # The base estimators are already fitted. Set sklearn fitted attributes explicitly.
        ensemble.estimators_ = estimators
        ensemble.weights_ = np.asarray(ensemble_weights, dtype=float) / np.sum(ensemble_weights)
    else:
        raise ValueError("ensemble_method must be 'weighted' or 'stacked'.")

    best_name = str(report.iloc[0]["model"])
    best_estimator = estimators[[name for name, _ in estimators].index(best_name)][1] if best_name in [name for name, _ in estimators] else _fit_estimator(specs_by_name[best_name].estimator, training[features], training["goals_for"].astype(float), training.get("weight", pd.Series(1.0, index=training.index)).astype(float))

    out_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_dir / "model_selection_report.csv", index=False)
    selected.to_csv(out_dir / "ensemble_weights.csv", index=False)
    if fold_reports:
        pd.concat(fold_reports, ignore_index=True).to_csv(out_dir / "fold_metrics.csv", index=False)
    if not goal_calibration.empty:
        goal_calibration.to_csv(out_dir / "calibration_report.csv", index=False)
    if not oof_wdl_predictions.empty:
        oof_wdl_predictions.to_csv(out_dir / "oof_wdl_predictions.csv", index=False)

    save_bundle(
        out_dir / "score_ensemble.joblib",
        ensemble,
        features,
        {
            "model_type": "weighted_goal_ensemble",
            "selected_models": selected["model"].astype(str).tolist(),
            "selection_mode": selection_mode,
            "selection_score": selection_score,
            "score_column": score_col,
            "lambda_multiplier": multiplier,
            "since": since,
            "cutoff": cutoff,
            "n_training_rows": int(len(training)),
        },
    )
    save_bundle(
        out_dir / "best_score_model.joblib",
        best_estimator,
        features,
        {
            "model_type": "single_best_goal_model",
            "best_model": best_name,
            "selection_score": selection_score,
            "score_column": score_col,
            "since": since,
            "cutoff": cutoff,
            "n_training_rows": int(len(training)),
        },
    )

    # Backwards compatibility with simulator naming.
    joblib.dump(ensemble, out_dir / "goals_for_poisson.joblib")
    team_state.to_csv(out_dir / "team_state.csv", index=False)
    if squad_df is not None and squad_cols:
        squad_df.to_csv(out_dir / "squad_features.csv", index=False)
        (out_dir / "squad_feature_columns.json").write_text(json.dumps(list(squad_cols), indent=2))
    (out_dir / "features.json").write_text(json.dumps(features, indent=2))
    (out_dir / "model_registry.json").write_text(
        json.dumps(
            {
                "features": features,
                "squad_feature_columns": list(squad_cols),
                "folds": [
                    {"name": name, "n_train": int(train_mask.sum()), "n_valid": int(valid_mask.sum())}
                    for name, train_mask, valid_mask in folds
                ],
                "candidates": [asdict(spec) | {"estimator": spec.name} for spec in specs],
                "selection_mode": selection_mode,
                "selection_score": selection_score,
                "score_column": score_col,
                "ensemble_method": ensemble_method,
                "squad_features_csv": str(squad_features_csv) if squad_features_csv else None,
                "player_features_csv": str(player_features_csv) if player_features_csv else None,
                "injuries_csv": str(injuries_csv) if injuries_csv else None,
                "selected_models": selected[["model", "family", score_col, "ensemble_weight"]].to_dict(orient="records"),
                "lambda_multiplier": multiplier,
            },
            indent=2,
            default=str,
        )
    )
    metrics = {
        "best_model": best_name,
        "score_column": score_col,
        "best_mean_poisson_deviance": float(report.iloc[0]["mean_poisson_deviance"]),
        "best_mean_mae_goals": float(report.iloc[0]["mean_mae_goals"]),
        "best_mean_wdl_log_loss": float(report.iloc[0]["mean_wdl_log_loss"]),
        "best_mean_wdl_brier": float(report.iloc[0]["mean_wdl_brier"]),
        "best_selection_score": float(report.iloc[0][score_col]),
        "ensemble_models": selected["model"].astype(str).tolist(),
        "ensemble_families": selected["family"].astype(str).tolist(),
        "selection_mode": selection_mode,
        "selection_score": selection_score,
        "ensemble_method": ensemble_method,
        "lambda_multiplier": multiplier,
        "squad_features": list(squad_cols),
        "player_features_csv": str(player_features_csv) if player_features_csv else None,
        "injuries_csv": str(injuries_csv) if injuries_csv else None,
        "n_training_rows": int(len(training)),
        "since": since,
        "cutoff": cutoff,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    display_cols = [
        "model",
        "family",
        "uses_pca",
        "n_folds",
        "selection_score",
        "mean_poisson_deviance",
        "mean_wdl_log_loss",
        "mean_wdl_brier",
        "mean_mae_goals",
        "mean_home_win_calibration_error",
        "mean_draw_calibration_error",
        "notes",
    ]
    print("Saved selected model artifacts to", out_dir)
    print(report[display_cols].head(14).to_string(index=False))
    print("\nSelected ensemble:")
    selected_cols = ["model", "family", score_col, "ensemble_weight"]
    print(selected[selected_cols].to_string(index=False))
    print("\nSelection mode:", selection_mode)
    print("Selection score:", selection_score, f"({score_col})")
    print("Calibration multiplier:", round(multiplier, 4))
    print("Ensemble method:", ensemble_method)
    if squad_feature_names:
        print("Squad features added:", len(squad_feature_names))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run temporal model selection for expected-goals and W/D/L probability models.")
    parser.add_argument("--matches", type=Path, required=True, help="CSV in martj42/international_results results.csv format.")
    parser.add_argument("--out-dir", type=Path, default=Path("models_selected"), help="Directory for selected model artifacts.")
    parser.add_argument("--since", default="2010-01-01", help="Earliest match date to use.")
    parser.add_argument("--cutoff", default="2026-06-01", help="Use matches before this date.")
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"), help="Optional source,target team-name alias CSV.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of models to include in weighted soft ensemble.")
    parser.add_argument("--selection-mode", choices=["best", "diverse"], default="diverse", help="best = old top-k behavior; diverse = best candidates across model families.")
    parser.add_argument("--selection-score", choices=["combined", "poisson", "wdl"], default="combined", help="Metric used to rank/select models.")
    parser.add_argument("--include-slow", action="store_true", help="Include slower neural candidates such as MLP.")
    parser.add_argument("--include-external", action="store_true", help="Include optional XGBoost/LightGBM/CatBoost candidates if installed.")
    parser.add_argument("--random-state", type=int, default=7)
    parser.add_argument("--download-if-missing", action="store_true", help="Download data/results.csv automatically if the matches file is missing.")
    parser.add_argument("--squad-features", type=Path, default=None, help="Optional team-level squad/player feature CSV with a team column and numeric features.")
    parser.add_argument("--player-features", type=Path, default=None, help="Optional player-level CSV. If supplied, team squad features are built automatically and merged with --squad-features.")
    parser.add_argument("--injuries", type=Path, default=None, help="Optional injury/suspension CSV applied to --player-features before aggregation.")
    parser.add_argument("--player-value-scale", choices=["auto", "eur", "million_eur"], default="auto", help="How numeric market values in --player-features should be interpreted.")
    parser.add_argument("--ensemble-method", choices=["weighted", "stacked"], default="weighted", help="weighted = validation-weighted soft vote; stacked = Ridge meta-model on OOF predictions.")
    args = parser.parse_args()
    run_model_selection(
        matches_csv=args.matches,
        out_dir=args.out_dir,
        since=args.since,
        cutoff=args.cutoff,
        aliases_csv=args.aliases,
        top_k=args.top_k,
        include_slow=args.include_slow,
        include_external=args.include_external,
        random_state=args.random_state,
        download_if_missing=args.download_if_missing,
        selection_mode=args.selection_mode,
        selection_score=args.selection_score,
        squad_features_csv=args.squad_features,
        player_features_csv=args.player_features,
        injuries_csv=args.injuries,
        player_value_scale=args.player_value_scale,
        ensemble_method=args.ensemble_method,
    )


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            main()
        except Exception:
            raise
        else:
            # Some sklearn/native-thread combinations on macOS/Python 3.14 can
            # hang during interpreter shutdown after repeated ensemble fits.
            # The CLI has already written all artifacts at this point.
            import sys

            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
