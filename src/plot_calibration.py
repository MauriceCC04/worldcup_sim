from __future__ import annotations

"""Create W/D/L probability reliability tables and plots from OOF predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTCOMES = [
    ("home_win", "p_home_win", "actual_home_win", "Home win"),
    ("draw", "p_draw", "actual_draw", "Draw"),
    ("away_win", "p_away_win", "actual_away_win", "Away win"),
]


def reliability_table(df: pd.DataFrame, prob_col: str, actual_col: str, bins: int = 10) -> pd.DataFrame:
    work = df[[prob_col, actual_col]].dropna().copy()
    work[prob_col] = work[prob_col].clip(0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    work["bin"] = pd.cut(work[prob_col], bins=edges, include_lowest=True, labels=False)
    out = (
        work.groupby("bin", observed=True)
        .agg(
            n=(actual_col, "size"),
            predicted_mean=(prob_col, "mean"),
            actual_rate=(actual_col, "mean"),
            prob_min=(prob_col, "min"),
            prob_max=(prob_col, "max"),
        )
        .reset_index()
    )
    out["calibration_error"] = (out["predicted_mean"] - out["actual_rate"]).abs()
    out["weighted_abs_error"] = out["calibration_error"] * out["n"] / max(1, int(out["n"].sum()))
    return out


def plot_one(table: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    if not table.empty:
        ax.plot(table["predicted_mean"], table["actual_rate"], marker="o", linewidth=1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create calibration plots from oof_wdl_predictions.csv.")
    parser.add_argument("--oof", type=Path, default=Path("models/selected/oof_wdl_predictions.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/calibration"))
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    if not args.oof.exists():
        raise FileNotFoundError(f"Missing OOF W/D/L prediction file: {args.oof}")
    df = pd.read_csv(args.oof)
    required = {"actual_result", "p_home_win", "p_draw", "p_away_win"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"OOF file missing required columns: {missing}")

    df["actual_home_win"] = df["actual_result"].eq("home_win").astype(float)
    df["actual_draw"] = df["actual_result"].eq("draw").astype(float)
    df["actual_away_win"] = df["actual_result"].eq("away_win").astype(float)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_tables = []
    summary_rows = []
    for name, prob_col, actual_col, title in OUTCOMES:
        table = reliability_table(df, prob_col, actual_col, bins=args.bins)
        table.insert(0, "outcome", name)
        all_tables.append(table)
        ece = float(table["weighted_abs_error"].sum()) if not table.empty else float("nan")
        brier = float(np.mean((df[prob_col].to_numpy(dtype=float) - df[actual_col].to_numpy(dtype=float)) ** 2))
        summary_rows.append({"outcome": name, "ece": ece, "brier": brier, "mean_predicted": float(df[prob_col].mean()), "actual_rate": float(df[actual_col].mean())})
        plot_one(table, f"Calibration: {title}", args.out_dir / f"calibration_{name}.png")

    reliability = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()
    reliability.to_csv(args.out_dir / "calibration_reliability_table.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / "calibration_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved calibration plots and tables to {args.out_dir}")


if __name__ == "__main__":
    main()
