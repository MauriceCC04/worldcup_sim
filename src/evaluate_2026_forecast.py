"""Score the pre-tournament 2026 World Cup forecast against what happened.

    python src/evaluate_2026_forecast.py

Three questions, each against a baseline:

1. Stage probabilities (48 teams x 6 stages) vs a FIFA-ranking model run through
   the same simulator, and vs giving every team the same chance.
2. Match probabilities (72 group matches: win/draw/loss; 32 knockout matches:
   who advances) vs the same two baselines.
3. Title probabilities vs FanDuel's odds from 8 June 2026.

The six stage outcomes of one team are strongly related, and one tournament is a
small sample, so differences come with bootstrap intervals (teams or matches
resampled). Read them before claiming the model beat anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "data" / "forecasts" / "worldcup_2026"
RESULTS = ROOT / "data" / "tournaments" / "worldcup_2026_results.csv"
STAGES = {"p_reach_r32": 32, "p_reach_r16": 16, "p_reach_qf": 8, "p_reach_sf": 4, "p_reach_final": 2, "p_champion": 1}
EPS = 1e-6


def stage_outcomes(results: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """1 if the team reached the stage, else 0. Playing in a round means reaching it."""
    out = pd.DataFrame(0, index=teams, columns=list(STAGES))
    for col, stage in zip(STAGES, ["R32", "R16", "QF", "SF", "Final"]):
        rows = results[results["stage"] == stage]
        out.loc[pd.concat([rows["home_team"], rows["away_team"]]), col] = 1
    out.loc[results.loc[results["stage"] == "Final", "winner"], "p_champion"] = 1
    for col, places in STAGES.items():
        if out[col].sum() != places:
            raise ValueError(f"{col}: {out[col].sum()} teams, expected {places}")
    return out


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(np.asarray(y) * np.log(p) + (1 - np.asarray(y)) * np.log(1 - p))


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 7) -> dict[str, float]:
    """Mean of a - b with a 95% interval. Rows are the resampled units. Negative: a is better."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d.reshape(len(d), -1).mean(axis=1)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
    low, high = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_low": float(low), "ci_high": float(high)}


def no_vig(american: pd.Series) -> pd.Series:
    """Win probabilities from positive American odds, scaled to sum to 1."""
    implied = 100 / (american + 100)
    return implied / implied.sum()


def score_stages(model: pd.DataFrame, rank: pd.DataFrame, y: pd.DataFrame) -> dict:
    cols = list(STAGES)
    even = pd.DataFrame({c: k / len(y) for c, k in STAGES.items()}, index=y.index)
    sets = {"model": model[cols], "fifa_rank": rank[cols], "even_chance": even}
    b = {k: brier(v, y) for k, v in sets.items()}
    ll = {k: log_loss(v, y) for k, v in sets.items()}
    return {
        "brier": {k: float(v.mean()) for k, v in b.items()},
        "log_loss": {k: float(v.mean()) for k, v in ll.items()},
        "brier_by_stage": {c: {k: float(b[k][:, i].mean()) for k in b} for i, c in enumerate(cols)},
        "top_n_correct": {c: {k: int(y.loc[sets[k][c].nlargest(n).index, c].sum()) for k in ("model", "fifa_rank")}
                          for c, n in STAGES.items()},
        "brier_model_minus_fifa_rank": bootstrap_diff(b["model"], b["fifa_rank"]),
        "brier_model_minus_even_chance": bootstrap_diff(b["model"], b["even_chance"]),
    }


def score_matches(probs: pd.DataFrame, results: pd.DataFrame) -> dict:
    keys = ["date", "stage", "home_team", "away_team"]
    df = probs.merge(results, on=keys, validate="one_to_one")
    if len(df) != len(results):
        raise ValueError("match probabilities and results do not line up")
    out: dict = {}
    g = df[df["stage"] == "Group"]
    actual = np.select([g["home_score"] > g["away_score"], g["home_score"] == g["away_score"]], [0, 1], 2)
    loss, hits = {}, {}
    for name in ("model", "fifa_rank"):
        p = g[[f"{name}_p_home", f"{name}_p_draw", f"{name}_p_away"]].to_numpy()
        p = p / p.sum(axis=1, keepdims=True)
        loss[name] = -np.log(np.clip(p[np.arange(len(p)), actual], EPS, 1))
        hits[name] = int((p.argmax(axis=1) == actual).sum())
    loss["even_chance"] = np.full(len(g), np.log(3))
    out["group"] = {"matches": len(g), "log_loss": {k: float(v.mean()) for k, v in loss.items()}, "correct_picks": hits,
                    "log_loss_model_minus_fifa_rank": bootstrap_diff(loss["model"], loss["fifa_rank"]),
                    "log_loss_model_minus_even_chance": bootstrap_diff(loss["model"], loss["even_chance"])}
    k = df[df["stage"] != "Group"]
    won = (k["winner"] == k["home_team"]).to_numpy(int)
    loss = {n: log_loss(k[f"{n}_p_home_advances"].to_numpy(), won) for n in ("model", "fifa_rank")}
    loss["even_chance"] = np.full(len(k), np.log(2))
    out["knockout"] = {"matches": len(k), "log_loss": {n: float(v.mean()) for n, v in loss.items()},
                       "correct_picks": {n: int(((k[f"{n}_p_home_advances"] > 0.5).to_numpy(int) == won).sum()) for n in ("model", "fifa_rank")},
                       "log_loss_model_minus_fifa_rank": bootstrap_diff(loss["model"], loss["fifa_rank"]),
                       "log_loss_model_minus_even_chance": bootstrap_diff(loss["model"], loss["even_chance"])}
    return out


def score_title_market(model: pd.DataFrame, odds: pd.DataFrame, champion: str) -> dict:
    o = odds.set_index("team")["american_odds"].astype(float)
    p, q = model["p_champion"].reindex(o.index), no_vig(o)
    y = (o.index == champion).astype(int)
    ev = p * (o / 100 + 1) - 1
    picks = ev[ev > 0].sort_values(ascending=False)
    staked, returned = len(picks), float((o[champion] / 100 + 1) if champion in picks.index else 0.0)
    return {"p_champion": {"model": float(p[champion]), "market_no_vig": float(q[champion])},
            "brier": {"model": float(brier(p, y).mean()), "market_no_vig": float(brier(q, y).mean())},
            "overround": float((100 / (o + 100)).sum() - 1),
            "flat_1_unit_on_every_positive_ev_team": {"bets": staked, "returned": returned, "profit": returned - staked,
                                                      "teams": {t: round(float(v), 3) for t, v in picks.items()}}}


def calibration(model: pd.DataFrame, y: pd.DataFrame) -> list[dict]:
    p, a = model[list(STAGES)].to_numpy().ravel(), y.to_numpy().ravel()
    edges = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    return [{"range": f"{lo:.0%}-{min(hi, 1):.0%}", "n": int(m.sum()), "forecast": float(p[m].mean()), "happened": float(a[m].mean())}
            for lo, hi in zip(edges, edges[1:]) if (m := (p >= lo) & (p < hi)).any()]


def evaluate() -> dict:
    results = pd.read_csv(RESULTS, keep_default_na=False)
    model = pd.read_csv(FORECASTS / "stage_probabilities_2026-06-03.csv").set_index("team")
    rank = pd.read_csv(FORECASTS / "stage_probabilities_fifa_rank_baseline.csv").set_index("team").reindex(model.index)
    y = stage_outcomes(results, list(model.index))
    champion = results.loc[results["stage"] == "Final", "winner"].item()
    return {"stages": score_stages(model, rank, y),
            "matches": score_matches(pd.read_csv(FORECASTS / "match_probabilities.csv"), results),
            "title_market": score_title_market(model, pd.read_csv(FORECASTS / "fanduel_winner_odds_2026-06-08.csv"), champion),
            "calibration": calibration(model, y)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="Also save the report as JSON.")
    args = parser.parse_args()
    text = json.dumps(evaluate(), indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
