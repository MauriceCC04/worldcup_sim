"""Create a synthetic historical-results file for smoke testing only.

Do not use this for real predictions. It exists so the training and simulator
pipeline can be tested without downloading external data.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from simulate_worldcup2026 import GROUPS_2026, build_default_ratings


def main() -> None:
    parser = argparse.ArgumentParser(description="Make synthetic demo results for pipeline testing.")
    parser.add_argument("--out", type=Path, default=Path("data/demo_results.csv"))
    parser.add_argument("--matches", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    teams = [t for group in GROUPS_2026.values() for t in group]
    ratings = build_default_ratings()
    rows = []
    dates = pd.date_range("2018-01-01", "2026-05-20", periods=args.matches)
    tournaments = ["Friendly", "FIFA World Cup qualification", "Continental Championship", "FIFA World Cup"]
    probs = [0.45, 0.35, 0.17, 0.03]
    for date in dates:
        home, away = rng.choice(teams, size=2, replace=False)
        neutral = bool(rng.random() < 0.55)
        tournament = str(rng.choice(tournaments, p=probs))
        diff = ratings[home] - ratings[away]
        home_boost = 70.0 if not neutral else 0.0
        lam_home = math.exp(math.log(1.28) + (diff + home_boost) / 620.0)
        lam_away = math.exp(math.log(1.18) - diff / 620.0)
        rows.append({
            "date": date.date().isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": int(rng.poisson(np.clip(lam_home, 0.2, 4.5))),
            "away_score": int(rng.poisson(np.clip(lam_away, 0.2, 4.5))),
            "tournament": tournament,
            "city": "Demo City",
            "country": home if not neutral else "Neutral Country",
            "neutral": neutral,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved synthetic demo data to {args.out}")


if __name__ == "__main__":
    main()
