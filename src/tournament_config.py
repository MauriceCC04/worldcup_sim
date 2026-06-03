from __future__ import annotations

"""Tournament configuration loaders.

The tournament field should be data, not source code. This module loads the
2026 groups and seed priors from CSV while keeping a small, validated API for
legacy modules that import ``GROUPS_2026`` and ``FIFA_RANK_PRIOR`` from
``simulate_worldcup2026.py``.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_2026_GROUPS_CSV = REPO_ROOT / "data" / "tournaments" / "worldcup_2026_groups.csv"


def _rank_value(value: object) -> Optional[float]:
    if pd.isna(value) or str(value).strip() == "":
        return None
    return float(value)


def load_2026_groups_and_ranks(path: Path | str | None = None) -> Tuple[Dict[str, List[str]], Dict[str, Optional[float]]]:
    """Load the 2026 group field and placeholder rank priors from CSV.

    Expected columns are ``group``, ``slot``, ``team`` and optionally
    ``placeholder_fifa_rank_prior``. The loader validates the 12x4 field and
    preserves slot order within each group.
    """
    csv_path = Path(path) if path is not None else DEFAULT_2026_GROUPS_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing 2026 tournament config: {csv_path}. "
            "Create data/tournaments/worldcup_2026_groups.csv or pass a valid path."
        )

    df = pd.read_csv(csv_path)
    required = {"group", "slot", "team"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"2026 tournament config missing required columns: {missing}")

    work = df.copy()
    work["group"] = work["group"].astype(str).str.strip().str.upper()
    work["slot"] = work["slot"].astype(str).str.strip().str.upper()
    work["team"] = work["team"].astype(str).str.strip()
    if work["team"].eq("").any():
        raise ValueError("2026 tournament config contains a blank team name.")
    if work["team"].duplicated().any():
        dupes = sorted(work.loc[work["team"].duplicated(), "team"].unique())
        raise ValueError(f"2026 tournament config contains duplicate teams: {dupes}")

    groups: Dict[str, List[str]] = {}
    ranks: Dict[str, Optional[float]] = {}
    for group, group_df in work.sort_values(["group", "slot"]).groupby("group", sort=True):
        teams = group_df["team"].tolist()
        if len(teams) != 4:
            raise ValueError(f"Group {group} must contain exactly 4 teams, got {len(teams)}.")
        expected_slots = {f"{group}{i}" for i in range(1, 5)}
        observed_slots = set(group_df["slot"].astype(str))
        if observed_slots != expected_slots:
            raise ValueError(f"Group {group} slots must be {sorted(expected_slots)}, got {sorted(observed_slots)}.")
        groups[group] = teams
        rank_col = "placeholder_fifa_rank_prior"
        if rank_col in group_df.columns:
            for _, row in group_df.iterrows():
                ranks[str(row["team"])] = _rank_value(row[rank_col])
        else:
            for team in teams:
                ranks[team] = None

    if set(groups) != set("ABCDEFGHIJKL"):
        raise ValueError(f"Expected groups A-L, got {sorted(groups)}.")
    if sum(len(teams) for teams in groups.values()) != 48:
        raise ValueError("2026 tournament config must contain exactly 48 teams.")
    return groups, ranks
