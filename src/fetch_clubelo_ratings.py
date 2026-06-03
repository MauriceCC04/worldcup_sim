from __future__ import annotations

"""Fetch club-strength ratings for clubs appearing in the World Cup player pool.

Primary source: ClubElo's public API. The script first tries a dated snapshot
(`https://api.clubelo.com/YYYY-MM-DD`) and falls back to per-club API calls.
Because club names differ between roster sources and ClubElo, an optional alias
CSV can map source club names to ClubElo names.
"""

import argparse
import io
import re
import unicodedata
from pathlib import Path

import certifi
import pandas as pd
import requests


def norm(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_club_aliases(path: Path | None) -> dict[str, str]:
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_csv(path)
    if not {"source", "target"}.issubset(df.columns):
        raise ValueError("Club aliases CSV must contain source,target columns.")
    return {norm(r["source"]): str(r["target"]) for _, r in df.iterrows()}


def request_text(url: str, timeout: int = 60) -> str:
    headers = {"User-Agent": "worldcup-predictor/1.0 (+research; CSV cache)"}
    resp = requests.get(url, timeout=timeout, headers=headers, verify=certifi.where())
    resp.raise_for_status()
    return resp.text


def read_snapshot(date: str, base_url: str) -> pd.DataFrame:
    url = base_url.rstrip("/") + f"/{date}"
    text = request_text(url)
    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        raise ValueError(f"ClubElo snapshot returned no rows: {url}")
    df.columns = [str(c).strip() for c in df.columns]
    club_col = next((c for c in df.columns if c.lower() in {"club", "team"}), None)
    elo_col = next((c for c in df.columns if c.lower() == "elo"), None)
    if club_col is None or elo_col is None:
        raise ValueError(f"ClubElo snapshot missing Club/Elo columns. Columns: {df.columns.tolist()}")
    out = df[[club_col, elo_col]].rename(columns={club_col: "clubelo_name", elo_col: "club_elo"})
    out["clubelo_key"] = out["clubelo_name"].map(norm)
    out["club_elo"] = pd.to_numeric(out["club_elo"], errors="coerce")
    return out.dropna(subset=["club_elo"])


def read_one_club(clubelo_name: str, base_url: str) -> float | None:
    # ClubElo uses URL-safe names; callers may use an alias file for difficult cases.
    slug = str(clubelo_name).replace(" ", "")
    try:
        text = request_text(base_url.rstrip("/") + f"/{slug}")
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return None
    if df.empty or "Elo" not in df.columns:
        return None
    val = pd.to_numeric(df["Elo"], errors="coerce").dropna()
    if val.empty:
        return None
    return float(val.iloc[-1])


def fetch_club_ratings(
    player_pool: Path,
    out: Path,
    club_aliases: Path | None = None,
    date: str = "2026-06-01",
    base_url: str = "https://api.clubelo.com",
    allow_fallback: bool = True,
) -> pd.DataFrame:
    players = pd.read_csv(player_pool)
    if "club" not in players.columns:
        raise ValueError("Player pool must contain a club column to fetch club ratings.")
    aliases = load_club_aliases(club_aliases)
    clubs = sorted({str(c).strip() for c in players["club"].dropna().unique() if str(c).strip()})

    rows = []
    snapshot = None
    try:
        snapshot = read_snapshot(date=date, base_url=base_url)
    except Exception as exc:
        print(f"Snapshot fetch failed ({exc}). Will try per-club API if enabled.")

    for club in clubs:
        target_name = aliases.get(norm(club), club)
        rating = None
        source_name = target_name
        if snapshot is not None:
            key = norm(target_name)
            candidates = snapshot[snapshot["clubelo_key"] == key]
            if candidates.empty:
                # Common soft match: remove FC/CF/SC tokens.
                simple = re.sub(r"\b(fc|cf|sc|afc|ac|cd|sv|fk)\b", "", key).strip()
                candidates = snapshot[snapshot["clubelo_key"].map(lambda x: re.sub(r"\b(fc|cf|sc|afc|ac|cd|sv|fk)\b", "", x).strip()) == simple]
            if not candidates.empty:
                rating = float(candidates.iloc[0]["club_elo"])
                source_name = str(candidates.iloc[0]["clubelo_name"])
        if rating is None and allow_fallback:
            rating = read_one_club(target_name, base_url=base_url)
        rows.append({
            "club": club,
            "clubelo_name": source_name,
            "club_elo": rating if rating is not None else float("nan"),
            "clubelo_date": date,
            "source": "ClubElo API",
        })

    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    matched = int(df["club_elo"].notna().sum())
    print(f"Saved ClubElo ratings for {matched}/{len(df)} clubs to {out}")
    if matched < len(df):
        print("Unmatched clubs written with blank club_elo; add mappings to data/external/club_aliases.csv and rerun.")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ClubElo ratings for all clubs in a player-pool CSV.")
    parser.add_argument("--players", type=Path, default=Path("data/player_pool_real.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/external/club_ratings.csv"))
    parser.add_argument("--club-aliases", type=Path, default=Path("data/external/club_aliases.csv"))
    parser.add_argument("--date", default="2026-06-01")
    parser.add_argument("--base-url", default="https://api.clubelo.com")
    parser.add_argument("--no-fallback", action="store_true")
    args = parser.parse_args()
    fetch_club_ratings(args.players, args.out, args.club_aliases, args.date, args.base_url, allow_fallback=not args.no_fallback)


if __name__ == "__main__":
    main()
