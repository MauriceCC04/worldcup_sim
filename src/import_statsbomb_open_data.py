from __future__ import annotations

"""Aggregate player-level features from StatsBomb Open Data.

This is an optional open-data source. It is most useful for international players
who appear in StatsBomb's free competitions (for example prior World Cups, Euros,
Copa America, Women's competitions depending on the repository contents). It does
not replace current club-season data, but it fills genuine event-data features
instead of leaving xG/xA/defensive actions at zero.

Usage options:
  1. Clone/download statsbomb/open-data and point --data-dir at its data folder.
  2. Pass --download to fetch the GitHub repository zip into data/external.
"""

import argparse
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import certifi
import pandas as pd
import requests


DEFAULT_ZIP_URL = "https://github.com/statsbomb/open-data/archive/refs/heads/master.zip"


def download_zip(url: str, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "worldcup-predictor/1.0 (+research; StatsBomb Open Data)"}
    with requests.get(url, stream=True, timeout=120, headers=headers, verify=certifi.where()) as resp:
        resp.raise_for_status()
        with open(out_zip, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def extract_data_dir(zip_path: Path, extract_to: Path) -> Path:
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_to)
    candidates = list(extract_to.glob("*/data")) + list(extract_to.glob("data"))
    if not candidates:
        raise FileNotFoundError(f"Could not find StatsBomb data folder after extracting {zip_path}")
    return candidates[0]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def iter_match_ids(data_dir: Path, competitions: set[str] | None = None, seasons: set[str] | None = None, max_matches: int | None = None):
    comps_path = data_dir / "competitions.json"
    if not comps_path.exists():
        raise FileNotFoundError(f"StatsBomb competitions.json not found in {data_dir}")
    comps = load_json(comps_path)
    yielded = 0
    for comp in comps:
        comp_name = str(comp.get("competition_name", ""))
        season_name = str(comp.get("season_name", ""))
        if competitions and comp_name not in competitions:
            continue
        if seasons and season_name not in seasons:
            continue
        comp_id = comp.get("competition_id")
        season_id = comp.get("season_id")
        matches_path = data_dir / "matches" / str(comp_id) / f"{season_id}.json"
        if not matches_path.exists():
            continue
        for match in load_json(matches_path):
            yield int(match["match_id"]), comp_name, season_name
            yielded += 1
            if max_matches is not None and yielded >= max_matches:
                return


def truthy_nested(event: dict, path: list[str]) -> bool:
    obj = event
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return False
        obj = obj[key]
    return bool(obj)


def aggregate_events(data_dir: Path, match_rows: list[tuple[int, str, str]]) -> pd.DataFrame:
    rows: dict[tuple[str, str], dict[str, float | str]] = {}

    def getrow(team: str, player: str) -> dict[str, float | str]:
        key = (team, player)
        if key not in rows:
            rows[key] = {
                "team": team,
                "player": player,
                "xg": 0.0,
                "xa": 0.0,
                "goals": 0.0,
                "assists": 0.0,
                "shots": 0.0,
                "key_passes": 0.0,
                "tackles": 0.0,
                "interceptions": 0.0,
                "clearances": 0.0,
                "aerials_won": 0.0,
                "set_piece_xg": 0.0,
                "statsbomb_events": 0.0,
                "statsbomb_matches_seen": set(),
            }
        return rows[key]

    for match_id, comp_name, season_name in match_rows:
        events_path = data_dir / "events" / f"{match_id}.json"
        if not events_path.exists():
            continue
        try:
            events = load_json(events_path)
        except json.JSONDecodeError:
            continue
        for ev in events:
            player_obj = ev.get("player") or {}
            team_obj = ev.get("team") or {}
            player = player_obj.get("name")
            team = team_obj.get("name")
            if not player or not team:
                continue
            row = getrow(str(team), str(player))
            row["statsbomb_events"] = float(row["statsbomb_events"]) + 1.0
            row["statsbomb_matches_seen"].add(match_id)  # type: ignore[union-attr]
            etype = (ev.get("type") or {}).get("name", "")
            if etype == "Shot":
                shot = ev.get("shot") or {}
                xg = float(shot.get("statsbomb_xg") or 0.0)
                row["shots"] = float(row["shots"]) + 1.0
                row["xg"] = float(row["xg"]) + xg
                if (shot.get("outcome") or {}).get("name") == "Goal":
                    row["goals"] = float(row["goals"]) + 1.0
                if (shot.get("type") or {}).get("name") in {"Free Kick", "Penalty", "Corner"}:
                    row["set_piece_xg"] = float(row["set_piece_xg"]) + xg
            elif etype == "Pass":
                pas = ev.get("pass") or {}
                if pas.get("shot_assist") or pas.get("goal_assist"):
                    row["key_passes"] = float(row["key_passes"]) + 1.0
                    # StatsBomb does not attach xA directly to all passes; count key-pass volume.
                    row["xa"] = float(row["xa"]) + 0.08
                if pas.get("goal_assist"):
                    row["assists"] = float(row["assists"]) + 1.0
            elif etype == "Duel":
                duel = ev.get("duel") or {}
                if (duel.get("type") or {}).get("name") == "Tackle":
                    row["tackles"] = float(row["tackles"]) + 1.0
            elif etype == "Interception":
                row["interceptions"] = float(row["interceptions"]) + 1.0
            elif etype == "Clearance":
                row["clearances"] = float(row["clearances"]) + 1.0
            elif etype in {"Ball Recovery", "Pressure"}:
                # Small defensive signal; not mapped directly to model columns beyond tackles/interceptions.
                pass

    clean_rows = []
    for row in rows.values():
        matches = row.pop("statsbomb_matches_seen")
        row["statsbomb_matches"] = float(len(matches))
        clean_rows.append(row)
    return pd.DataFrame(clean_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate player features from StatsBomb Open Data.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to statsbomb/open-data/data")
    parser.add_argument("--download", action="store_true", help="Download StatsBomb open-data zip if --data-dir is not supplied")
    parser.add_argument("--zip-url", default=DEFAULT_ZIP_URL)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/external/statsbomb_open_data"))
    parser.add_argument("--competition", action="append", default=None, help="Competition name to include; may be repeated. Default: all.")
    parser.add_argument("--season", action="append", default=None, help="Season name to include; may be repeated. Default: all.")
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("data/external/player_performance_statsbomb.csv"))
    args = parser.parse_args()

    data_dir = args.data_dir
    if data_dir is None:
        if not args.download:
            raise SystemExit("Provide --data-dir pointing to statsbomb/open-data/data, or pass --download.")
        zip_path = args.cache_dir / "statsbomb_open_data.zip"
        if not zip_path.exists():
            print(f"Downloading StatsBomb Open Data zip to {zip_path}")
            download_zip(args.zip_url, zip_path)
        data_dir = extract_data_dir(zip_path, args.cache_dir / "extracted")
        print(f"Using StatsBomb data folder: {data_dir}")

    comps = set(args.competition) if args.competition else None
    seasons = set(args.season) if args.season else None
    match_rows = list(iter_match_ids(data_dir, competitions=comps, seasons=seasons, max_matches=args.max_matches))
    if not match_rows:
        raise SystemExit("No StatsBomb matches matched the supplied filters.")
    print(f"Aggregating {len(match_rows)} StatsBomb matches...")
    df = aggregate_events(data_dir, match_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved StatsBomb player-performance aggregate: {args.out} ({len(df)} player/team rows)")


if __name__ == "__main__":
    main()
