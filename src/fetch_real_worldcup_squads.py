from __future__ import annotations

"""Fetch real 2026 World Cup squad lists and convert them to player-pool CSVs.

Default source: English Wikipedia's 2026 FIFA World Cup squads page, whose
roster tables mirror the official FIFA squad-list structure: shirt number,
position, player, date of birth/age, caps, goals, and club.

The output is intentionally split into:
  * raw_out: roster facts from the source, with no modeling proxies.
  * out: model-ready player pool. This includes the same real roster facts plus
    conservative proxy fields (club_elo, player_rating, estimated market value)
    so the existing squad-feature pipeline can run immediately.

The proxy fields are not official values. They are deterministic estimates based
on age, caps/goals, position, and club-name priors; replace them with real
Transfermarkt/FBref/Opta exports whenever available.
"""

import argparse
import re
import sys
from io import StringIO
from pathlib import Path
from typing import Iterable

import certifi
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag

try:
    from player_features import apply_team_aliases_to_frame
except Exception:  # pragma: no cover - script can still run outside package context
    apply_team_aliases_to_frame = None  # type: ignore

DEFAULT_WIKI_URL = "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads"
EXPECTED_TEAMS = 48
EXPECTED_PLAYERS_PER_TEAM = 26
MIN_PLAYERS_PER_TEAM = 23
MAX_PLAYERS_PER_TEAM = 26
EXPECTED_TOTAL_PLAYERS = EXPECTED_TEAMS * EXPECTED_PLAYERS_PER_TEAM

TOP_CLUBS = {
    # Very top / Champions League regulars
    "Real Madrid": 1930,
    "Barcelona": 1890,
    "Manchester City": 1920,
    "Liverpool": 1880,
    "Arsenal": 1860,
    "Bayern Munich": 1900,
    "Paris Saint-Germain": 1870,
    "Inter Milan": 1860,
    "Juventus": 1810,
    "Chelsea": 1810,
    "Atletico Madrid": 1810,
    "Atlético Madrid": 1810,
    "Bayer Leverkusen": 1810,
    "Borussia Dortmund": 1800,
    "Napoli": 1800,
    "Milan": 1790,
    "AC Milan": 1790,
    "Tottenham Hotspur": 1780,
    "Manchester United": 1780,
    "Newcastle United": 1760,
    "Aston Villa": 1760,
    "Roma": 1760,
    "Lazio": 1740,
    "Benfica": 1760,
    "Porto": 1740,
    "Sporting CP": 1750,
    "PSV Eindhoven": 1740,
    "Ajax": 1720,
    "Feyenoord": 1720,
    "RB Leipzig": 1760,
    "Eintracht Frankfurt": 1730,
    "Monaco": 1730,
    "Lyon": 1710,
    "Marseille": 1710,
    "Real Sociedad": 1720,
    "Athletic Bilbao": 1710,
    "Villarreal": 1700,
    "Sevilla": 1690,
    "Real Betis": 1690,
    "Fenerbahçe": 1690,
    "Fenerbahce": 1690,
    "Galatasaray": 1690,
    "Al Hilal": 1680,
    "Al Nassr": 1660,
    "Palmeiras": 1680,
    "Flamengo": 1680,
    "River Plate": 1670,
    "Boca Juniors": 1660,
    "Inter Miami": 1650,
}

LEAGUE_KEYWORDS = {
    # approximate club-strength fallbacks from club names / common domestic leagues
    "United": 1660,
    "City": 1660,
    "Real ": 1660,
    "Sporting": 1640,
    "Dynamo": 1620,
    "Dinamo": 1620,
    "Slavia": 1610,
    "Sparta": 1610,
    "Olympiacos": 1640,
    "Panathinaikos": 1620,
    "Celtic": 1640,
    "Rangers": 1630,
    "Club América": 1620,
    "America": 1600,
    "Monterrey": 1610,
    "Tigres": 1610,
    "Cruz Azul": 1590,
}

POSITION_MAP = {
    "GK": "GK",
    "Goalkeeper": "GK",
    "DF": "DEF",
    "Defender": "DEF",
    "MF": "MID",
    "Midfielder": "MID",
    "FW": "FWD",
    "Forward": "FWD",
}


def _clean_text(value: object) -> str:
    text = str(value or "")
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _flatten_columns(columns: Iterable[object]) -> list[str]:
    out: list[str] = []
    for col in columns:
        if isinstance(col, tuple):
            parts = [str(x) for x in col if str(x).strip() and not str(x).startswith("Unnamed")]
            out.append(" ".join(parts).strip())
        else:
            out.append(str(col).strip())
    return out


def _normalize_header(name: object) -> str:
    text = _clean_text(name).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    aliases = {
        "no": "shirt_number",
        "number": "shirt_number",
        "pos": "position",
        "position": "position",
        "player": "player",
        "date_of_birth_age": "date_of_birth_age",
        "date_of_birth": "date_of_birth_age",
        "dob_age": "date_of_birth_age",
        "caps": "caps",
        "goals": "intl_goals",
        "club": "club",
    }
    return aliases.get(text, text)


def _parse_age(text: object) -> float:
    s = _clean_text(text)
    m = re.search(r"aged\s+(\d+)", s, flags=re.I)
    if m:
        return float(m.group(1))
    return float("nan")


def _parse_dob(text: object) -> str:
    s = _clean_text(text)
    m = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    # Fallback for strings like 'May 17, 2000 (aged 26)'.
    dt = pd.to_datetime(s.replace("(aged", " (aged"), errors="coerce")
    if pd.notna(dt):
        return str(dt.date())
    return ""


def _normalize_position(pos: object) -> str:
    p = _clean_text(pos).upper()
    p = re.sub(r"^[0-9]+", "", p).strip()
    if "GK" in p or "GOALKEEP" in p:
        return "GK"
    if "DF" in p or "DEF" in p:
        return "DEF"
    if "MF" in p or "MID" in p:
        return "MID"
    if "FW" in p or "FOR" in p or "STRIK" in p:
        return "FWD"
    return POSITION_MAP.get(p, p or "UNK")


def _to_num(value: object, default: float = 0.0) -> float:
    try:
        val = pd.to_numeric(str(value).replace(",", ""), errors="coerce")
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


def _club_elo(club: object) -> float:
    club_name = _clean_text(club)
    if not club_name:
        return 1550.0
    normalized = club_name.replace("A.C.", "AC").replace("F.C.", "FC").replace("S.S.C.", "")
    for key, val in TOP_CLUBS.items():
        if key.lower() == normalized.lower() or key.lower() in normalized.lower():
            return float(val)
    for key, val in LEAGUE_KEYWORDS.items():
        if key.lower() in normalized.lower():
            return float(val)
    return 1580.0


def _age_adjustment(age: float) -> float:
    if not np.isfinite(age) or age <= 0:
        return 0.0
    # Peak around 26-29; light penalties for teenagers and 34+ players.
    return float(max(-7.0, 5.0 - 0.18 * (age - 27.0) ** 2))


def _estimate_player_rating(row: pd.Series) -> float:
    age = float(row.get("age", 0.0) or 0.0)
    caps = float(row.get("caps", 0.0) or 0.0)
    goals = float(row.get("intl_goals", 0.0) or 0.0)
    club_elo = float(row.get("club_elo", 1580.0) or 1580.0)
    pos = str(row.get("position", "UNK"))
    rating = 45.0
    rating += (club_elo - 1500.0) / 18.0
    rating += 8.0 * (np.log1p(max(caps, 0.0)) / np.log1p(150.0))
    rating += _age_adjustment(age)
    if pos == "FWD":
        rating += min(7.0, 1.6 * np.log1p(max(goals, 0.0)))
    elif pos == "MID":
        rating += min(5.0, 1.1 * np.log1p(max(goals, 0.0)))
    elif pos == "DEF":
        rating += min(3.0, 0.7 * np.log1p(max(goals, 0.0)))
    elif pos == "GK":
        rating += 1.5 * (np.log1p(max(caps, 0.0)) / np.log1p(150.0))
    return float(np.clip(rating, 42.0, 93.0))


def _estimate_market_value_eur(row: pd.Series) -> float:
    # Deterministic proxy, not an official market value. The point is to keep
    # existing downstream features informative until real market values are supplied.
    rating = float(row.get("player_rating", 50.0) or 50.0)
    age = float(row.get("age", 27.0) or 27.0)
    pos = str(row.get("position", "UNK"))
    base = max(0.3, np.exp((rating - 50.0) / 9.0)) * 1_000_000.0
    age_factor = max(0.35, 1.15 - 0.035 * max(age - 24.0, 0.0))
    pos_factor = {"GK": 0.65, "DEF": 0.85, "MID": 1.0, "FWD": 1.15}.get(pos, 0.8)
    return float(np.clip(base * age_factor * pos_factor, 100_000.0, 180_000_000.0))


def _estimate_minutes(row: pd.Series) -> float:
    rating = float(row.get("player_rating", 50.0) or 50.0)
    age = float(row.get("age", 27.0) or 27.0)
    minutes = 900.0 + 45.0 * max(rating - 50.0, 0.0)
    if age < 21:
        minutes *= 0.78
    if age > 33:
        minutes *= 0.86
    return float(np.clip(minutes, 450.0, 3600.0))


def _is_roster_table(table: Tag) -> bool:
    headers = " ".join(th.get_text(" ", strip=True) for th in table.find_all("th"))
    normalized = headers.lower()
    return all(token in normalized for token in ["player", "club"]) and ("pos" in normalized or "position" in normalized)


def _heading_text(tag: Tag) -> str:
    # Remove edit links and reference clutter.
    text = tag.get_text(" ", strip=True)
    text = re.sub(r"\[edit\]", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _nearest_previous_team_heading(table: Tag) -> str:
    """Return the closest preceding h3/h4 heading for a roster table.

    Modern MediaWiki pages often wrap headings like this:
        <div class="mw-heading mw-heading3"><h3>Team</h3></div>
    Older parsers that call find_next_sibling() on the h3 itself miss the
    following table, because the table is a sibling of the wrapper div, not the
    h3 tag. Walking backward from the table to the nearest h3/h4 works for both
    wrapped and unwrapped heading layouts.
    """
    heading = table.find_previous(["h3", "h4"])
    if heading is None:
        return ""
    return _heading_text(heading)


def parse_wikipedia_squads_html(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    rows: list[pd.DataFrame] = []

    # Robust strategy: parse every roster-looking table, then assign its team
    # from the nearest preceding h3/h4 heading. This is more reliable than
    # assuming the table is a direct sibling of the heading, because current
    # Wikipedia/MediaWiki HTML wraps headings in mw-heading divs.
    roster_tables = [table for table in soup.find_all("table") if _is_roster_table(table)]

    # Fallback for pages where table headers are flattened oddly: try all tables
    # with pandas and keep those whose resulting columns look like squad tables.
    if not roster_tables:
        for table in soup.find_all("table"):
            try:
                parsed = pd.read_html(StringIO(str(table)))[0]
            except Exception:
                continue
            cols = [_normalize_header(c) for c in _flatten_columns(parsed.columns)]
            if "player" in cols and "club" in cols and ("position" in cols or "pos" in cols):
                roster_tables.append(table)

    for table in roster_tables:
        team = _nearest_previous_team_heading(table)
        if not team or team.lower() in {"statistics", "players", "coaches", "age"}:
            continue
        try:
            parsed = pd.read_html(StringIO(str(table)))[0]
        except ValueError:
            continue
        parsed.columns = [_normalize_header(c) for c in _flatten_columns(parsed.columns)]
        if "player" not in parsed.columns or "club" not in parsed.columns:
            continue
        if "position" not in parsed.columns and "pos" in parsed.columns:
            parsed = parsed.rename(columns={"pos": "position"})
        parsed["team"] = team
        rows.append(parsed)

    if not rows:
        # Help users diagnose whether the issue is the source page, an antibot
        # response, or another HTML-layout change.
        headings = [_heading_text(h) for h in soup.find_all(["h2", "h3", "h4"])[:20]]
        table_count = len(soup.find_all("table"))
        raise ValueError(
            "Could not find any squad tables in the supplied HTML. "
            f"Found {table_count} table tags. First headings: {headings}. "
            "If this came from a web request, save the page with your browser and rerun with --html-file, "
            "or try again later because the source may have returned a non-article/antibot page."
        )

    df = pd.concat(rows, ignore_index=True)
    keep = [c for c in ["team", "shirt_number", "position", "player", "date_of_birth_age", "caps", "intl_goals", "club"] if c in df.columns]
    df = df[keep].copy()
    df["team"] = df["team"].map(_clean_text)
    df["player"] = df["player"].map(_clean_text).str.replace(" (captain)", "", regex=False).str.strip()
    df["club"] = df["club"].map(_clean_text)
    df["position"] = df.get("position", pd.Series("UNK", index=df.index)).map(_normalize_position)
    if "shirt_number" in df.columns:
        df["shirt_number"] = pd.to_numeric(df["shirt_number"], errors="coerce").astype("Int64")
    else:
        df["shirt_number"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["caps"] = df.get("caps", pd.Series(0, index=df.index)).map(_to_num).astype(float)
    df["intl_goals"] = df.get("intl_goals", pd.Series(0, index=df.index)).map(_to_num).astype(float)
    dob_age = df.get("date_of_birth_age", pd.Series("", index=df.index))
    df["date_of_birth"] = dob_age.map(_parse_dob)
    df["age"] = dob_age.map(_parse_age)
    df = df.drop(columns=["date_of_birth_age"], errors="ignore")
    df = df.dropna(subset=["team", "player"]).drop_duplicates(["team", "player"], keep="first")
    return df.reset_index(drop=True)

def add_model_ready_proxies(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["club_elo"] = df["club"].map(_club_elo)
    df["player_rating"] = df.apply(_estimate_player_rating, axis=1)
    df["market_value_eur"] = df.apply(_estimate_market_value_eur, axis=1)
    df["club_minutes"] = df.apply(_estimate_minutes, axis=1)
    df["top5_league_minutes"] = np.where(df["club_elo"] >= 1700, df["club_minutes"], 0.0)
    df["champions_league_minutes"] = np.where(df["club_elo"] >= 1760, df["club_minutes"] * 0.25, 0.0)
    df["projected_starter"] = 0
    for team, idx in df.groupby("team").groups.items():
        top = df.loc[idx].sort_values("player_rating", ascending=False).head(11).index
        df.loc[top, "projected_starter"] = 1
    df["available"] = 1
    df["injured"] = 0
    df["suspended"] = 0
    df["injury_severity"] = 0.0
    # Sparse stat proxies: use international goals as one real signal; leave advanced metrics zero.
    df["goals"] = np.where(df["position"].isin(["FWD", "MID"]), np.minimum(df["intl_goals"], 25.0), 0.0)
    df["assists"] = 0.0
    df["xg"] = 0.0
    df["xa"] = 0.0
    df["shots"] = 0.0
    df["key_passes"] = 0.0
    df["tackles"] = 0.0
    df["interceptions"] = 0.0
    df["clearances"] = 0.0
    df["aerials_won"] = 0.0
    df["save_pct"] = 0.0
    df["goals_prevented"] = 0.0
    df["set_piece_xg"] = 0.0
    df["source"] = "wikipedia_2026_fifa_world_cup_squads"
    df["model_proxy_fields"] = "club_elo,player_rating,market_value_eur,club_minutes,projected_starter"
    return df




def trim_overfull_squads(model_ready: pd.DataFrame, raw: pd.DataFrame, expected_players_per_team: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trim teams with more than the expected number of players to the strongest inferred 26.

    Some public squad pages temporarily contain preliminary or expanded lists even after
    final squads are announced. This keeps the pipeline runnable by preserving all teams
    and selecting the highest-rated players according to the deterministic proxy rating.
    The validation report records which teams were trimmed so users can audit them.
    """
    selected_indices: list[int] = []
    report_rows = []
    for team, grp in model_ready.groupby("team", sort=True):
        before = int(len(grp))
        if before > expected_players_per_team:
            keep = grp.sort_values(["projected_starter", "player_rating", "caps"], ascending=[False, False, False]).head(expected_players_per_team)
            action = f"trimmed_to_{expected_players_per_team}"
        else:
            keep = grp
            action = "kept"
        selected_indices.extend(list(keep.index))
        report_rows.append({
            "team": team,
            "players_before": before,
            "players_after": int(len(keep)),
            "action": action,
        })
    trimmed_model_ready = model_ready.loc[selected_indices].copy().reset_index(drop=True)
    trimmed_raw = raw.loc[selected_indices].copy().reset_index(drop=True)
    report = pd.DataFrame(report_rows).sort_values("team")
    return trimmed_model_ready, trimmed_raw, report


def fetch_html(url: str, timeout: int = 60) -> str:
    headers = {"User-Agent": "worldcup2026-ml-sim/1.0 (squad data research)"}
    response = requests.get(url, headers=headers, timeout=timeout, verify=certifi.where())
    response.raise_for_status()
    return response.text


def load_html(url: str | None, html_file: Path | None) -> str:
    if html_file is not None:
        return Path(html_file).read_text(encoding="utf-8")
    if not url:
        url = DEFAULT_WIKI_URL
    return fetch_html(url)


def write_empty_injuries(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["team", "player", "status", "available", "injured", "suspended", "injury_severity"]).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real 2026 World Cup squad rosters and write player-pool CSVs.")
    parser.add_argument("--url", default=DEFAULT_WIKI_URL, help="Squad page URL. Default: English Wikipedia squads page.")
    parser.add_argument("--html-file", type=Path, default=None, help="Optional local HTML file for offline parsing/tests.")
    parser.add_argument("--out", type=Path, default=Path("data/player_pool_2026_real.csv"), help="Model-ready player-pool CSV output.")
    parser.add_argument("--raw-out", type=Path, default=Path("data/player_pool_2026_real_raw.csv"), help="Raw roster facts output.")
    parser.add_argument("--injuries-out", type=Path, default=Path("data/injuries_suspensions_2026_real.csv"), help="Empty injuries/suspensions template output.")
    parser.add_argument("--aliases", type=Path, default=Path("data/name_aliases.csv"))
    parser.add_argument("--expected-teams", type=int, default=EXPECTED_TEAMS)
    parser.add_argument("--expected-players-per-team", type=int, default=EXPECTED_PLAYERS_PER_TEAM, help="Target squad size for trimming overfull public-source lists. Default: 26.")
    parser.add_argument("--min-players-per-team", type=int, default=MIN_PLAYERS_PER_TEAM, help="Minimum legal final-squad size for strict validation. FIFA final lists can contain 23 to 26 players. Default: 23.")
    parser.add_argument("--max-players-per-team", type=int, default=MAX_PLAYERS_PER_TEAM, help="Maximum legal final-squad size for strict validation. Default: 26.")
    parser.add_argument("--strict", action="store_true", help="Fail unless the source covers every expected team and every squad size is within --min-players-per-team and --max-players-per-team after optional trimming.")
    parser.add_argument("--trim-overfull-squads", action="store_true", help="If a source table contains more than the expected squad size, keep the top inferred players so every team has at most 26 rows. This is useful when a page mixes preliminary and final squads.")
    parser.add_argument("--validation-out", type=Path, default=Path("data/player_pool_2026_real_validation.csv"), help="Validation report for parsed squad sizes and any trimming.")
    args = parser.parse_args()

    html = load_html(args.url, args.html_file)
    raw = parse_wikipedia_squads_html(html)
    if apply_team_aliases_to_frame is not None and args.aliases and args.aliases.exists():
        raw = apply_team_aliases_to_frame(raw, args.aliases, team_col="team")

    model_ready = add_model_ready_proxies(raw)

    if args.trim_overfull_squads:
        model_ready, raw, validation = trim_overfull_squads(model_ready, raw, args.expected_players_per_team)
    else:
        validation = raw.groupby("team")["player"].count().reset_index(name="players_before")
        validation["players_after"] = validation["players_before"]
        validation["action"] = "kept"

    args.raw_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.raw_out, index=False)
    model_ready.to_csv(args.out, index=False)
    write_empty_injuries(args.injuries_out)

    counts = raw.groupby("team")["player"].count().sort_index()
    n_teams = int(counts.shape[0])
    n_players = int(counts.sum())
    below_min_counts = counts[counts < args.min_players_per_team]
    above_max_counts = counts[counts > args.max_players_per_team]
    invalid_counts = counts[(counts < args.min_players_per_team) | (counts > args.max_players_per_team)]
    non_target_counts = counts[counts != args.expected_players_per_team]

    # Add validation columns so downstream users can distinguish legal short squads
    # from true parsing/source failures. FIFA final lists are allowed to contain
    # 23 to 26 players, so 25-player teams should pass strict validation.
    validation = validation.copy()
    validation["min_players_per_team"] = args.min_players_per_team
    validation["max_players_per_team"] = args.max_players_per_team
    validation["target_players_per_team"] = args.expected_players_per_team
    validation["strict_status"] = validation["players_after"].apply(
        lambda x: "valid_range" if args.min_players_per_team <= int(x) <= args.max_players_per_team else "invalid_range"
    )
    validation.to_csv(args.validation_out, index=False)

    print(f"Saved raw roster facts to {args.raw_out}")
    print(f"Saved model-ready player pool to {args.out}")
    print(f"Saved squad validation report to {args.validation_out}")
    print(f"Saved empty injury/suspension template to {args.injuries_out}")
    print(f"Parsed {n_players} players across {n_teams} teams after optional trimming.")
    trimmed = validation[validation["action"].astype(str).str.contains("trimmed", na=False)]
    if not trimmed.empty:
        print("Overfull source squads trimmed. Audit these teams in the validation report:")
        print(trimmed.to_string(index=False))
    if not non_target_counts.empty:
        print(f"Teams not matching target squad size ({args.expected_players_per_team}) after optional trimming:")
        print(non_target_counts.to_string())
        legal_short = non_target_counts[(non_target_counts >= args.min_players_per_team) & (non_target_counts <= args.max_players_per_team)]
        if not legal_short.empty:
            print("These are still valid under the configured legal range "
                  f"[{args.min_players_per_team}, {args.max_players_per_team}].")
    if not invalid_counts.empty:
        print("Teams outside the configured legal squad-size range after optional trimming:")
        print(invalid_counts.to_string())
    if n_teams != args.expected_teams:
        print(f"Warning: expected {args.expected_teams} teams, found {n_teams}.")
    if args.strict and (n_teams != args.expected_teams or not invalid_counts.empty):
        raise SystemExit(
            "Strict squad validation failed. See "
            f"{args.validation_out}. Strict mode allows squad sizes in "
            f"[{args.min_players_per_team}, {args.max_players_per_team}], not only exactly "
            f"{args.expected_players_per_team}. If a public source contains preliminary overfull lists, "
            "rerun with --trim-overfull-squads; if a source is under the legal minimum, omit --strict or use a different source."
        )

    summary = model_ready.groupby("team").agg(
        players=("player", "count"),
        avg_age=("age", "mean"),
        total_caps=("caps", "sum"),
        total_goals=("intl_goals", "sum"),
        avg_rating=("player_rating", "mean"),
    ).reset_index()
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
