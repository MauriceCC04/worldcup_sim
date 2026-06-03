#!/usr/bin/env python3
from __future__ import annotations

"""Make the repository user-facing by removing public v2/v3 naming.

Run this from the repository root after the transition simulator/backtest tests pass.
It promotes the latest transition/backtest implementations to canonical filenames,
updates references in code/docs, moves obsolete v2/v3 modules out of src/, and
prints any remaining v2/v3 references for manual review.

The script is intentionally conservative:
- existing canonical files are backed up under .cleanup_backup_user_facing/;
- legacy v2/v3 files are moved to the backup directory, not deleted permanently;
- binary/generated directories such as .git, .venv, models, outputs, and caches are skipped.
"""

from pathlib import Path
import re
import shutil
import sys
from typing import Iterable

ROOT = Path.cwd()
BACKUP = ROOT / ".cleanup_backup_user_facing"

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "models",
    "outputs",
    "reports",
    "node_modules",
}

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".rst",
    ".csv",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".json",
    ".sh",
    ".bash",
    "",
}

# Promote latest implementations to clean public names.
PROMOTIONS = [
    ("src/backtest_transition_tournaments_v3.py", "src/backtest_transition_tournaments.py"),
    ("src/transition_worldcup32_v3.py", "src/transition_worldcup32.py"),
]

# Obsolete public/experimental files to remove from the user-facing code tree if present.
# They are moved to BACKUP, not destroyed.
LEGACY_PATHS = [
    "src/backtest_transition_tournaments_v2.py",
    "src/backtest_transition_tournaments_v3.py",
    "src/transition_worldcup32_v2.py",
    "src/transition_worldcup32_v3.py",
    "src/transition_worldcup2026_v2.py",
    "src/transition_worldcup2026_v3.py",
]

# Targeted replacements. Avoid global 'v3' -> '' because legitimate prose can contain versions.
REPLACEMENTS = [
    ("backtest_transition_tournaments_v3.py", "backtest_transition_tournaments.py"),
    ("backtest_transition_tournaments_v3", "backtest_transition_tournaments"),
    ("backtest_transition_tournaments_v2.py", "backtest_transition_tournaments.py"),
    ("backtest_transition_tournaments_v2", "backtest_transition_tournaments"),
    ("transition_worldcup32_v3.py", "transition_worldcup32.py"),
    ("transition_worldcup32_v3", "transition_worldcup32"),
    ("transition_worldcup32_v2.py", "transition_worldcup32.py"),
    ("transition_worldcup32_v2", "transition_worldcup32"),
    ("backtests_transition_v3", "backtests_transition"),
    ("backtests_transition_v2", "backtests_transition"),
    ("transition_backtests_v3", "transition_backtests"),
    ("transition_backtests_v2", "transition_backtests"),
    ("World Cup transition v3", "World Cup transition"),
    ("transition v3", "transition"),
    ("v3 backtest", "backtest"),
    ("v2 backtest", "backtest"),
]

# Files where remaining v2/v3 references are acceptable after cleanup.
ALLOWED_REMAINING = {
    "cleanup_user_facing_names.py",
}


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def backup_path(path: Path) -> Path:
    return BACKUP / rel(path)


def ensure_backup(path: Path) -> None:
    if not path.exists():
        return
    dest = backup_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    if path.is_dir():
        shutil.copytree(path, dest)
    else:
        shutil.copy2(path, dest)


def promote(src_rel: str, dst_rel: str) -> None:
    src = ROOT / src_rel
    dst = ROOT / dst_rel
    if not src.exists():
        print(f"skip promotion; source missing: {src_rel}")
        return
    ensure_backup(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"promoted {src_rel} -> {dst_rel}")


def move_legacy(path_rel: str) -> None:
    path = ROOT / path_rel
    if not path.exists():
        return
    dest = backup_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    else:
        shutil.move(str(path), str(dest))
    print(f"moved legacy {path_rel} -> {rel(dest)}")


def should_skip(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & SKIP_DIRS) or BACKUP in path.parents


def iter_text_files() -> Iterable[Path]:
    for path in ROOT.rglob("*"):
        if should_skip(path):
            continue
        if not path.is_file():
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in {"Makefile"}:
            continue
        yield path


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def apply_replacements() -> None:
    changed = []
    for path in iter_text_files():
        text = read_text(path)
        if text is None:
            continue
        new = text
        for old, repl in REPLACEMENTS:
            new = new.replace(old, repl)
        if new != text:
            ensure_backup(path)
            path.write_text(new, encoding="utf-8")
            changed.append(rel(path))
    if changed:
        print("updated references in:")
        for item in changed:
            print(f"  {item}")
    else:
        print("no textual references needed updating")


def rename_existing_output_dirs() -> None:
    # Optional convenience for local generated artifacts. These paths are usually gitignored.
    for parent_name in ["outputs", "models"]:
        parent = ROOT / parent_name
        if not parent.exists():
            continue
        mappings = [
            (parent / "backtests_transition_v3", parent / "backtests_transition"),
            (parent / "backtests_transition_v2", parent / "backtests_transition"),
            (parent / "transition_backtests_v3", parent / "transition_backtests"),
            (parent / "transition_backtests_v2", parent / "transition_backtests"),
        ]
        for old, new in mappings:
            if old.exists() and not new.exists():
                old.rename(new)
                print(f"renamed generated directory {rel(old)} -> {rel(new)}")


def report_remaining() -> int:
    pattern = re.compile(r"\b(v2|v3)\b|_v2\b|_v3\b", re.IGNORECASE)
    hits: list[tuple[str, int, str]] = []
    for path in iter_text_files():
        if path.name in ALLOWED_REMAINING:
            continue
        text = read_text(path)
        if text is None:
            continue
        for idx, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                hits.append((rel(path), idx, line.strip()))
    if not hits:
        print("no remaining user-facing v2/v3 references found in tracked text-like files")
        return 0
    print("remaining v2/v3 references to review:")
    for path, line_no, line in hits[:200]:
        print(f"  {path}:{line_no}: {line}")
    if len(hits) > 200:
        print(f"  ... {len(hits) - 200} more")
    return len(hits)


def main() -> int:
    if not (ROOT / "src").exists():
        print("Run this script from the repository root; ./src was not found.", file=sys.stderr)
        return 2
    BACKUP.mkdir(exist_ok=True)

    for src, dst in PROMOTIONS:
        promote(src, dst)
    apply_replacements()
    for path in LEGACY_PATHS:
        move_legacy(path)
    rename_existing_output_dirs()

    print("\nRecommended checks:")
    print("  python -m py_compile src/transition_worldcup32.py src/backtest_transition_tournaments.py src/transition_worldcup2026_prod.py")
    print("  pytest")
    print("  grep -R \"v2\\|v3\" -n src tests README.md Makefile pyproject.toml 2>/dev/null || true")
    print("\nBackup directory:")
    print(f"  {rel(BACKUP)}")
    print()
    remaining = report_remaining()
    return 0 if remaining == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
