from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public international football results CSV.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Raw CSV URL.")
    parser.add_argument("--out", type=Path, default=Path("data/results.csv"), help="Output CSV path.")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(args.url, timeout=60) as response:
        args.out.write_bytes(response.read())
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
