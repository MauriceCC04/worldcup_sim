from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import asdict

from match_models import load_match_model
from simulate_worldcup2026 import build_default_ratings


def main() -> None:
    parser = argparse.ArgumentParser(description="Print one match probability object from the baseline or trained model.")
    parser.add_argument("team_a")
    parser.add_argument("team_b")
    parser.add_argument("--stage", default="group", choices=["group", "knockout"])
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args()

    model = load_match_model(args.model_dir, build_default_ratings())
    prediction = model.predict_match(args.team_a, args.team_b, stage=args.stage)
    print(json.dumps(asdict(prediction), indent=2))


if __name__ == "__main__":
    main()
