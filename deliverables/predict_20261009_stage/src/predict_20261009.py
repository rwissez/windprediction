"""Estimate the UTC day 2026-10-09 from the preceding day's observations.

This is a replay/diagnostic forecast. It uses the same Wind-U6 daily inference
path as the final forecast, but fixes the issue time to 2026-10-09 00:00 UTC.
The input therefore needs observations covering 2026-10-08 00:15–23:55 UTC.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict_uncertainty_day import predict_day


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--station")
    parser.add_argument("--max-gap-minutes", type=float, default=60.0)
    parser.add_argument("--mc-passes", type=int, default=20)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    result = predict_day(
        args.checkpoint,
        args.input,
        args.output_dir,
        issue_time="2026-10-09T00:00:00Z",
        station=args.station,
        max_gap_minutes=args.max_gap_minutes,
        mc_passes=args.mc_passes,
        device_name=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
