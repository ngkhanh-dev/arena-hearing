#!/usr/bin/env python3
"""Run H1a and H1b on original four-channel WAVs and write a rehearsal report."""

from __future__ import annotations

import argparse
from pathlib import Path

from arena_hearing.doorway_report import write_rehearsal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="schema-v1 doorway recordings manifest")
    parser.add_argument("--belief-settings", type=Path, required=True, help="frozen schema-v1 belief settings (JSON)")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    parser.add_argument("--workers", type=int, default=1, help="parallel place evaluations")
    parser.add_argument("--recording-kind", choices=("render", "real", "unspecified"), default="unspecified")
    args = parser.parse_args()
    try:
        coverage = write_rehearsal(args.manifest, args.belief_settings, args.output, workers=args.workers, recording_kind=args.recording_kind)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"{args.output / 'summary.md'} ({'complete coverage' if coverage['complete'] else 'incomplete coverage'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
