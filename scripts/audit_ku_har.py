#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fl_drift_poisoning.feasibility import audit_subject_activity_coverage


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit KU-HAR subject/activity coverage without training or scoring models."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--activity-directory",
        action="append",
        required=True,
        dest="activity_directories",
    )
    parser.add_argument("--minimum-eligible-subjects", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    result = audit_subject_activity_coverage(
        args.archive,
        target_activity_directories=tuple(args.activity_directories),
        minimum_eligible_subjects=args.minimum_eligible_subjects,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")
    return 0 if result["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
