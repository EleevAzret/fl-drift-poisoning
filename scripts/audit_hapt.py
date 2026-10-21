#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fl_drift_poisoning.feasibility import audit_hapt_window_feasibility


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit HAPT class coverage and select a window without model evaluation."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    result = audit_hapt_window_feasibility(
        args.archive,
        source_sampling_hz=50,
        target_sampling_hz=20,
        stream_fraction=0.8,
        window_duration_candidates_seconds=(1, 2, 3, 4, 5),
        stride_fraction=0.5,
        minimum_stream_windows_per_class=60,
        minimum_evaluation_windows_per_class=1,
        expected_subject_ids=tuple(range(1, 31)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")
    return 0 if result["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
