#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.data import (
    build_subject_windows,
    compute_normalization,
    parse_raw_file,
    save_subject,
    write_dataset_metadata,
)
from fl_drift_poisoning.reproducibility import (
    replace_directory_atomically,
    sha256_file,
    write_processed_manifest,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare five-activity WISDM client streams.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    return parser.parse_args()


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_config(config, splits)
    data_config = config["data"]
    activities = list(data_config["activities"])
    eligible_ids = sorted({int(item) for name in splits for item in splits[name]})
    excluded = {int(item["id"]): item for item in data_config["excluded_subjects"]}
    subject_min, subject_max = (int(value) for value in data_config["expected_subject_id_range"])
    expected_source_ids = list(range(subject_min, subject_max + 1))
    raw_files = sorted(args.raw_dir.glob(data_config["raw_glob"]))
    if not raw_files:
        raise FileNotFoundError(
            f"No phone accelerometer files found below {args.raw_dir}. See DATA.md."
        )

    files_by_subject: dict[int, Path] = {}
    for path in raw_files:
        match = re.search(r"(?:data_|subject_)?(1[0-9]{3})", path.name)
        if match:
            subject_id = int(match.group(1))
            if subject_id in files_by_subject:
                raise ValueError(f"Multiple raw phone-accelerometer files for subject {subject_id}")
            files_by_subject[subject_id] = path
    missing = sorted(set(expected_source_ids) - set(files_by_subject))
    if missing:
        raise FileNotFoundError(f"Missing raw phone accelerometer files for subjects: {missing}")
    unexpected = sorted(set(files_by_subject) - set(expected_source_ids))
    if unexpected:
        raise ValueError(f"Unexpected raw phone-accelerometer subjects: {unexpected}")

    counts: dict[str, dict[str, object]] = {}
    raw_hashes: dict[str, str] = {}
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-staging-", dir=args.output_dir.parent)
    )
    try:
        observed_exclusions: list[dict[str, object]] = []
        for subject_id in expected_source_ids:
            source = files_by_subject[subject_id]
            records = parse_raw_file(source, set(activities), expected_subject_id=subject_id)
            windows = build_subject_windows(
                records,
                activities=activities,
                sampling_hz=float(data_config["sampling_hz"]),
                max_gap_seconds=float(data_config["max_gap_seconds"]),
                stream_fraction=float(data_config["stream_fraction"]),
                window_samples=int(data_config["window_samples"]),
                stride_samples=int(data_config["stride_samples"]),
            )
            per_activity: dict[str, dict[str, int]] = {}
            missing_activities: list[str] = []
            for label_index, activity in enumerate(activities):
                stream_count = int(np.sum(windows.stream_y == label_index))
                evaluation_count = int(np.sum(windows.evaluation_y == label_index))
                per_activity[activity] = {
                    "stream_windows": stream_count,
                    "evaluation_windows": evaluation_count,
                }
                if stream_count == 0 or evaluation_count == 0:
                    missing_activities.append(activity)

            configured = excluded.get(subject_id)
            if configured is None and missing_activities:
                raise ValueError(
                    f"Eligible subject {subject_id} lacks activities {missing_activities}"
                )
            if configured is not None:
                configured_missing = sorted(
                    str(value) for value in configured["missing_activities"]
                )
                if sorted(missing_activities) != configured_missing:
                    raise ValueError(
                        f"Configured exclusion for subject {subject_id} expects "
                        f"{configured_missing}, observed {sorted(missing_activities)}"
                    )
                observed_exclusions.append(
                    {
                        "id": subject_id,
                        "reason": configured["reason"],
                        "missing_activities": sorted(missing_activities),
                    }
                )
            else:
                save_subject(staging / f"subject_{subject_id}.npz", windows)

            counts[str(subject_id)] = {
                "included": configured is None,
                "stream_windows": len(windows.stream_y),
                "evaluation_windows": len(windows.evaluation_y),
                "per_activity": per_activity,
            }
            raw_hashes[str(source.relative_to(args.raw_dir))] = sha256_file(source)

        if sorted(excluded) != sorted(item["id"] for item in observed_exclusions):
            raise ValueError("Not every configured exclusion was observed in the raw data")

        normalization = compute_normalization(
            staging,
            [int(item) for item in splits["train"]],
            float(data_config["normalization_std_floor"]),
        )
        np.savez(staging / "normalization.npz", mean=normalization.mean, std=normalization.std)
        metadata = {
            "protocol_schema_version": config["schema_version"],
            "dataset": data_config["dataset"],
            "dataset_doi": data_config["dataset_doi"],
            "source_license": "CC BY 4.0",
            "source_subject_count": len(expected_source_ids),
            "included_subject_count": len(eligible_ids),
            "included_subjects": eligible_ids,
            "excluded_subjects": observed_exclusions,
            "splits": splits,
            "raw_sha256": raw_hashes,
            "configuration_sha256": {
                str(args.config): sha256_file(args.config),
                str(args.splits): sha256_file(args.splits),
            },
            "window_counts": counts,
            "normalization": {
                "fit_subjects": splits["train"],
                "mean": normalization.mean.tolist(),
                "std": normalization.std.tolist(),
            },
            "configuration": data_config,
        }
        write_dataset_metadata(staging / "metadata.json", metadata)
        write_processed_manifest(staging)
        (staging / ".gitkeep").touch()
        replace_directory_atomically(staging, args.output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    print(
        json.dumps(
            {
                "source_subjects": len(expected_source_ids),
                "prepared_subjects": len(eligible_ids),
                "excluded_subjects": sorted(excluded),
                "output": str(args.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
