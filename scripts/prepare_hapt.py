#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.data import compute_normalization, save_subject, write_dataset_metadata
from fl_drift_poisoning.hapt import load_hapt_windows
from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    environment_manifest,
    processed_data_identity,
    producing_commit,
    replace_directory_atomically,
    replication_provenance,
    replication_required_file_sha256,
    require_active_replication_run,
    require_clean_commit,
    sha256_file,
    write_json,
    write_processed_manifest,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the locked UCI HAPT replication data.")
    parser.add_argument("--archive", type=Path, default=Path("data/raw/hapt/uci_hapt_341.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/hapt"))
    parser.add_argument("--config", type=Path, default=Path("configs/replication.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/replication_splits.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("REPLICATION_PROTOCOL.md"))
    parser.add_argument(
        "--lock-manifest",
        type=Path,
        default=Path("provenance/replication_lock.json"),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Allow a non-official archive and mark all output as non-reportable.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = arguments()
    if args.synthetic and args.output_dir.resolve() == Path("data/processed/hapt").resolve():
        raise ValueError("Synthetic HAPT output cannot use data/processed/hapt")
    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_replication_config(config, splits)
    with args.lock_manifest.open(encoding="utf-8") as handle:
        lock = json.load(handle)
    locked_files = lock.get("file_sha256") if isinstance(lock, dict) else None
    if not isinstance(locked_files, dict):
        raise ValueError("Invalid replication lock manifest")
    if sha256_file(args.config) != str(locked_files["configs/replication.yaml"]):
        raise ValueError("Locked replication config SHA-256 mismatch")
    if sha256_file(args.protocol) != str(locked_files["REPLICATION_PROTOCOL.md"]):
        raise ValueError("Locked replication protocol SHA-256 mismatch")
    if sha256_file(args.splits) != str(locked_files["configs/replication_splits.yaml"]):
        raise ValueError("Locked replication split SHA-256 mismatch")
    protocol_commit = producing_commit(args.protocol)
    if protocol_commit != str(lock.get("protocol_producing_commit")):
        raise ValueError("Protocol-producing commit does not match the replication lock")
    data = config["data"]
    dataset = config["dataset"]
    feasibility = config["feasibility"]
    expected_subjects = sorted(int(value) for values in splits.values() for value in values)
    if expected_subjects != [int(value) for value in feasibility["eligible_subject_ids"]]:
        raise ValueError("Replication splits do not cover the eligible HAPT subjects exactly")
    archive_sha256 = sha256_file(args.archive)
    if not args.synthetic and archive_sha256 != str(dataset["archive_sha256"]):
        raise ValueError("HAPT archive does not match the locked SHA-256")
    implementation_commit = None if args.synthetic else require_clean_commit()
    if implementation_commit is not None:
        require_active_replication_run(
            ledger_path=Path("provenance/runtime/replication_endpoint_ledger.json"),
            replication_id=config["replication_id"],
            implementation_commit=implementation_commit,
            stage="prepare_hapt",
        )

    output_order = {str(name): int(index) for index, name in data["output_class_order"].items()}
    source_map = {
        int(source_id): output_order[str(value["label"])]
        for source_id, value in data["source_activity_map"].items()
    }
    subjects, numeric_counts = load_hapt_windows(
        args.archive,
        expected_subject_ids=expected_subjects,
        source_activity_to_output=source_map,
        output_class_count=len(output_order),
        source_sampling_hz=int(data["source_sampling_hz"]),
        target_sampling_hz=int(data["sampling_hz"]),
        stream_fraction=float(data["stream_fraction"]),
        window_samples=int(data["window_samples"]),
        stride_samples=int(data["stride_samples"]),
    )

    minimum_stream = int(feasibility["minimum_stream_windows_per_output_class"])
    minimum_evaluation = int(feasibility["minimum_evaluation_windows_per_output_class"])
    class_names = [str(data["output_class_order"][index]) for index in range(len(output_order))]
    window_counts: dict[str, dict[str, object]] = {}
    for subject_id in expected_subjects:
        per_output_class = {
            class_name: numeric_counts[str(subject_id)][str(label)]
            for label, class_name in enumerate(class_names)
        }
        if any(
            counts["stream_windows"] < minimum_stream
            or counts["evaluation_windows"] < minimum_evaluation
            for counts in per_output_class.values()
        ):
            raise ValueError(f"HAPT subject {subject_id} does not satisfy the locked resource gate")
        window_counts[str(subject_id)] = {"per_output_class": per_output_class}

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-staging-", dir=args.output_dir.parent)
    )
    try:
        for subject_id, windows in subjects.items():
            save_subject(staging / f"subject_{subject_id}.npz", windows)
        normalization = compute_normalization(
            staging,
            [int(value) for value in splits["train"]],
            float(data["normalization_std_floor"]),
        )
        np.savez(staging / "normalization.npz", mean=normalization.mean, std=normalization.std)
        metadata = {
            "schema_version": 1,
            "dataset": str(dataset["short_name"]),
            "dataset_doi": str(dataset["doi"]),
            "synthetic_fixture": bool(args.synthetic),
            "reportable": not args.synthetic,
            "archive_sha256": archive_sha256,
            "included_subjects": expected_subjects,
            "splits": splits,
            "window_counts": window_counts,
            "normalization": {
                "fit_subjects": splits["train"],
                "mean": normalization.mean.tolist(),
                "std": normalization.std.tolist(),
            },
            "configuration_sha256": {
                str(args.config): sha256_file(args.config),
                str(args.splits): sha256_file(args.splits),
                "REPLICATION_PROTOCOL.md": sha256_file("REPLICATION_PROTOCOL.md"),
                str(feasibility["manifest"]): sha256_file(feasibility["manifest"]),
            },
            "configuration": data,
            "provenance": {
                "protocol_producing_commit": protocol_commit,
                "implementation_commit": implementation_commit,
                "environment": environment_manifest(
                    [args.config, args.splits, args.protocol, args.lock_manifest]
                ),
            },
        }
        write_dataset_metadata(staging / "metadata.json", metadata)
        write_processed_manifest(staging)
        processed_identity = processed_data_identity(staging)
        required_files = replication_required_file_sha256(
            protocol=args.protocol,
            config=args.config,
            splits=args.splits,
            feasibility=Path(str(feasibility["manifest"])),
            raw_archive_sha256=archive_sha256,
        )
        provenance = replication_provenance(
            protocol_producing_commit=protocol_commit,
            implementation_commit=implementation_commit,
            processed_data_identity=processed_identity,
            required_file_sha256=required_files,
            config_paths=[args.config, args.splits, args.protocol, args.lock_manifest],
        )
        write_json(
            staging / "prepare_manifest.json",
            build_stage_manifest(
                stage="prepare_hapt",
                root=staging,
                files=[staging / "metadata.json", staging / "processed_manifest.json"],
                replication_id=config["replication_id"],
                synthetic_fixture=args.synthetic,
                provenance=provenance,
            ),
        )
        replace_directory_atomically(staging, args.output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    print(
        json.dumps(
            {
                "prepared_subjects": len(subjects),
                "synthetic_fixture": bool(args.synthetic),
                "output": str(args.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
