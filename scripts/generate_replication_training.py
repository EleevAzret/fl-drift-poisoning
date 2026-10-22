#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fl_drift_poisoning.attribution import RobustFeatureScaler, SumToZeroSoftmax
from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    derive_seed,
    processed_data_identity,
    producing_commit,
    replace_directory_atomically,
    replication_provenance,
    replication_required_file_sha256,
    require_active_replication_run,
    require_clean_commit,
    sha256_file,
    verify_replication_provenance,
    verify_stage_manifest,
    write_json,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the locked HAPT attribution-training feature matrix."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/hapt"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/replication.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/replication_splits.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("REPLICATION_PROTOCOL.md"))
    parser.add_argument(
        "--lock-manifest",
        type=Path,
        default=Path("provenance/replication_lock.json"),
    )
    return parser.parse_args(argv)


def _verify_hash(path: Path, expected: object, name: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing locked {name}: {path}")
    digest = sha256_file(path)
    if digest != str(expected):
        raise ValueError(f"Locked {name} SHA-256 mismatch: {path}")
    return digest


def _load_metadata(processed_dir: Path) -> dict[str, object]:
    with (processed_dir / "metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict) or metadata.get("dataset") != "UCI_HAPT":
        raise ValueError("Replication training requires prepared UCI HAPT data")
    return metadata


def main() -> None:
    args = arguments()
    from fl_drift_poisoning.experiment import AttributionBundle, run_federated
    from fl_drift_poisoning.io import load_normalization

    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_replication_config(config, splits)
    with args.lock_manifest.open(encoding="utf-8") as handle:
        lock = json.load(handle)
    locked_files = lock.get("file_sha256") if isinstance(lock, dict) else None
    if not isinstance(locked_files, dict):
        raise ValueError("Invalid replication lock manifest")

    verified_sha256 = {
        "replication_config": _verify_hash(
            args.config,
            locked_files["configs/replication.yaml"],
            "replication config",
        ),
        "replication_protocol": _verify_hash(
            args.protocol,
            locked_files["REPLICATION_PROTOCOL.md"],
            "replication protocol",
        ),
        "splits": _verify_hash(
            args.splits,
            locked_files["configs/replication_splits.yaml"],
            "replication splits",
        ),
    }
    frozen = config["frozen_inheritance"]
    training_path = Path(str(frozen["training_config"]["path"]))
    experiment_path = Path(str(frozen["v03_experiment_config"]["path"]))
    verified_sha256["training_config"] = _verify_hash(
        training_path,
        frozen["training_config"]["sha256"],
        "training config",
    )
    verified_sha256["experiment_config"] = _verify_hash(
        experiment_path,
        frozen["v03_experiment_config"]["sha256"],
        "v0.3 experiment config",
    )

    output_root = Path(str(config["output_root"])).resolve()
    if args.synthetic and args.output_dir.resolve().is_relative_to(output_root):
        raise ValueError(f"Synthetic training output cannot use {config['output_root']}")
    if not args.synthetic and not args.output_dir.resolve().is_relative_to(output_root):
        raise ValueError(f"Reportable training output must use {config['output_root']}")

    metadata = _load_metadata(args.processed_dir)
    if args.synthetic:
        if metadata.get("synthetic_fixture") is not True or metadata.get("reportable") is not False:
            raise ValueError("Synthetic training requires explicitly non-reportable processed data")
        implementation_commit = None
    else:
        if metadata.get("synthetic_fixture") is not False or metadata.get("reportable") is not True:
            raise ValueError("Reportable training requires reportable processed HAPT data")
        implementation_commit = require_clean_commit()
        require_active_replication_run(
            ledger_path=Path("provenance/runtime/replication_endpoint_ledger.json"),
            replication_id=config["replication_id"],
            implementation_commit=implementation_commit,
            stage="generate_replication_training",
        )
    processed_identity = processed_data_identity(args.processed_dir)

    protocol_commit = producing_commit(args.protocol)
    if protocol_commit != str(lock.get("protocol_producing_commit")):
        raise RuntimeError("Protocol-producing commit does not match the replication lock")
    required_file_sha256 = replication_required_file_sha256(
        protocol=args.protocol,
        config=args.config,
        splits=args.splits,
        feasibility=Path(str(config["feasibility"]["manifest"])),
        raw_archive_sha256=str(metadata["archive_sha256"]),
    )
    provenance = replication_provenance(
        protocol_producing_commit=protocol_commit,
        implementation_commit=implementation_commit,
        processed_data_identity=processed_identity,
        required_file_sha256=required_file_sha256,
        config_paths=[args.config, args.splits, args.protocol, training_path, experiment_path],
    )
    prepare_manifest = verify_stage_manifest(
        args.processed_dir / "prepare_manifest.json",
        root=args.processed_dir,
        expected_stage="prepare_hapt",
        expected_replication_id=config["replication_id"],
        synthetic_fixture=args.synthetic,
        required_files={"metadata.json", "processed_manifest.json"},
    )
    verify_replication_provenance(prepare_manifest["provenance"], provenance)

    inherited_experiment = load_yaml(experiment_path)
    training_config = load_yaml(training_path)
    runtime_config = {
        "federated": deepcopy(config["federated"]),
        "event": deepcopy(config["event"]),
        "attribution": deepcopy(inherited_experiment["attribution"]),
    }
    if args.synthetic:
        runtime_config["federated"]["rounds"] = 27
        training_config = deepcopy(training_config)
        training_config["local_training"]["local_steps"] = 1

    attribution = runtime_config["attribution"]
    event = runtime_config["event"]
    randomness = config["randomness"]
    replicates = 1 if args.synthetic else int(config["replicates"]["training"])
    scales = event["attack_scales"][:1] if args.synthetic else event["attack_scales"]
    namespace = str(randomness["namespaces"]["training"])
    master_seed = int(randomness["master_seed"])
    run_specs = [
        (replicate, scale, derive_seed(master_seed, namespace, replicate, scale))
        for replicate in range(replicates)
        for scale in scales
    ]
    normalization = load_normalization(args.processed_dir)
    subject_ids = [int(value) for value in splits["train"]]

    def collect(epsilon_cosine: float | None):
        records = []
        manifests = []
        for replicate, scale, seed in run_specs:
            result = run_federated(
                config=runtime_config,
                training_config=training_config,
                processed_dir=args.processed_dir,
                subject_ids=subject_ids,
                normalization=normalization,
                run_seed=seed,
                attack_family=str(event["training_attack"]),
                attack_scale=float(scale),
                bundle=None,
                aggregation_policy="fedavg",
                epsilon_cosine_override=epsilon_cosine,
            )
            records.extend(result.records)
            manifests.append(
                {"replicate": replicate, "scale": scale, "seed": seed, "roles": result.roles}
            )
        return records, manifests

    pilot_records, _ = collect(None)
    pilot_scaler = RobustFeatureScaler.fit(
        pilot_records,
        epsilon_norm_floor=float(attribution["epsilon_norm_floor"]),
        epsilon_scale=float(attribution["epsilon_scale"]),
        clip=float(attribution["clip"]),
        minimum_temporal_values=int(attribution["minimum_temporal_training_values"]),
    )
    epsilon_cosine = pilot_scaler.epsilon_norm * float(attribution["epsilon_cosine_factor"])
    records, run_manifest = collect(epsilon_cosine)
    scaler = RobustFeatureScaler.fit(
        records,
        epsilon_norm_floor=float(attribution["epsilon_norm_floor"]),
        epsilon_scale=float(attribution["epsilon_scale"]),
        clip=float(attribution["clip"]),
        minimum_temporal_values=int(attribution["minimum_temporal_training_values"]),
    )
    if not np.isclose(scaler.epsilon_norm, pilot_scaler.epsilon_norm, rtol=1.0e-12, atol=0.0):
        raise RuntimeError("The restarted HAPT training trajectory was not reproducible")

    x = scaler.transform(records)
    y = np.asarray([record.oracle_label for record in records], dtype=np.int64)
    regularizations = config["models"]["logistic_l2"]
    if args.synthetic:
        regularizations = regularizations[:1]
    candidates = []
    for regularization in regularizations:
        model = SumToZeroSoftmax(
            float(regularization),
            float(attribution["optimizer_function_tolerance"]),
            float(attribution["optimizer_gradient_tolerance"]),
            int(attribution["optimizer_max_iterations"]),
        ).fit(x, y)
        candidates.append(AttributionBundle(scaler, model, tau_attack=0.5, tau_drift=0.5).to_dict())

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-staging-", dir=args.output_dir.parent)
    )
    try:
        np.savez_compressed(
            staging / "training_features.npz",
            x=x,
            y=y,
            client_id=np.asarray([record.client_id for record in records]),
            round_index=np.asarray([record.round_index for record in records]),
        )
        write_json(
            staging / "candidates.json",
            {
                "schema_version": 1,
                "replication_id": config["replication_id"],
                "smoke_run": args.synthetic,
                "synthetic_fixture": args.synthetic,
                "reportable": not args.synthetic,
                "processed_data": processed_identity,
                "entrypoint_sha256": sha256_file(Path(__file__)),
                "candidates": candidates,
                "runs": run_manifest,
                "class_counts": {str(label): int(np.sum(y == label)) for label in (0, 1, 2)},
                "scaler": scaler.to_dict(),
                "execution_profile": {
                    "rounds": int(runtime_config["federated"]["rounds"]),
                    "local_steps": int(training_config["local_training"]["local_steps"]),
                    "replicates": replicates,
                    "attack_scales": scales,
                },
                "inputs_sha256": verified_sha256,
                "provenance": provenance,
            },
        )
        with (staging / "raw_feature_records.jsonl").open("x", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        write_json(
            staging / "training_manifest.json",
            build_stage_manifest(
                stage="generate_training_features",
                root=staging,
                files=[
                    staging / "training_features.npz",
                    staging / "candidates.json",
                    staging / "raw_feature_records.jsonl",
                ],
                replication_id=config["replication_id"],
                synthetic_fixture=args.synthetic,
                provenance=provenance,
            ),
        )
        replace_directory_atomically(staging, args.output_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    print(
        json.dumps(
            {
                "records": len(records),
                "logistic_candidates": len(candidates),
                "reportable": not args.synthetic,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
