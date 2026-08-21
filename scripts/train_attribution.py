#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fl_drift_poisoning.artifact_paths import resolve_artifact_path
from fl_drift_poisoning.attribution import RobustFeatureScaler, SumToZeroSoftmax
from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.experiment import AttributionBundle, run_federated
from fl_drift_poisoning.io import load_normalization
from fl_drift_poisoning.reproducibility import (
    derive_seed,
    environment_manifest,
    processed_data_identity,
    replace_directory_atomically,
    sha256_file,
    write_json,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate unfiltered traces and fit attribution models."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--smoke", action="store_true", help="Use one seed and one attack scale.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow smoke mode to write to the reserved full-experiment output path.",
    )
    args = parser.parse_args(argv)
    args.output_dir = resolve_artifact_path(
        args.output_dir,
        Path("artifacts/training"),
        Path("artifacts/smoke/training"),
        smoke=args.smoke,
        force=args.force,
    )
    return args


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    training_config = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training_config)
    processed_identity = processed_data_identity(args.processed_dir)
    normalization = load_normalization(args.processed_dir)
    master_seed = int(config["master_seed"])
    event = config["event"]
    attribution = config["attribution"]
    replicates = 1 if args.smoke else int(config["replicates"]["training"])
    scales = event["attack_scales"][:1] if args.smoke else event["attack_scales"]

    seed_namespace = "smoke_training" if args.smoke else "training"
    run_specs = [
        (replicate, scale, derive_seed(master_seed, seed_namespace, replicate, scale))
        for replicate in range(replicates)
        for scale in scales
    ]

    def collect(epsilon_cosine: float | None):
        collected = []
        manifests = []
        for replicate, scale, seed in run_specs:
            result = run_federated(
                config=config,
                training_config=training_config,
                processed_dir=args.processed_dir,
                subject_ids=[int(value) for value in splits["train"]],
                normalization=normalization,
                run_seed=seed,
                attack_family=str(event["training_attack"]),
                attack_scale=float(scale),
                bundle=None,
                aggregation_policy="fedavg",
                epsilon_cosine_override=epsilon_cosine,
            )
            collected.extend(result.records)
            manifests.append(
                {"replicate": replicate, "scale": scale, "seed": seed, "roles": result.roles}
            )
        return collected, manifests

    # A pilot pass estimates epsilon_n. The reportable pass is then restarted with
    # epsilon_c = 1e-6 epsilon_n, avoiding a feature definition that depends on a
    # value learned after the same feature trajectory was produced.
    pilot_records, _ = collect(None)
    pilot_scaler = RobustFeatureScaler.fit(
        pilot_records,
        epsilon_norm_floor=float(attribution["epsilon_norm_floor"]),
        epsilon_scale=float(attribution["epsilon_scale"]),
        clip=float(attribution["clip"]),
        minimum_temporal_values=int(attribution["minimum_temporal_training_values"]),
    )
    expected_epsilon_cosine = pilot_scaler.epsilon_norm * float(
        attribution["epsilon_cosine_factor"]
    )
    records, run_manifest = collect(expected_epsilon_cosine)

    scaler = RobustFeatureScaler.fit(
        records,
        epsilon_norm_floor=float(attribution["epsilon_norm_floor"]),
        epsilon_scale=float(attribution["epsilon_scale"]),
        clip=float(attribution["clip"]),
        minimum_temporal_values=int(attribution["minimum_temporal_training_values"]),
    )
    if not np.isclose(scaler.epsilon_norm, pilot_scaler.epsilon_norm, rtol=1e-12, atol=0.0):
        raise RuntimeError("The restarted unfiltered training trajectory was not reproducible")
    x = scaler.transform(records)
    y = np.asarray([record.oracle_label for record in records], dtype=np.int64)
    candidates = []
    for regularization in attribution["lambdas"]:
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
                "smoke_run": args.smoke,
                "processed_data": processed_identity,
                "entrypoint_sha256": sha256_file(Path(__file__)),
                "candidates": candidates,
                "runs": run_manifest,
                "class_counts": {str(label): int(np.sum(y == label)) for label in (0, 1, 2)},
                "scaler": scaler.to_dict(),
                "environment": environment_manifest(
                    [args.config, args.training_config, args.splits]
                ),
            },
        )
        with (staging / "raw_feature_records.jsonl").open("x", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        replace_directory_atomically(staging, args.output_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(json.dumps({"records": len(records), "candidates": len(candidates)}))


if __name__ == "__main__":
    main()
