#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fl_drift_poisoning.artifact_paths import resolve_artifact_path
from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.experiment import run_federated
from fl_drift_poisoning.io import load_bundle, load_normalization
from fl_drift_poisoning.metrics import summarize_runs
from fl_drift_poisoning.reproducibility import (
    derive_seed,
    environment_manifest,
    sha256_file,
    verify_processed_identity,
    write_json,
)


def metric_values(rows: list[dict[str, object]]) -> list[dict[str, float]]:
    metadata = {"scale", "replicate", "seed"}
    return [
        {key: float(value) for key, value in row.items() if key not in metadata} for row in rows
    ]


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the untouched cross-family test protocol.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--smoke", action="store_true", help="Run one seed and attack scale.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow smoke mode to write to the reserved full-experiment output path.",
    )
    args = parser.parse_args(argv)
    if args.bundle is None:
        args.bundle = Path(
            "artifacts/smoke/selected_bundle.json"
            if args.smoke
            else "artifacts/selected_bundle.json"
        )
    args.output = resolve_artifact_path(
        args.output,
        Path("artifacts/test_results.json"),
        Path("artifacts/smoke/test_results.json"),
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
    bundle, provenance = load_bundle(args.bundle)
    if provenance.get("smoke_run") and not args.smoke:
        raise ValueError("A smoke-selected model cannot produce reportable test results")
    processed_identity = verify_processed_identity(
        args.processed_dir, provenance.get("processed_data")
    )
    normalization = load_normalization(args.processed_dir)
    scales = (
        config["event"]["attack_scales"][:1] if args.smoke else config["event"]["attack_scales"]
    )
    replicates = 1 if args.smoke else int(config["replicates"]["test"])
    master_seed = int(config["master_seed"])
    run_rows = []
    baseline_rows = {"fedavg": [], "coordinate_median": []}
    for scale in scales:
        for replicate in range(replicates):
            seed_namespace = "smoke_test" if args.smoke else "test"
            seed = derive_seed(master_seed, seed_namespace, replicate, scale)
            result = run_federated(
                config=config,
                training_config=training_config,
                processed_dir=args.processed_dir,
                subject_ids=[int(value) for value in splits["test"]],
                normalization=normalization,
                run_seed=seed,
                attack_family=str(config["event"]["held_out_attack"]),
                attack_scale=float(scale),
                bundle=bundle,
            )
            run_rows.append(
                {"scale": float(scale), "replicate": replicate, "seed": seed, **result.metrics}
            )
            for policy in baseline_rows:
                baseline = run_federated(
                    config=config,
                    training_config=training_config,
                    processed_dir=args.processed_dir,
                    subject_ids=[int(value) for value in splits["test"]],
                    normalization=normalization,
                    run_seed=seed,
                    attack_family=str(config["event"]["held_out_attack"]),
                    attack_scale=float(scale),
                    bundle=None,
                    aggregation_policy=policy,
                )
                baseline_rows[policy].append(
                    {
                        "scale": float(scale),
                        "replicate": replicate,
                        "seed": seed,
                        **baseline.metrics,
                    }
                )
    write_json(
        args.output,
        {
            "smoke_run": args.smoke,
            "attack_family": config["event"]["held_out_attack"],
            "processed_data": processed_identity,
            "run_level": run_rows,
            "summary": summarize_runs(
                metric_values(run_rows), float(config["reporting"]["confidence_level"])
            ),
            "baselines": {
                policy: {
                    "run_level": rows,
                    "summary": summarize_runs(
                        metric_values(rows), float(config["reporting"]["confidence_level"])
                    ),
                }
                for policy, rows in baseline_rows.items()
            },
            "input_sha256": {
                "selected_bundle": sha256_file(args.bundle),
                "processed_metadata": sha256_file(args.processed_dir / "metadata.json"),
                "processed_manifest": sha256_file(args.processed_dir / "processed_manifest.json"),
                "test_entrypoint": sha256_file(Path(__file__)),
            },
            "environment": environment_manifest([args.config, args.training_config, args.splits]),
        },
    )
    print(json.dumps({"test_runs": len(run_rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
