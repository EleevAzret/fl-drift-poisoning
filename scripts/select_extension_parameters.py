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

from fl_drift_poisoning.artifact_paths import require_within_root, resolve_artifact_path
from fl_drift_poisoning.attribution import threshold_predictions
from fl_drift_poisoning.config import (
    load_yaml,
    validate_config,
    validate_extension_config,
)
from fl_drift_poisoning.experiment import AttributionBundle, run_federated
from fl_drift_poisoning.io import load_json, load_normalization, save_bundle
from fl_drift_poisoning.metrics import attribution_metrics
from fl_drift_poisoning.reproducibility import (
    derive_seed,
    environment_manifest,
    processed_data_identity,
    replace_directory_atomically,
    require_clean_commit,
    sha256_file,
    write_json,
)
from fl_drift_poisoning.validation import select_validation_bundle


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select logistic and CatBoost parameters on shared fixed FedAvg traces."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--logistic-candidates", type=Path)
    parser.add_argument("--catboost-candidates", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--extension-config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--smoke", action="store_true", help="Use one run and one grid point.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow smoke mode to write to the reserved full-experiment output directory.",
    )
    args = parser.parse_args(argv)
    args.logistic_candidates = args.logistic_candidates or Path(
        "artifacts/training/candidates.json"
    )
    args.catboost_candidates = args.catboost_candidates or Path(
        "artifacts/smoke/v0.3/training/catboost_candidates.json"
        if args.smoke
        else "artifacts/v0.3/training/catboost_candidates.json"
    )
    args.output_dir = resolve_artifact_path(
        args.output_dir,
        Path("artifacts/v0.3/selection"),
        Path("artifacts/smoke/v0.3/selection"),
        smoke=args.smoke,
        force=args.force,
    )
    require_within_root(
        args.output_dir, Path("artifacts/smoke/v0.3" if args.smoke else "artifacts/v0.3")
    )
    return args


def _metrics_from_probabilities(
    probabilities: np.ndarray,
    records: list[object],
    drift_clients: tuple[int, ...],
    tau_attack: float,
    tau_drift: float,
    drift_label_participations: int,
    total_rounds: int,
) -> dict[str, float]:
    predictions = threshold_predictions(probabilities, tau_attack, tau_drift)
    oracle = np.asarray([record.oracle_label for record in records])
    client_ids = np.asarray([record.client_id for record in records])
    accepted_by_round = {round_index: 0 for round_index in range(1, total_rounds + 1)}
    for record, predicted in zip(records, predictions, strict=True):
        if predicted != 2:
            accepted_by_round[record.round_index] += 1
    abstained_rounds = sum(value == 0 for value in accepted_by_round.values())
    return attribution_metrics(
        oracle,
        predictions,
        client_ids,
        drift_clients,
        drift_label_participations,
        abstained_rounds,
        total_rounds,
    )


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    extension = load_yaml(args.extension_config)
    training_config = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training_config)
    validate_extension_config(extension, config, splits)
    if not args.smoke:
        require_clean_commit()
    sources = extension["source_artifacts"]
    if sha256_file(args.logistic_candidates) != str(sources["training_candidates"]["sha256"]):
        raise ValueError("Logistic candidates do not match the frozen 0.2.0 artifact")
    logistic_artifact = load_json(args.logistic_candidates)
    catboost_artifact = load_json(args.catboost_candidates)
    if bool(catboost_artifact.get("smoke_run")) != args.smoke:
        raise ValueError("CatBoost candidate smoke status does not match selection mode")
    if catboost_artifact.get("extension_config_sha256") != sha256_file(args.extension_config):
        raise ValueError("CatBoost candidates do not match the locked extension config")
    processed_identity = processed_data_identity(args.processed_dir)
    if catboost_artifact.get("processed_data") != processed_identity:
        raise ValueError("CatBoost candidates do not match the processed dataset")
    current_environment = environment_manifest(
        [args.config, args.extension_config, args.training_config, args.splits]
    )
    candidate_environment = catboost_artifact.get("environment")
    if not isinstance(candidate_environment, dict):
        raise ValueError("CatBoost candidates have no environment provenance")
    for key in ("git_commit", "source_tree_sha256"):
        if candidate_environment.get(key) != current_environment.get(key):
            raise ValueError(f"CatBoost candidates have a different {key}")

    candidate_sets = {
        "logistic_regression": list(logistic_artifact["candidates"]),
        "catboost": list(catboost_artifact["candidates"]),
    }
    if args.smoke:
        candidate_sets = {name: values[:1] for name, values in candidate_sets.items()}
    scalers = {
        json.dumps(AttributionBundle.from_dict(value).scaler.to_dict(), sort_keys=True)
        for values in candidate_sets.values()
        for value in values
    }
    if len(scalers) != 1:
        raise ValueError("All extension candidates must share one frozen feature scaler")
    shared_scaler = AttributionBundle.from_dict(candidate_sets["logistic_regression"][0]).scaler

    normalization = load_normalization(args.processed_dir)
    event = config["event"]
    fed = config["federated"]
    attribution = config["attribution"]
    scales = [float(value) for value in event["attack_scales"]]
    thresholds = [float(value) for value in attribution["thresholds"]]
    replicates = int(config["replicates"]["validation"])
    if args.smoke:
        scales = scales[:1]
        thresholds = thresholds[:1]
        replicates = 1
    traces = []
    for scale in scales:
        for replicate in range(replicates):
            namespace = "smoke_extension_validation" if args.smoke else "validation"
            seed = derive_seed(int(config["master_seed"]), namespace, replicate, scale)
            result = run_federated(
                config=config,
                training_config=training_config,
                processed_dir=args.processed_dir,
                subject_ids=[int(value) for value in splits["validation"]],
                normalization=normalization,
                run_seed=seed,
                attack_family=str(event["training_attack"]),
                attack_scale=scale,
                bundle=None,
                aggregation_policy="fedavg",
                epsilon_cosine_override=shared_scaler.epsilon_norm
                * float(attribution["epsilon_cosine_factor"]),
            )
            traces.append(
                {
                    "scale": scale,
                    "replicate": replicate,
                    "seed": seed,
                    "roles": result.roles,
                    "records": result.records,
                }
            )

    results_by_family: dict[str, list[dict[str, object]]] = {}
    selected_by_family: dict[str, AttributionBundle] = {}
    grid_by_family: dict[str, list[dict[str, object]]] = {}
    for family, candidate_values in candidate_sets.items():
        results: list[dict[str, object]] = []
        for candidate_index, value in enumerate(candidate_values):
            base = AttributionBundle.from_dict(value)
            if base.model.model_family != family:
                raise ValueError(f"Unexpected model family in {family} candidate set")
            for trace in traces:
                records = trace["records"]
                probabilities = base.model.predict_proba(base.scaler.transform(records))
                drift_clients = tuple(int(value) for value in trace["roles"]["drift"])
                for tau_attack in thresholds:
                    for tau_drift in thresholds:
                        metrics = _metrics_from_probabilities(
                            probabilities,
                            records,
                            drift_clients,
                            tau_attack,
                            tau_drift,
                            int(event["drift_label_participations"]),
                            int(fed["rounds"]),
                        )
                        task = {
                            "candidate_index": candidate_index,
                            "tau_attack": tau_attack,
                            "tau_drift": tau_drift,
                            "attack_scale": trace["scale"],
                            "replicate": trace["replicate"],
                            "seed_namespace": "fixed_fedavg_trace_validation",
                        }
                        results.append(
                            {
                                "task_id": (
                                    f"{family}-c{candidate_index}-a{tau_attack:.2f}"
                                    f"-d{tau_drift:.2f}-s{trace['scale']:.2f}"
                                    f"-r{trace['replicate']}"
                                ),
                                "task": task,
                                "seed": trace["seed"],
                                "metrics": metrics,
                            }
                        )
        selected, grid = select_validation_bundle(results, candidate_values)
        selected_by_family[family] = selected
        results_by_family[family] = results
        grid_by_family[family] = grid

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-staging-", dir=args.output_dir.parent)
    )
    try:
        trace_path = staging / "fixed_validation_traces.jsonl"
        with trace_path.open("x", encoding="utf-8") as handle:
            for trace in traces:
                header = {key: value for key, value in trace.items() if key != "records"}
                handle.write(json.dumps({"type": "trace", **header}, sort_keys=True) + "\n")
                for record in trace["records"]:
                    handle.write(
                        json.dumps({"type": "record", **asdict(record)}, sort_keys=True) + "\n"
                    )
            handle.flush()
            os.fsync(handle.fileno())
        trace_sha256 = sha256_file(trace_path)
        common_provenance = {
            "smoke_run": args.smoke,
            "extension_id": extension["extension_id"],
            "selection_arm": "fixed_fedavg_trace_attribution",
            "selection_rule": "max macro-F1; min poisoning acceptance; min drift rejection",
            "validation_trace_sha256": trace_sha256,
            "extension_config_sha256": sha256_file(args.extension_config),
            "processed_data": processed_identity,
            "source_sha256": {
                "logistic_candidates": sha256_file(args.logistic_candidates),
                "catboost_candidates": sha256_file(args.catboost_candidates),
            },
            "environment": current_environment,
        }
        for family, bundle in selected_by_family.items():
            save_bundle(
                staging / f"selected_{family}_bundle.json",
                bundle,
                {
                    **common_provenance,
                    "model_family": family,
                    "validation_results": grid_by_family[family],
                },
            )
        write_json(
            staging / "validation_results.json",
            {
                "schema_version": 1,
                "extension_id": extension["extension_id"],
                "smoke_run": args.smoke,
                "selection_arm": "fixed_fedavg_trace_attribution",
                "trace_sha256": trace_sha256,
                "trace_runs": len(traces),
                "validation_grids": grid_by_family,
                "run_level_results": results_by_family,
                "processed_data": processed_identity,
                "input_sha256": common_provenance["source_sha256"],
                "environment": common_provenance["environment"],
            },
        )
        replace_directory_atomically(staging, args.output_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(
        json.dumps(
            {
                "trace_runs": len(traces),
                "families": list(selected_by_family),
                "output_dir": str(args.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
