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

from fl_drift_poisoning.attribution import RobustFeatureScaler, threshold_predictions
from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.metrics import attribution_metrics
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
        description="Select HAPT logistic/CatBoost parameters on shared validation traces."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/hapt"))
    parser.add_argument("--candidates", type=Path, required=True)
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


def _load_json(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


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
    from fl_drift_poisoning.experiment import AttributionBundle, run_federated
    from fl_drift_poisoning.io import load_normalization, save_bundle
    from fl_drift_poisoning.validation import select_validation_bundle

    args = arguments()
    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_replication_config(config, splits)
    lock = _load_json(args.lock_manifest)
    locked_files = lock.get("file_sha256")
    if lock.get("schema_version") != 1 or not isinstance(locked_files, dict):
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
        training_path, frozen["training_config"]["sha256"], "training config"
    )
    verified_sha256["experiment_config"] = _verify_hash(
        experiment_path,
        frozen["v03_experiment_config"]["sha256"],
        "v0.3 experiment config",
    )

    output_root = Path(str(config["output_root"])).resolve()
    if args.synthetic and args.output_dir.resolve().is_relative_to(output_root):
        raise ValueError(f"Synthetic selection output cannot use {config['output_root']}")
    if not args.synthetic and not args.output_dir.resolve().is_relative_to(output_root):
        raise ValueError(f"Reportable selection output must use {config['output_root']}")

    metadata = _load_json(args.processed_dir / "metadata.json")
    if metadata.get("dataset") != "UCI_HAPT":
        raise ValueError("Replication validation requires prepared UCI HAPT data")
    candidates_artifact = _load_json(args.candidates)
    if candidates_artifact.get("replication_id") != config["replication_id"]:
        raise ValueError("Candidate pool belongs to another replication")
    if candidates_artifact.get("synthetic_fixture") is not args.synthetic:
        raise ValueError("Candidate-pool synthetic status does not match selection mode")
    if candidates_artifact.get("reportable") is not (not args.synthetic):
        raise ValueError("Candidate-pool reportable status does not match selection mode")
    if metadata.get("synthetic_fixture") is not args.synthetic:
        raise ValueError("Processed-data synthetic status does not match selection mode")
    if metadata.get("reportable") is not (not args.synthetic):
        raise ValueError("Processed-data reportable status does not match selection mode")

    processed_identity = processed_data_identity(args.processed_dir)
    if candidates_artifact.get("processed_data") != processed_identity:
        raise ValueError("Candidate pool does not match the processed HAPT dataset")
    protocol_commit = producing_commit(args.protocol)
    if protocol_commit != str(lock.get("protocol_producing_commit")):
        raise RuntimeError("Protocol-producing commit does not match the replication lock")
    candidate_provenance = candidates_artifact.get("provenance")
    if not isinstance(candidate_provenance, dict):
        raise ValueError("Candidate pool has no provenance")
    if candidate_provenance.get("protocol_producing_commit") != protocol_commit:
        raise ValueError("Candidate pool uses a different protocol-producing commit")
    if args.synthetic:
        implementation_commit = None
    else:
        implementation_commit = require_clean_commit()
        require_active_replication_run(
            ledger_path=Path("provenance/runtime/replication_endpoint_ledger.json"),
            replication_id=config["replication_id"],
            implementation_commit=implementation_commit,
            stage="select_replication_parameters",
        )
        if candidate_provenance.get("implementation_commit") != implementation_commit:
            raise ValueError("Candidate pool uses a different implementation commit")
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
    candidate_manifest_path = args.candidates.with_name(f"{args.candidates.stem}_manifest.json")
    candidate_manifest = verify_stage_manifest(
        candidate_manifest_path,
        root=args.candidates.parent,
        expected_stage="train_attribution_candidates",
        expected_replication_id=config["replication_id"],
        synthetic_fixture=args.synthetic,
        required_files={args.candidates.name},
    )
    verify_replication_provenance(candidate_manifest["provenance"], provenance)
    verify_replication_provenance(candidate_provenance, provenance)

    candidate_sets = candidates_artifact.get("candidate_sets")
    shared_scaler_value = candidates_artifact.get("shared_scaler")
    if not isinstance(candidate_sets, dict) or not isinstance(shared_scaler_value, dict):
        raise ValueError("Candidate pool has no model families or shared scaler")
    expected_families = ("logistic_regression", "catboost")
    if set(candidate_sets) != set(expected_families):
        raise ValueError("Candidate pool must contain logistic regression and CatBoost")
    shared_scaler = RobustFeatureScaler.from_dict(shared_scaler_value)
    bundles_by_family: dict[str, list[AttributionBundle]] = {}
    values_by_family: dict[str, list[dict[str, object]]] = {}
    for family in expected_families:
        values = candidate_sets[family]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Candidate pool has no {family} candidates")
        if args.synthetic:
            values = values[:1]
        typed_values = []
        bundles = []
        for value in values:
            if not isinstance(value, dict) or value.get("scaler") != shared_scaler_value:
                raise ValueError("Every candidate must use the shared training scaler")
            bundle = AttributionBundle.from_dict(value)
            if bundle.model.model_family != family:
                raise ValueError(f"Unexpected model family in {family} candidate set")
            typed_values.append(value)
            bundles.append(bundle)
        values_by_family[family] = typed_values
        bundles_by_family[family] = bundles
    if not args.synthetic:
        if len(values_by_family["logistic_regression"]) != 4:
            raise ValueError("Reportable selection requires four logistic candidates")
        if len(values_by_family["catboost"]) != 4:
            raise ValueError("Reportable selection requires four CatBoost candidates")

    expected_logistic = [float(value) for value in config["models"]["logistic_l2"]]
    if args.synthetic:
        expected_logistic = expected_logistic[:1]
    actual_logistic = [
        float(bundle.model.selection_parameters()["lambda"])
        for bundle in bundles_by_family["logistic_regression"]
    ]
    if actual_logistic != expected_logistic:
        raise ValueError("Candidate pool does not match the locked logistic grid")
    catboost_config = config["models"]["catboost"]
    catboost_fixed = {
        "loss_function": catboost_config["loss_function"],
        "iterations": int(catboost_config["iterations"]),
        "learning_rate": float(catboost_config["learning_rate"]),
        "random_seed": int(catboost_config["random_seed"]),
        "task_type": catboost_config["task_type"],
        "thread_count": int(catboost_config["thread_count"]),
        "allow_writing_files": bool(catboost_config["allow_writing_files"]),
        "verbose": bool(catboost_config["verbose"]),
        "use_best_model": bool(catboost_config["use_best_model"]),
    }
    expected_catboost = [
        {**catboost_fixed, "depth": int(depth), "l2_leaf_reg": float(l2)}
        for depth in catboost_config["depths"]
        for l2 in catboost_config["l2_leaf_regs"]
    ]
    if args.synthetic:
        expected_catboost = expected_catboost[:1]
    actual_catboost = [value["model"]["parameters"] for value in values_by_family["catboost"]]
    if actual_catboost != expected_catboost:
        raise ValueError("Candidate pool does not match the complete locked CatBoost contract")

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

    event = runtime_config["event"]
    fed = runtime_config["federated"]
    attribution = runtime_config["attribution"]
    scales = [float(value) for value in event["attack_scales"]]
    thresholds = [float(value) for value in config["models"]["thresholds"]]
    replicates = int(config["replicates"]["validation"])
    if args.synthetic:
        scales = scales[:1]
        thresholds = thresholds[:2]
        replicates = 1
    normalization = load_normalization(args.processed_dir)
    validation_subjects = [int(value) for value in splits["validation"]]
    randomness = config["randomness"]
    namespace = str(randomness["namespaces"]["validation"])
    master_seed = int(randomness["master_seed"])
    traces = []
    for scale in scales:
        for replicate in range(replicates):
            seed = derive_seed(master_seed, namespace, replicate, scale)
            result = run_federated(
                config=runtime_config,
                training_config=training_config,
                processed_dir=args.processed_dir,
                subject_ids=validation_subjects,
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
    grids_by_family: dict[str, list[dict[str, object]]] = {}
    for family in expected_families:
        results: list[dict[str, object]] = []
        for candidate_index, bundle in enumerate(bundles_by_family[family]):
            for trace in traces:
                records = trace["records"]
                probabilities = bundle.model.predict_proba(bundle.scaler.transform(records))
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
                            "seed_namespace": namespace,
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
        selected, grid = select_validation_bundle(results, values_by_family[family])
        selected_by_family[family] = selected
        results_by_family[family] = results
        grids_by_family[family] = grid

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
            **provenance,
            "synthetic_fixture": args.synthetic,
            "reportable": not args.synthetic,
            "replication_id": config["replication_id"],
            "selection_arm": "fixed_fedavg_trace_attribution",
            "selection_rule": config["models"]["validation"],
            "validation_trace_sha256": trace_sha256,
            "processed_data": processed_identity,
            "candidate_pool_sha256": sha256_file(args.candidates),
        }
        for family, bundle in selected_by_family.items():
            save_bundle(
                staging / f"selected_{family}_bundle.json",
                bundle,
                {
                    **common_provenance,
                    "model_family": family,
                    "validation_results": grids_by_family[family],
                },
            )
        write_json(
            staging / "validation_results.json",
            {
                "schema_version": 1,
                "replication_id": config["replication_id"],
                "synthetic_fixture": args.synthetic,
                "reportable": not args.synthetic,
                "selection_arm": "fixed_fedavg_trace_attribution",
                "trace_sha256": trace_sha256,
                "trace_runs": len(traces),
                "thresholds": thresholds,
                "validation_grids": grids_by_family,
                "run_level_results": results_by_family,
                "processed_data": processed_identity,
                "input_sha256": {
                    **verified_sha256,
                    "candidate_pool": sha256_file(args.candidates),
                },
                "provenance": provenance,
            },
        )
        write_json(
            staging / "selection_manifest.json",
            build_stage_manifest(
                stage="select_on_validation",
                root=staging,
                files=[
                    staging / "fixed_validation_traces.jsonl",
                    staging / "validation_results.json",
                    staging / "selected_logistic_regression_bundle.json",
                    staging / "selected_catboost_bundle.json",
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
                "trace_runs": len(traces),
                "families": list(expected_families),
                "reportable": not args.synthetic,
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
