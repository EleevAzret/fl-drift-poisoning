#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    derive_seed,
    processed_data_identity,
    producing_commit,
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
        description="Run the paired HAPT Test-ID/Test-IS fixed-trace and closed-loop arms."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/hapt"))
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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


def _load_json(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _verify_hash(path: Path, expected: object, name: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing locked {name}: {path}")
    digest = sha256_file(path)
    if digest != str(expected):
        raise ValueError(f"Locked {name} SHA-256 mismatch: {path}")
    return digest


def main() -> None:
    from fl_drift_poisoning.experiment import evaluate_attribution_records, run_federated
    from fl_drift_poisoning.io import load_bundle, load_normalization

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
    verified_sha256["extension_protocol"] = _verify_hash(
        Path(str(frozen["extension_protocol"]["path"])),
        frozen["extension_protocol"]["sha256"],
        "extension protocol",
    )

    output_root = Path(str(config["output_root"])).resolve()
    if args.synthetic and args.output.resolve().is_relative_to(output_root):
        raise ValueError(f"Synthetic test output cannot use {config['output_root']}")
    if not args.synthetic and not args.output.resolve().is_relative_to(output_root):
        raise ValueError(f"Reportable test output must use {config['output_root']}")

    metadata = _load_json(args.processed_dir / "metadata.json")
    if metadata.get("dataset") != "UCI_HAPT":
        raise ValueError("Replication test requires prepared UCI HAPT data")
    if metadata.get("synthetic_fixture") is not args.synthetic:
        raise ValueError("Processed-data synthetic status does not match test mode")
    if metadata.get("reportable") is not (not args.synthetic):
        raise ValueError("Processed-data reportable status does not match test mode")
    processed_identity = processed_data_identity(args.processed_dir)

    bundle_paths = {
        "logistic_regression": args.selection_dir / "selected_logistic_regression_bundle.json",
        "catboost": args.selection_dir / "selected_catboost_bundle.json",
    }
    bundles = {}
    provenances = {}
    for family, path in bundle_paths.items():
        bundle, provenance = load_bundle(path)
        if bundle.model.model_family != family:
            raise ValueError(f"Selected {family} bundle has the wrong model family")
        if provenance.get("synthetic_fixture") is not args.synthetic:
            raise ValueError("Selected-bundle synthetic status does not match test mode")
        if provenance.get("reportable") is not (not args.synthetic):
            raise ValueError("Selected-bundle reportable status does not match test mode")
        if provenance.get("replication_id") != config["replication_id"]:
            raise ValueError("Selected bundle belongs to another replication")
        if provenance.get("selection_arm") != "fixed_fedavg_trace_attribution":
            raise ValueError("Selected bundle was not produced by fixed-trace validation")
        if provenance.get("processed_data") != processed_identity:
            raise ValueError("Selected bundle does not match the processed HAPT dataset")
        bundles[family] = bundle
        provenances[family] = provenance
    if bundles["logistic_regression"].scaler.to_dict() != bundles["catboost"].scaler.to_dict():
        raise ValueError("Selected bundles do not share the training-fitted scaler")
    trace_hashes = {
        provenance.get("validation_trace_sha256") for provenance in provenances.values()
    }
    if len(trace_hashes) != 1 or None in trace_hashes:
        raise ValueError("Selected bundles do not share one validation trace")

    thresholds = [float(value) for value in config["models"]["thresholds"]]
    logistic = bundles["logistic_regression"]
    catboost = bundles["catboost"]
    if float(logistic.model.selection_parameters()["lambda"]) not in [
        float(value) for value in config["models"]["logistic_l2"]
    ]:
        raise ValueError("Selected logistic model is outside the locked grid")
    catboost_parameters = dict(catboost.model.parameters)
    catboost_config = config["models"]["catboost"]
    allowed_catboost = [
        {
            "loss_function": catboost_config["loss_function"],
            "iterations": int(catboost_config["iterations"]),
            "learning_rate": float(catboost_config["learning_rate"]),
            "random_seed": int(catboost_config["random_seed"]),
            "task_type": catboost_config["task_type"],
            "thread_count": int(catboost_config["thread_count"]),
            "allow_writing_files": bool(catboost_config["allow_writing_files"]),
            "verbose": bool(catboost_config["verbose"]),
            "use_best_model": bool(catboost_config["use_best_model"]),
            "depth": int(depth),
            "l2_leaf_reg": float(l2),
        }
        for depth in catboost_config["depths"]
        for l2 in catboost_config["l2_leaf_regs"]
    ]
    if catboost_parameters not in allowed_catboost:
        raise ValueError("Selected CatBoost model violates the complete locked contract")
    for bundle in bundles.values():
        if bundle.tau_attack not in thresholds or bundle.tau_drift not in thresholds:
            raise ValueError("Selected attribution threshold is outside the locked grid")

    protocol_commit = producing_commit(args.protocol)
    if protocol_commit != str(lock.get("protocol_producing_commit")):
        raise RuntimeError("Protocol-producing commit does not match the replication lock")
    for provenance in provenances.values():
        if provenance.get("protocol_producing_commit") != protocol_commit:
            raise ValueError("Selected bundle uses a different protocol-producing commit")
    if args.synthetic:
        implementation_commit = None
    else:
        implementation_commit = require_clean_commit()
        require_active_replication_run(
            ledger_path=Path("provenance/runtime/replication_endpoint_ledger.json"),
            replication_id=config["replication_id"],
            implementation_commit=implementation_commit,
            stage="run_replication_tests",
        )
        for provenance in provenances.values():
            if provenance.get("implementation_commit") != implementation_commit:
                raise ValueError("Selected bundle uses a different implementation commit")

    required_file_sha256 = replication_required_file_sha256(
        protocol=args.protocol,
        config=args.config,
        splits=args.splits,
        feasibility=Path(str(config["feasibility"]["manifest"])),
        raw_archive_sha256=str(metadata["archive_sha256"]),
    )
    current_provenance = replication_provenance(
        protocol_producing_commit=protocol_commit,
        implementation_commit=implementation_commit,
        processed_data_identity=processed_identity,
        required_file_sha256=required_file_sha256,
        config_paths=[args.config, args.splits, args.protocol, training_path, experiment_path],
    )
    selection_manifest = verify_stage_manifest(
        args.selection_dir / "selection_manifest.json",
        root=args.selection_dir,
        expected_stage="select_on_validation",
        expected_replication_id=config["replication_id"],
        synthetic_fixture=args.synthetic,
        required_files={
            "fixed_validation_traces.jsonl",
            "validation_results.json",
            "selected_logistic_regression_bundle.json",
            "selected_catboost_bundle.json",
        },
    )
    verify_replication_provenance(selection_manifest["provenance"], current_provenance)
    for selected_provenance in provenances.values():
        verify_replication_provenance(selected_provenance, current_provenance)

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

    subject_split = "validation" if args.synthetic else "test"
    subject_ids = [int(value) for value in splits[subject_split]]
    scales = [float(value) for value in runtime_config["event"]["attack_scales"]]
    replicates = int(config["replicates"]["test"])
    if args.synthetic:
        scales = scales[:1]
        replicates = 1
    randomness = config["randomness"]
    master_seed = int(randomness["master_seed"])
    seed_namespace = str(randomness["namespaces"]["test"])
    event = runtime_config["event"]
    fed = runtime_config["federated"]
    attribution = runtime_config["attribution"]
    regimes = {
        "test_inverse_direction": str(event["training_attack"]),
        "test_inverse_sign": str(event["held_out_attack"]),
    }
    normalization = load_normalization(args.processed_dir)
    closed_loop: dict[str, list[dict[str, object]]] = {
        "logistic_regression": [],
        "catboost": [],
        "fedavg": [],
        "coordinate_median": [],
    }
    fixed_trace: dict[str, list[dict[str, object]]] = {
        "logistic_regression": [],
        "catboost": [],
    }

    for regime, attack_family in regimes.items():
        for scale in scales:
            for replicate in range(replicates):
                seed = derive_seed(master_seed, seed_namespace, replicate, scale)
                run_metadata = {
                    "regime": regime,
                    "attack_family": attack_family,
                    "scale": scale,
                    "replicate": replicate,
                    "seed": seed,
                }
                for family, bundle in bundles.items():
                    result = run_federated(
                        config=runtime_config,
                        training_config=training_config,
                        processed_dir=args.processed_dir,
                        subject_ids=subject_ids,
                        normalization=normalization,
                        run_seed=seed,
                        attack_family=attack_family,
                        attack_scale=scale,
                        bundle=bundle,
                    )
                    closed_loop[family].append({**run_metadata, **result.metrics})

                fedavg = run_federated(
                    config=runtime_config,
                    training_config=training_config,
                    processed_dir=args.processed_dir,
                    subject_ids=subject_ids,
                    normalization=normalization,
                    run_seed=seed,
                    attack_family=attack_family,
                    attack_scale=scale,
                    bundle=None,
                    aggregation_policy="fedavg",
                    epsilon_cosine_override=logistic.scaler.epsilon_norm
                    * float(attribution["epsilon_cosine_factor"]),
                )
                closed_loop["fedavg"].append({**run_metadata, **fedavg.metrics})
                drift_clients = tuple(int(value) for value in fedavg.roles["drift"])
                for family, bundle in bundles.items():
                    _, metrics = evaluate_attribution_records(
                        fedavg.records,
                        bundle,
                        drift_clients,
                        int(event["drift_label_participations"]),
                        int(fed["rounds"]),
                    )
                    fixed_trace[family].append({**run_metadata, **metrics})

                median = run_federated(
                    config=runtime_config,
                    training_config=training_config,
                    processed_dir=args.processed_dir,
                    subject_ids=subject_ids,
                    normalization=normalization,
                    run_seed=seed,
                    attack_family=attack_family,
                    attack_scale=scale,
                    bundle=None,
                    aggregation_policy="coordinate_median",
                )
                closed_loop["coordinate_median"].append({**run_metadata, **median.metrics})

    write_json(
        args.output,
        {
            "schema_version": 1,
            "replication_id": config["replication_id"],
            "synthetic_fixture": args.synthetic,
            "reportable": not args.synthetic,
            "subject_split": subject_split,
            "processed_data": processed_identity,
            "fixed_fedavg_trace_attribution": fixed_trace,
            "closed_loop_policies": closed_loop,
            "pairing": {
                "fixed_trace": "models classify identical ordered FedAvg trace records",
                "closed_loop": "same scale, replicate, seed, roles, schedules, and streams",
                "same_seed_across_test_regimes": bool(randomness["same_seed_across_test_regimes"]),
                "across_regimes": "descriptive only; family-specific scales are not matched",
            },
            "execution_profile": {
                "rounds": int(fed["rounds"]),
                "local_steps": int(training_config["local_training"]["local_steps"]),
                "replicates": replicates,
                "attack_scales": scales,
                "seed_namespace": seed_namespace,
            },
            "input_sha256": {
                **verified_sha256,
                "selected_logistic_bundle": sha256_file(bundle_paths["logistic_regression"]),
                "selected_catboost_bundle": sha256_file(bundle_paths["catboost"]),
                "processed_metadata": sha256_file(args.processed_dir / "metadata.json"),
                "processed_manifest": sha256_file(args.processed_dir / "processed_manifest.json"),
                "entrypoint": sha256_file(Path(__file__)),
            },
            "provenance": current_provenance,
        },
    )
    write_json(
        args.output.with_name(f"{args.output.stem}_manifest.json"),
        build_stage_manifest(
            stage="run_test_id_and_test_is",
            root=args.output.parent,
            files=[args.output],
            replication_id=config["replication_id"],
            synthetic_fixture=args.synthetic,
            provenance=current_provenance,
        ),
    )
    print(
        json.dumps(
            {
                "runs_per_model_and_arm": len(fixed_trace["catboost"]),
                "subject_split": subject_split,
                "reportable": not args.synthetic,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
