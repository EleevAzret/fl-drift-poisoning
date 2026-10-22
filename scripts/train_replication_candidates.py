#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from fl_drift_poisoning.attribution import (
    CatBoostAttribution,
    RobustFeatureScaler,
    attribution_model_from_dict,
)
from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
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
        description="Fit the locked logistic/CatBoost replication candidate pool."
    )
    parser.add_argument("--training-dir", type=Path, required=True)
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


def _locked_inputs(args: argparse.Namespace) -> tuple[dict[str, object], dict[str, str]]:
    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_replication_config(config, splits)
    with args.lock_manifest.open(encoding="utf-8") as handle:
        lock = json.load(handle)
    if not isinstance(lock, dict) or lock.get("schema_version") != 1:
        raise ValueError("Invalid replication lock manifest")
    file_sha256 = lock.get("file_sha256")
    if not isinstance(file_sha256, dict):
        raise ValueError("Replication lock manifest has no file hashes")
    expected = {
        "replication_config": str(file_sha256["configs/replication.yaml"]),
        "replication_protocol": str(file_sha256["REPLICATION_PROTOCOL.md"]),
        "splits": str(config["feasibility"]["split_manifest_sha256"]),
    }
    paths = {
        "replication_config": args.config,
        "replication_protocol": args.protocol,
        "splits": args.splits,
    }
    verified = {name: sha256_file(path) for name, path in paths.items()}
    for name, digest in verified.items():
        if digest != expected[name]:
            raise ValueError(f"Locked {name} SHA-256 mismatch: {paths[name]}")
    return {"config": config, "lock": lock}, verified


def _load_training_inputs(
    training_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], list[dict[str, object]]]:
    features_path = training_dir / "training_features.npz"
    candidates_path = training_dir / "candidates.json"
    with np.load(features_path, allow_pickle=False) as payload:
        x = np.asarray(payload["x"], dtype=np.float64)
        y = np.asarray(payload["y"], dtype=np.int64)
    if x.ndim != 2 or y.shape != (len(x),) or x.shape[1] == 0:
        raise ValueError("Invalid replication training feature or label shape")
    if not np.all(np.isfinite(x)):
        raise ValueError("Replication training features must be finite")
    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("All N/D/A classes must occur in replication training")

    with candidates_path.open(encoding="utf-8") as handle:
        source = json.load(handle)
    if not isinstance(source, dict):
        raise ValueError("Invalid source candidate artifact")
    scaler_value = source.get("scaler")
    candidates = source.get("candidates")
    if not isinstance(scaler_value, dict) or not isinstance(candidates, list) or not candidates:
        raise ValueError("Source artifact must contain a scaler and logistic candidates")
    scaler = RobustFeatureScaler.from_dict(scaler_value)
    if scaler.dimension != x.shape[1]:
        raise ValueError("Shared scaler dimension does not match the training features")

    logistic: list[dict[str, object]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get("scaler") != scaler_value:
            raise ValueError("Every logistic candidate must use the shared training scaler")
        model_value = candidate.get("model")
        if not isinstance(model_value, dict):
            raise ValueError("Invalid serialized logistic candidate")
        model = attribution_model_from_dict(model_value)
        if model.model_family != "logistic_regression":
            raise ValueError("Source candidates must all be logistic regression models")
        logistic.append(candidate)
    return x, y, source, logistic


def _catboost_parameters(config: dict[str, object]) -> list[dict[str, object]]:
    models = config["models"]
    if not isinstance(models, dict):
        raise ValueError("Invalid replication model configuration")
    catboost = models["catboost"]
    if not isinstance(catboost, dict):
        raise ValueError("Invalid CatBoost configuration")
    fixed = {
        "loss_function": catboost["loss_function"],
        "iterations": int(catboost["iterations"]),
        "learning_rate": float(catboost["learning_rate"]),
        "random_seed": int(catboost["random_seed"]),
        "task_type": catboost["task_type"],
        "thread_count": int(catboost["thread_count"]),
        "allow_writing_files": bool(catboost["allow_writing_files"]),
        "verbose": bool(catboost["verbose"]),
        "use_best_model": bool(catboost["use_best_model"]),
    }
    return [
        {**fixed, "depth": int(depth), "l2_leaf_reg": float(l2)}
        for depth in catboost["depths"]
        for l2 in catboost["l2_leaf_regs"]
    ]


def main() -> None:
    args = arguments()
    locked, verified_sha256 = _locked_inputs(args)
    config = locked["config"]
    lock = locked["lock"]
    if not isinstance(config, dict) or not isinstance(lock, dict):
        raise ValueError("Invalid locked replication inputs")
    reportable_root = Path(str(config["output_root"])).resolve()
    if args.synthetic and args.output.resolve().is_relative_to(reportable_root):
        raise ValueError(f"Synthetic candidate output cannot use {config['output_root']}")
    if not args.synthetic and not args.output.resolve().is_relative_to(reportable_root):
        raise ValueError(f"Reportable candidate output must use {config['output_root']}")

    expected_version = str(config["models"]["catboost"]["version"])
    actual_version = importlib.metadata.version("catboost")
    if actual_version != expected_version:
        raise RuntimeError("Installed CatBoost version does not match the locked protocol")

    x, y, source, logistic = _load_training_inputs(args.training_dir)
    parameters = _catboost_parameters(config)
    if args.synthetic:
        parameters = parameters[:1]
        implementation_commit = None
    else:
        if source.get("smoke_run") is not False:
            raise ValueError("Reportable replication training requires non-smoke source features")
        expected_l2 = [float(value) for value in config["models"]["logistic_l2"]]
        actual_l2 = [float(item["model"]["regularization"]) for item in logistic]
        if actual_l2 != expected_l2:
            raise ValueError("Logistic candidates do not match the locked regularization grid")
        implementation_commit = require_clean_commit()
        require_active_replication_run(
            ledger_path=Path("provenance/runtime/replication_endpoint_ledger.json"),
            replication_id=config["replication_id"],
            implementation_commit=implementation_commit,
            stage="train_replication_candidates",
        )

    protocol_commit = str(lock.get("protocol_producing_commit", ""))
    if producing_commit(args.protocol) != protocol_commit:
        raise RuntimeError("Replication protocol producing commit does not match the lock")
    training_manifest = verify_stage_manifest(
        args.training_dir / "training_manifest.json",
        root=args.training_dir,
        expected_stage="generate_training_features",
        expected_replication_id=config["replication_id"],
        synthetic_fixture=args.synthetic,
        required_files={"training_features.npz", "candidates.json", "raw_feature_records.jsonl"},
    )
    upstream_provenance = training_manifest["provenance"]
    if not isinstance(upstream_provenance, dict):
        raise ValueError("Training manifest has no provenance")
    upstream_required = upstream_provenance.get("required_file_sha256")
    upstream_processed = upstream_provenance.get("processed_data_identity")
    if not isinstance(upstream_required, dict) or not isinstance(upstream_processed, dict):
        raise ValueError("Training manifest has incomplete provenance")
    required_file_sha256 = replication_required_file_sha256(
        protocol=args.protocol,
        config=args.config,
        splits=args.splits,
        feasibility=Path(str(config["feasibility"]["manifest"])),
        raw_archive_sha256=str(upstream_required.get("raw_hapt_archive")),
    )
    if not args.synthetic and required_file_sha256["raw_hapt_archive"] != str(
        config["dataset"]["archive_sha256"]
    ):
        raise ValueError("Training provenance has a different raw HAPT archive")
    provenance = replication_provenance(
        protocol_producing_commit=protocol_commit,
        implementation_commit=implementation_commit,
        processed_data_identity=upstream_processed,
        required_file_sha256=required_file_sha256,
        config_paths=[args.config, args.splits, args.protocol],
    )
    verify_replication_provenance(upstream_provenance, provenance)
    verify_replication_provenance(source.get("provenance"), provenance)
    if source.get("processed_data") != upstream_processed:
        raise ValueError("Training candidate artifact has a different processed-data identity")

    shared_scaler = source["scaler"]
    catboost_candidates = []
    for model_parameters in parameters:
        model = CatBoostAttribution(model_parameters).fit(x, y)
        catboost_candidates.append(
            {
                "scaler": shared_scaler,
                "model": model.to_dict(),
                "tau_attack": 0.5,
                "tau_drift": 0.5,
            }
        )

    write_json(
        args.output,
        {
            "schema_version": 1,
            "replication_id": config["replication_id"],
            "synthetic_fixture": args.synthetic,
            "reportable": not args.synthetic,
            "class_counts": {str(label): int(np.sum(y == label)) for label in (0, 1, 2)},
            "processed_data": source.get("processed_data"),
            "shared_scaler": shared_scaler,
            "candidate_sets": {
                "logistic_regression": logistic,
                "catboost": catboost_candidates,
            },
            "inputs_sha256": {
                **verified_sha256,
                "training_candidates": sha256_file(args.training_dir / "candidates.json"),
                "training_features": sha256_file(args.training_dir / "training_features.npz"),
            },
            "provenance": provenance,
        },
    )
    manifest_path = args.output.with_name(f"{args.output.stem}_manifest.json")
    write_json(
        manifest_path,
        build_stage_manifest(
            stage="train_attribution_candidates",
            root=args.output.parent,
            files=[args.output],
            replication_id=config["replication_id"],
            synthetic_fixture=args.synthetic,
            provenance=provenance,
        ),
    )
    print(
        json.dumps(
            {
                "logistic_candidates": len(logistic),
                "catboost_candidates": len(catboost_candidates),
                "reportable": not args.synthetic,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
