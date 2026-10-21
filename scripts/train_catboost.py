#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from fl_drift_poisoning.artifact_paths import require_within_root, resolve_artifact_path
from fl_drift_poisoning.attribution import CatBoostAttribution, RobustFeatureScaler
from fl_drift_poisoning.config import (
    load_yaml,
    validate_config,
    validate_extension_config,
)
from fl_drift_poisoning.experiment import AttributionBundle
from fl_drift_poisoning.io import load_json
from fl_drift_poisoning.reproducibility import (
    environment_manifest,
    processed_data_identity,
    require_clean_commit,
    sha256_file,
    write_json,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the locked CatBoost grid on the frozen 0.2.0 attribution features."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--extension-config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--smoke", action="store_true", help="Fit only the first grid point.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow smoke mode to write to the reserved full-experiment output path.",
    )
    args = parser.parse_args(argv)
    args.output = resolve_artifact_path(
        args.output,
        Path("artifacts/v0.3/training/catboost_candidates.json"),
        Path("artifacts/smoke/v0.3/training/catboost_candidates.json"),
        smoke=args.smoke,
        force=args.force,
    )
    require_within_root(
        args.output, Path("artifacts/smoke/v0.3" if args.smoke else "artifacts/v0.3")
    )
    return args


def _verified_source(root: Path, specification: object, name: str) -> Path:
    if not isinstance(specification, dict):
        raise TypeError(f"Missing source artifact specification for {name}")
    path = root / str(specification["path"])
    expected = str(specification["sha256"])
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"Frozen source artifact does not match extension protocol: {path}")
    return path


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
    if importlib.metadata.version("catboost") != str(extension["catboost"]["version"]):
        raise RuntimeError("Installed CatBoost version does not match the locked protocol")

    repository = Path(__file__).parents[1]
    sources = extension["source_artifacts"]
    candidates_path = _verified_source(repository, sources["training_candidates"], "candidates")
    features_path = _verified_source(repository, sources["training_features"], "features")
    _verified_source(repository, sources["processed_manifest"], "processed manifest")
    processed_identity = processed_data_identity(args.processed_dir)
    training_artifact = load_json(candidates_path)
    scaler = RobustFeatureScaler.from_dict(training_artifact["scaler"])
    with np.load(features_path) as values:
        x = np.asarray(values["x"], dtype=np.float64)
        y = np.asarray(values["y"], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != scaler.dimension or y.shape != (len(x),):
        raise ValueError("Frozen training features do not match the frozen scaler")
    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Frozen training features must contain all N/D/A classes")

    catboost = extension["catboost"]
    grid = [
        (int(depth), float(l2_leaf_reg))
        for depth in catboost["depths"]
        for l2_leaf_reg in catboost["l2_leaf_regs"]
    ]
    if args.smoke:
        grid = grid[:1]
    candidates = []
    for depth, l2_leaf_reg in grid:
        parameters = {
            "loss_function": str(catboost["loss_function"]),
            "iterations": int(catboost["iterations"]),
            "learning_rate": float(catboost["learning_rate"]),
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "random_seed": int(catboost["random_seed"]),
            "task_type": str(catboost["task_type"]),
            "thread_count": int(catboost["thread_count"]),
            "allow_writing_files": bool(catboost["allow_writing_files"]),
            "verbose": bool(catboost["verbose"]),
            "use_best_model": bool(catboost["use_best_model"]),
        }
        model = CatBoostAttribution(parameters).fit(x, y)
        candidates.append(AttributionBundle(scaler, model, 0.5, 0.5).to_dict())
    candidate_sha256 = [
        hashlib.sha256(
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for value in candidates
    ]

    write_json(
        args.output,
        {
            "schema_version": 1,
            "extension_id": extension["extension_id"],
            "smoke_run": args.smoke,
            "model_family": "catboost",
            "processed_data": processed_identity,
            "candidates": candidates,
            "candidate_sha256": candidate_sha256,
            "class_counts": {str(label): int(np.sum(y == label)) for label in (0, 1, 2)},
            "scaler": scaler.to_dict(),
            "source_sha256": {
                "training_candidates": sha256_file(candidates_path),
                "training_features": sha256_file(features_path),
            },
            "extension_config_sha256": sha256_file(args.extension_config),
            "entrypoint_sha256": sha256_file(Path(__file__)),
            "environment": environment_manifest(
                [args.config, args.extension_config, args.training_config, args.splits]
            ),
        },
    )
    print(
        json.dumps({"records": len(x), "candidates": len(candidates), "output": str(args.output)})
    )


if __name__ == "__main__":
    main()
