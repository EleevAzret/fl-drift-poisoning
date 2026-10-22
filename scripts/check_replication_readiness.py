#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.reproducibility import producing_commit, require_clean_commit, sha256_file

STAGES = [
    "prepare_hapt",
    "generate_training_features",
    "train_attribution_candidates",
    "select_on_validation",
    "run_test_id_and_test_is",
    "generate_report",
]
IMPLEMENTED_STAGE_ENTRYPOINTS = {
    "prepare_hapt": "scripts/prepare_hapt.py",
    "generate_training_features": "scripts/generate_replication_training.py",
    "train_attribution_candidates": "scripts/train_replication_candidates.py",
    "select_on_validation": "scripts/select_replication_parameters.py",
    "run_test_id_and_test_is": "scripts/run_replication_tests.py",
    "generate_report": "scripts/generate_replication_report.py",
}


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check readiness of the locked v0.4 pipeline.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/replication.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/replication_splits.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("REPLICATION_PROTOCOL.md"))
    parser.add_argument(
        "--lock-manifest",
        type=Path,
        default=Path("provenance/replication_lock.json"),
    )
    parser.add_argument("--archive", type=Path, default=Path("data/raw/hapt/uci_hapt_341.zip"))
    return parser.parse_args(argv)


def _verify_hash(path: Path, expected: object, name: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing locked {name}: {path}")
    actual = sha256_file(path)
    if actual != str(expected):
        raise ValueError(f"Locked {name} SHA-256 mismatch: {path}")
    return actual


def main() -> None:
    args = arguments()
    if not args.check_only:
        raise ValueError("Readiness checker requires --check-only")
    with args.lock_manifest.open(encoding="utf-8") as handle:
        lock = json.load(handle)
    if not isinstance(lock, dict) or lock.get("schema_version") != 1:
        raise ValueError("Invalid replication lock manifest")
    locked_files = lock.get("file_sha256")
    if not isinstance(locked_files, dict):
        raise ValueError("Replication lock manifest has no file hashes")
    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_replication_config(config, splits)
    _verify_hash(
        args.config,
        locked_files["configs/replication.yaml"],
        "replication config",
    )
    _verify_hash(
        args.protocol,
        locked_files["REPLICATION_PROTOCOL.md"],
        "replication protocol",
    )

    feasibility = config["feasibility"]
    frozen = config["frozen_inheritance"]
    verified_sha256 = {
        "splits": _verify_hash(args.splits, feasibility["split_manifest_sha256"], "subject split"),
        "feasibility": _verify_hash(
            Path(str(feasibility["manifest"])),
            feasibility["manifest_sha256"],
            "feasibility manifest",
        ),
        "training_config": _verify_hash(
            Path(str(frozen["training_config"]["path"])),
            frozen["training_config"]["sha256"],
            "training config",
        ),
        "experiment_config": _verify_hash(
            Path(str(frozen["v03_experiment_config"]["path"])),
            frozen["v03_experiment_config"]["sha256"],
            "v0.3 experiment config",
        ),
        "extension_protocol": _verify_hash(
            Path(str(frozen["extension_protocol"]["path"])),
            frozen["extension_protocol"]["sha256"],
            "extension protocol",
        ),
        "replication_protocol": sha256_file(args.protocol),
        "replication_config": sha256_file(args.config),
    }
    if not args.synthetic:
        verified_sha256["raw_archive"] = _verify_hash(
            args.archive, config["dataset"]["archive_sha256"], "raw HAPT archive"
        )
        implementation_commit = require_clean_commit()
    else:
        implementation_commit = None

    catboost_version = importlib.metadata.version("catboost")
    if catboost_version != str(config["models"]["catboost"]["version"]):
        raise RuntimeError("Installed CatBoost version does not match the locked protocol")

    protocol_commit = str(lock.get("protocol_producing_commit", ""))
    if producing_commit(args.protocol) != protocol_commit:
        raise RuntimeError("Replication protocol producing commit does not match the lock manifest")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", protocol_commit, "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if ancestry.returncode != 0:
        raise RuntimeError("Protocol-producing commit is not an ancestor of the current checkout")
    for stage, entrypoint in IMPLEMENTED_STAGE_ENTRYPOINTS.items():
        if not Path(entrypoint).is_file():
            raise FileNotFoundError(f"Missing entrypoint for {stage}: {entrypoint}")

    print(
        json.dumps(
            {
                "status": "ready",
                "reportable": not args.synthetic,
                "models_or_endpoints_executed": False,
                "protocol_producing_commit": protocol_commit,
                "implementation_commit": implementation_commit,
                "verified_sha256": verified_sha256,
                "catboost": catboost_version,
                "stages": STAGES,
                "implemented_stage_entrypoints": IMPLEMENTED_STAGE_ENTRYPOINTS,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
