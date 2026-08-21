#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from fl_drift_poisoning import __version__
from fl_drift_poisoning.io import load_json
from fl_drift_poisoning.release import (
    artifact_environment,
    release_file_manifest,
    validate_artifact_environment,
    write_deterministic_zip,
)
from fl_drift_poisoning.reproducibility import (
    replace_directory_atomically,
    sha256_file,
    sha256_tree,
    write_json,
)

REQUIRED_FILES = [
    Path("requirements.txt"),
    Path("requirements-dev.txt"),
    Path("requirements-lock-macos-arm64.txt"),
    Path("configs/experiment.yaml"),
    Path("configs/splits.yaml"),
    Path("configs/training.yaml"),
    Path("provenance/processed_manifest.json"),
    Path("artifacts/training/training_features.npz"),
    Path("artifacts/training/raw_feature_records.jsonl"),
    Path("artifacts/training/candidates.json"),
    Path("artifacts/selected_bundle.validation.jsonl"),
    Path("artifacts/selected_bundle.json"),
    Path("artifacts/test_results.json"),
    Path("artifacts/report/cross_family_transfer.csv"),
    Path("artifacts/report/paired_activity_differences.csv"),
    Path("artifacts/report/report_manifest.json"),
    Path("artifacts/report/report_summary.json"),
    Path("artifacts/report/test_metrics.csv"),
    Path("artifacts/report/validation_grid.csv"),
    Path("artifacts/report/validation_selected_metrics.csv"),
    Path("artifacts/logs/prepare_wisdm.log"),
    Path("artifacts/logs/train_attribution.log"),
    Path("artifacts/logs/select_parameters.log"),
    Path("artifacts/logs/run_test.log"),
    Path("artifacts/logs/generate_report_tables.log"),
    Path("artifacts/logs/environment.txt"),
]


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the versioned, data-free scientific result bundle for release."
    )
    parser.add_argument("--repository", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = Path(f"dist/research-artifacts-v{__version__}")
    if args.archive is None:
        args.archive = Path(f"dist/fl-drift-poisoning-artifacts-v{__version__}.zip")
    return args


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("A Git commit is required before building release artifacts") from error


def require_clean_repository(root: Path) -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status.strip():
        raise RuntimeError("The repository must be clean before building a release bundle")


def release_output_path(root: Path, supplied: Path, label: str) -> Path:
    dist_root = (root / "dist").resolve()
    resolved = (root / supplied).resolve()
    if resolved == dist_root or not resolved.is_relative_to(dist_root):
        raise ValueError(f"{label} must be a child of the repository dist directory")
    return resolved


def main() -> None:
    args = arguments()
    root = args.repository.resolve()
    commit = git_commit(root)
    require_clean_repository(root)
    source_tree = sha256_tree(root / "src")
    inventory = release_file_manifest(root, REQUIRED_FILES)

    artifacts = {
        "training_candidates": load_json(root / "artifacts/training/candidates.json"),
        "selected_bundle": load_json(root / "artifacts/selected_bundle.json"),
        "test_results": load_json(root / "artifacts/test_results.json"),
        "report_manifest": load_json(root / "artifacts/report/report_manifest.json"),
    }
    for name, value in artifacts.items():
        validate_artifact_environment(
            artifact_environment(value, name),
            expected_commit=commit,
            expected_source_tree=source_tree,
            artifact_name=name,
        )

    output_dir = release_output_path(root, args.output_dir, "output-dir")
    archive = release_output_path(root, args.archive, "archive")
    if archive.suffix.lower() != ".zip":
        raise ValueError("archive must have a .zip suffix")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-staging-", dir=output_dir.parent))
    try:
        for relative in REQUIRED_FILES:
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, destination)
        write_json(
            staging / "release_manifest.json",
            {
                "schema_version": 1,
                "software_version": __version__,
                "git_commit": commit,
                "source_tree_sha256": source_tree,
                "files": inventory,
            },
        )
        replace_directory_atomically(staging, output_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    write_deterministic_zip(output_dir, archive)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "archive": str(archive),
                "archive_sha256": sha256_file(archive),
                "files": len(inventory),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
