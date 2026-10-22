#!/usr/bin/env python3
"""Build a deterministic, data-free archive of the v0.3 and v0.4 extensions."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from fl_drift_poisoning.io import load_json
from fl_drift_poisoning.release import release_file_manifest, write_deterministic_zip
from fl_drift_poisoning.reproducibility import (
    execution_tree_sha256,
    sha256_file,
    sha256_tree,
    write_json,
)

COMMON_FILES = [
    Path("EXTENSION_PROTOCOL.md"),
    Path("REPLICATION_PROTOCOL.md"),
    Path("REPORTING.md"),
    Path("REPRODUCIBILITY.md"),
    Path("docs/EXTENSION_RELEASE_README.md"),
    Path("configs/experiment.yaml"),
    Path("configs/extension.yaml"),
    Path("configs/replication.yaml"),
    Path("configs/replication_splits.yaml"),
    Path("configs/splits.yaml"),
    Path("configs/training.yaml"),
]

APPROVED_ARTIFACT_FILES = [
    Path(f"artifacts/{version}/{relative}")
    for version, files in {
        "v0.3": [
            "test_results.json",
            "report/normalized_confusion_matrices.csv",
            "report/paired_downstream_differences.csv",
            "report/paired_model_differences.csv",
            "report/report_manifest.json",
            "report/report_summary.json",
            "report/test_metrics_by_scale.csv",
            "logs/environment.txt",
            "logs/generate_extension_report_tables.log",
            "logs/run_extension_tests.log",
            "logs/select_extension_parameters.log",
            "logs/train_catboost.log",
            "selection/selected_catboost_bundle.json",
            "selection/selected_logistic_regression_bundle.json",
            "selection/validation_results.json",
            "training/catboost_candidates.json",
        ],
        "v0.4": [
            "test_results.json",
            "test_results_manifest.json",
            "candidates.json",
            "candidates_manifest.json",
            "report/normalized_confusion_matrices.csv",
            "report/paired_downstream_differences.csv",
            "report/paired_model_differences.csv",
            "report/report_manifest.json",
            "report/report_summary.json",
            "report/test_metrics_by_scale.csv",
            "logs/environment.txt",
            "logs/generate_replication_report.log",
            "logs/generate_replication_training.log",
            "logs/prepare_hapt.log",
            "logs/run_replication_tests.log",
            "logs/select_replication_parameters.log",
            "logs/train_replication_candidates.log",
            "selection/selected_catboost_bundle.json",
            "selection/selected_logistic_regression_bundle.json",
            "selection/selection_manifest.json",
            "selection/validation_results.json",
            "training/candidates.json",
            "training/training_manifest.json",
        ],
    }.items()
    for relative in files
]

EXPERIMENTS = {
    "v0.3": {
        "commit": "432a1ca2ec90dca69a82a531434f515b38178bae",
        "source_tree_sha256": "64df068eeea855b8351644f6a2b782cf19f12a4f280d80735b5879b60ad829ff",
        "tree_kind": "src",
    },
    "v0.4": {
        "commit": "e282b6f6a0c58cc82ec565c8de8991fe910a6b8f",
        "source_tree_sha256": "63595c7d598e332b339d3788404cf9fdcec6b312a670529a6e9afc73c7e34a0c",
        "tree_kind": "execution",
    },
}


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("dist/extension-release"))
    parser.add_argument("--archive", type=Path, default=Path("dist/extension-release.zip"))
    parser.add_argument("--plan", action="store_true", help="validate and print the file plan only")
    return parser.parse_args(argv)


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def require_clean_repository(root: Path) -> None:
    if git(root, "status", "--porcelain").strip():
        raise RuntimeError("The repository must be clean before building a release bundle")


def release_output_path(root: Path, supplied: Path, label: str) -> Path:
    dist_root = (root / "dist").resolve()
    resolved = (root / supplied).resolve()
    if resolved == dist_root or not resolved.is_relative_to(dist_root):
        raise ValueError(f"{label} must be a child of the repository dist directory")
    return resolved


def validate_experiment(root: Path, version: str, spec: dict[str, str]) -> None:
    commit = spec["commit"]
    if git(root, "cat-file", "-t", commit) != "commit":
        raise ValueError(f"Pinned {version} commit is unavailable: {commit}")
    with tempfile.TemporaryDirectory(prefix=f"{version}-source-check-") as temporary:
        archive = subprocess.run(
            ["git", "archive", commit], cwd=root, check=True, capture_output=True
        ).stdout
        source_tar = Path(temporary) / "source.tar"
        source_tar.write_bytes(archive)
        source_dir = Path(temporary) / "source"
        source_dir.mkdir()
        subprocess.run(["tar", "-xf", source_tar, "-C", source_dir], check=True)
        if spec.get("tree_kind", "src") == "execution":
            actual_tree = execution_tree_sha256(source_dir)
        else:
            actual_tree = sha256_tree(source_dir / "src")
    if actual_tree != spec["source_tree_sha256"]:
        raise ValueError(f"Pinned {version} source tree hash does not match its protocol value")


def collect_release_plan(root: Path) -> dict[str, object]:
    common = release_file_manifest(root, COMMON_FILES)
    artifacts = release_file_manifest(root, APPROVED_ARTIFACT_FILES)
    experiments: dict[str, dict[str, object]] = {}
    for version, spec in EXPERIMENTS.items():
        validate_experiment(root, version, spec)
        version_files = [path for path in APPROVED_ARTIFACT_FILES if path.parts[1] == version]
        for path in version_files:
            if path.suffix != ".json":
                continue
            value = load_json(root / path)
            provenance = value.get("provenance") if isinstance(value, dict) else None
            environment = value.get("environment") if isinstance(value, dict) else None
            if environment is None and isinstance(provenance, dict):
                environment = provenance.get("environment")
            if environment is not None:
                if not isinstance(environment, dict):
                    raise ValueError(f"{path} has a malformed environment record")
                if environment.get("git_commit") != spec["commit"]:
                    raise ValueError(f"{path} has a different Git commit")
                if environment.get("source_tree_sha256") != spec["source_tree_sha256"]:
                    raise ValueError(f"{path} has a different source tree hash")
        results_path = f"artifacts/{version}/test_results.json"
        experiments[version] = {
            "git_commit": spec["commit"],
            "test_results": results_path,
            "source_tree_sha256": spec["source_tree_sha256"],
            "tree_kind": spec.get("tree_kind", "src"),
        }
    return {"common_files": common, "artifact_files": artifacts, "experiments": experiments}


def build_bundle(root: Path, output_dir: Path, archive: Path, plan: dict[str, object]) -> None:
    if output_dir.exists() or archive.exists():
        raise FileExistsError(
            "Release output already exists; choose a new output directory and archive"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-staging-", dir=output_dir.parent))
    try:
        for relative in COMMON_FILES + APPROVED_ARTIFACT_FILES:
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, destination)
        for version, spec in EXPERIMENTS.items():
            destination = staging / f"source/{version}/source.tar"
            destination.parent.mkdir(parents=True, exist_ok=True)
            source_tar = subprocess.run(
                ["git", "archive", spec["commit"]], cwd=root, check=True, capture_output=True
            ).stdout
            destination.write_bytes(source_tar)
        manifest_files = release_file_manifest(staging, [
            path.relative_to(staging) for path in staging.rglob("*") if path.is_file()
        ])
        manifest = {
            "schema_version": 1,
            "bundle": "v0.3+v0.4 experimental extension",
            "data_policy": "No raw or processed sensor data or record-level traces are included.",
            "v0.2_reference": "See docs/EXTENSION_RELEASE_README.md for the prior Zenodo DOI.",
            "experiments": plan["experiments"],
            "files": manifest_files,
        }
        write_json(staging / "bundle_manifest.json", manifest)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(output_dir)
        write_deterministic_zip(output_dir, archive)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main() -> None:
    args = arguments()
    root = args.repository.resolve()
    plan = collect_release_plan(root)
    output_dir = release_output_path(root, args.output_dir, "output-dir")
    archive = release_output_path(root, args.archive, "archive")
    if archive.suffix.lower() != ".zip":
        raise ValueError("archive must have a .zip suffix")
    if args.plan:
        print(json.dumps(plan, sort_keys=True, indent=2))
        return
    require_clean_repository(root)
    build_bundle(root, output_dir, archive, plan)
    print(json.dumps({"output_dir": str(output_dir), "archive": str(archive),
                      "archive_sha256": sha256_file(archive)}, sort_keys=True))


if __name__ == "__main__":
    main()
