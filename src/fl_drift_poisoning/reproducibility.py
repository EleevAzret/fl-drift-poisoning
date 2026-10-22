from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic kernels."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def derive_seed(master_seed: int, *parts: object) -> int:
    payload = ":".join([str(master_seed), *(str(part) for part in parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: str | Path, pattern: str = "*.py") -> str:
    root = Path(path)
    digest = hashlib.sha256()
    for item in sorted(root.rglob(pattern)):
        if item.is_file():
            digest.update(str(item.relative_to(root)).encode())
            digest.update(b"\0")
            digest.update(item.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def execution_tree_sha256(repository_root: str | Path = ".") -> str:
    """Hash every repository file that can change replication execution."""
    root = Path(repository_root)
    candidates = [
        *(root / "src").rglob("*.py"),
        *(root / "scripts").rglob("*.py"),
        *root.glob("reproduce*.sh"),
        root / "pyproject.toml",
    ]
    digest = hashlib.sha256()
    for item in sorted({path for path in candidates if path.is_file()}):
        digest.update(item.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def dependency_versions() -> dict[str, str | None]:
    """Return the dependency versions frozen by the replication contract."""
    versions: dict[str, str | None] = {}
    for key, distribution in (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("torch", "torch"),
        ("catboost", "catboost"),
        ("pyyaml", "PyYAML"),
    ):
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def build_stage_manifest(
    *,
    stage: str,
    root: Path,
    files: list[Path],
    replication_id: object,
    synthetic_fixture: bool,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build a content-addressed boundary around one replication stage."""
    resolved_root = root.resolve()
    hashes: dict[str, str] = {}
    for path in files:
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"Stage artifact is outside its manifest root: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing stage artifact: {path}")
        hashes[resolved.relative_to(resolved_root).as_posix()] = sha256_file(path)
    return {
        "schema_version": 1,
        "stage": stage,
        "replication_id": replication_id,
        "synthetic_fixture": synthetic_fixture,
        "reportable": not synthetic_fixture,
        "files_sha256": hashes,
        "provenance": provenance,
    }


def verify_stage_manifest(
    manifest_path: Path,
    *,
    root: Path,
    expected_stage: str,
    expected_replication_id: object,
    synthetic_fixture: bool,
    required_files: set[str],
) -> dict[str, Any]:
    """Verify a stage manifest before any downstream endpoint is opened."""
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError(f"Invalid stage manifest: {manifest_path}")
    if manifest.get("stage") != expected_stage:
        raise ValueError(f"Unexpected stage in manifest: {manifest_path}")
    if manifest.get("replication_id") != expected_replication_id:
        raise ValueError("Stage manifest belongs to another replication")
    if manifest.get("synthetic_fixture") is not synthetic_fixture:
        raise ValueError("Stage-manifest synthetic status does not match execution mode")
    if manifest.get("reportable") is not (not synthetic_fixture):
        raise ValueError("Stage-manifest reportable status does not match execution mode")
    hashes = manifest.get("files_sha256")
    if not isinstance(hashes, dict) or set(hashes) != required_files:
        raise ValueError(f"Stage manifest has an unexpected file set: {manifest_path}")
    for name, expected in hashes.items():
        artifact = root / str(name)
        if not artifact.is_file() or sha256_file(artifact) != expected:
            raise ValueError(f"Stage artifact SHA-256 mismatch: {artifact}")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"Stage manifest has no provenance: {manifest_path}")
    return manifest


def verify_replication_provenance(
    recorded: object,
    expected: dict[str, Any],
) -> None:
    """Reject lineage that differs from the current locked replication context."""
    if not isinstance(recorded, dict):
        raise ValueError("Upstream artifact has no replication provenance")
    required = (
        "protocol_producing_commit",
        "implementation_commit",
        "endpoint_run_id",
        "source_tree_sha256",
        "dependency_versions",
        "required_file_sha256",
        "processed_data_identity",
    )
    for field in required:
        if recorded.get(field) != expected.get(field):
            raise ValueError(f"Upstream replication provenance mismatch: {field}")


def verify_reportable_archive_provenance(
    recorded_required_file_sha256: object,
    verified_archive_sha256: str,
) -> None:
    """Require a reportable test artifact to name the verified raw HAPT archive."""
    if (
        not isinstance(recorded_required_file_sha256, dict)
        or recorded_required_file_sha256.get("raw_hapt_archive") != verified_archive_sha256
    ):
        raise ValueError("Test artifact provenance does not match the verified raw HAPT archive")


def replication_provenance(
    *,
    protocol_producing_commit: str,
    implementation_commit: str | None,
    processed_data_identity: dict[str, Any],
    required_file_sha256: dict[str, str],
    config_paths: list[Path],
) -> dict[str, Any]:
    """Create the canonical provenance payload inherited by every v0.4 stage."""
    environment = environment_manifest(config_paths, full_execution_tree=True)
    source_tree = environment.get("source_tree_sha256")
    dependencies = environment.get("dependency_versions")
    if not isinstance(source_tree, str) or not isinstance(dependencies, dict):
        raise RuntimeError("Cannot establish the replication execution environment")
    return {
        "protocol_producing_commit": protocol_producing_commit,
        "implementation_commit": implementation_commit,
        "endpoint_run_id": os.environ.get("REPLICATION_RUN_ID"),
        "source_tree_sha256": source_tree,
        "dependency_versions": dependencies,
        "required_file_sha256": dict(required_file_sha256),
        "processed_data_identity": processed_data_identity,
        "environment": environment,
    }


def require_active_replication_run(
    *,
    ledger_path: Path,
    replication_id: object,
    implementation_commit: str,
    stage: str,
) -> str:
    """Require reportable endpoints to execute inside the frozen durable-ledger run."""
    run_id = os.environ.get("REPLICATION_RUN_ID")
    if not run_id:
        raise RuntimeError("Reportable endpoint requires REPLICATION_RUN_ID from the runner")
    with ledger_path.open(encoding="utf-8") as handle:
        ledger = json.load(handle)
    if not isinstance(ledger, dict) or ledger.get("schema_version") != 1:
        raise ValueError("Invalid replication endpoint ledger")
    if ledger.get("replication_id") != replication_id:
        raise ValueError("Endpoint ledger belongs to another replication")
    if ledger.get("frozen_implementation_commit") != implementation_commit:
        raise RuntimeError("Endpoint ledger has a different implementation commit")
    if ledger.get("frozen_source_tree_sha256") != execution_tree_sha256():
        raise RuntimeError("Endpoint ledger has a different execution tree")
    runs = ledger.get("runs")
    if not isinstance(runs, list):
        raise ValueError("Endpoint ledger has invalid run history")
    matches = [run for run in runs if isinstance(run, dict) and run.get("run_id") == run_id]
    if len(matches) != 1 or matches[0].get("status") != "running":
        raise RuntimeError("Endpoint ledger has no active matching run")
    if matches[0].get("current_stage") != stage:
        raise RuntimeError("Endpoint stage has not been durably begun by the runner")
    if stage == "run_replication_tests" and not matches[0].get("test_access_started_at"):
        raise RuntimeError("Test access must be durably recorded before the test endpoint")
    return run_id


def replication_required_file_sha256(
    *,
    protocol: Path,
    config: Path,
    splits: Path,
    feasibility: Path,
    raw_archive_sha256: str,
) -> dict[str, str]:
    """Hash the five inputs required by the locked reportable-provenance contract."""
    return {
        "REPLICATION_PROTOCOL.md": sha256_file(protocol),
        "configs/replication.yaml": sha256_file(config),
        "configs/replication_splits.yaml": sha256_file(splits),
        "provenance/hapt_feasibility.json": sha256_file(feasibility),
        "raw_hapt_archive": raw_archive_sha256,
    }


def build_processed_manifest(processed_dir: Path) -> dict[str, Any]:
    """Describe every processed array and bind it to its dataset metadata."""
    metadata = processed_dir / "metadata.json"
    normalization = processed_dir / "normalization.npz"
    subjects = sorted(processed_dir.glob("subject_*.npz"))
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing processed metadata: {metadata}")
    if not normalization.is_file():
        raise FileNotFoundError(f"Missing processed normalization: {normalization}")
    if not subjects:
        raise FileNotFoundError(f"No processed subject files found in {processed_dir}")
    files = [normalization, *subjects]
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "metadata_sha256": sha256_file(metadata),
        "subject_count": len(subjects),
        "files_sha256": {path.name: sha256_file(path) for path in files},
    }


def write_processed_manifest(processed_dir: Path) -> Path:
    output = processed_dir / "processed_manifest.json"
    write_json(output, build_processed_manifest(processed_dir))
    return output


def processed_data_identity(processed_dir: Path) -> dict[str, Any]:
    """Verify a processed dataset and return the identity stored in result artifacts."""
    manifest_path = processed_dir / "processed_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing processed manifest: {manifest_path}; rerun data preparation"
        )
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported processed manifest in {manifest_path}")
    expected = build_processed_manifest(processed_dir)
    recorded_files = manifest.get("files_sha256")
    if not isinstance(recorded_files, dict):
        raise ValueError(f"Invalid files_sha256 in {manifest_path}")
    if set(recorded_files) != set(expected["files_sha256"]):
        raise ValueError(f"Processed file set does not match {manifest_path}")
    if manifest.get("metadata_sha256") != expected["metadata_sha256"]:
        raise ValueError(f"Processed metadata SHA-256 mismatch for {processed_dir}")
    for name, digest in expected["files_sha256"].items():
        if recorded_files.get(name) != digest:
            raise ValueError(f"Processed file SHA-256 mismatch: {processed_dir / name}")
    if manifest.get("subject_count") != expected["subject_count"]:
        raise ValueError(f"Processed subject count does not match {manifest_path}")
    return {
        "schema_version": 1,
        "manifest_sha256": sha256_file(manifest_path),
        "metadata_sha256": str(expected["metadata_sha256"]),
    }


def verify_processed_identity(processed_dir: Path, recorded: object) -> dict[str, Any]:
    """Reject a processed dataset that differs from an upstream artifact identity."""
    if not isinstance(recorded, dict):
        raise ValueError("Upstream artifact has no processed-data identity")
    current = processed_data_identity(processed_dir)
    required = ("schema_version", "manifest_sha256", "metadata_sha256")
    if any(recorded.get(key) != current[key] for key in required):
        raise ValueError("Processed dataset does not match the upstream artifact identity")
    return current


def environment_manifest(
    config_paths: list[Path], *, full_execution_tree: bool = False
) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    torch_module = sys.modules.get("torch")
    cuda_available = torch_module.cuda.is_available() if torch_module is not None else None
    versions = dependency_versions()
    manifest = {
        "python": sys.version,
        "platform": platform.platform(),
        "dependency_versions": versions,
        "numpy": versions["numpy"],
        "scipy": versions["scipy"],
        "torch": versions["torch"],
        "pyyaml": versions["pyyaml"],
        "cuda_available": cuda_available,
        "git_commit": commit,
        "configuration_sha256": {
            str(path): sha256_file(path) for path in config_paths if path.exists()
        },
    }
    manifest["catboost"] = versions["catboost"]
    if Path("src").exists():
        manifest["source_tree_sha256"] = (
            execution_tree_sha256()
            if full_execution_tree and Path("scripts").exists()
            else sha256_tree(Path("src"))
        )
    return manifest


def require_clean_commit() -> str:
    """Require reportable artifacts to come from one clean, committed source tree."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Reportable execution requires a Git checkout") from error
    if not commit or status.strip():
        raise RuntimeError("Reportable execution requires a clean committed source tree")
    return commit


def producing_commit(path: str | Path) -> str:
    """Return the latest commit containing the current tracked path."""
    target = Path(path)
    try:
        completed = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot resolve the producing commit for {target}") from error
    commit = completed.stdout.strip()
    if not commit:
        raise RuntimeError(f"The required file is not committed: {target}")
    return commit


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def replace_directory_atomically(staging: Path, destination: Path) -> None:
    """Publish a complete directory while retaining the previous version on failure."""
    backup: Path | None = None
    try:
        if destination.exists():
            backup = destination.parent / f".{destination.name}-backup-{uuid.uuid4().hex}"
            os.replace(destination, backup)
        os.replace(staging, destination)
    except BaseException:
        if backup is not None and backup.exists() and not destination.exists():
            os.replace(backup, destination)
        raise
    else:
        if backup is not None:
            shutil.rmtree(backup)
