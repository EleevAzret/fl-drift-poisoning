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
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic kernels."""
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


def environment_manifest(config_paths: list[Path]) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": commit,
        "configuration_sha256": {
            str(path): sha256_file(path) for path in config_paths if path.exists()
        },
    }
    try:
        manifest["catboost"] = importlib.metadata.version("catboost")
    except importlib.metadata.PackageNotFoundError:
        manifest["catboost"] = None
    source_root = Path("src")
    if source_root.exists():
        manifest["source_tree_sha256"] = sha256_tree(source_root)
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
