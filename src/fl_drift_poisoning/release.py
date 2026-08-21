from __future__ import annotations

import mimetypes
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any

from .reproducibility import sha256_file


def release_file_manifest(root: Path, relative_paths: list[Path]) -> dict[str, dict[str, object]]:
    """Describe a fixed set of release files without permitting paths outside the repository."""
    resolved_root = root.resolve()
    manifest: dict[str, dict[str, object]] = {}
    for relative in sorted(set(relative_paths), key=lambda path: path.as_posix()):
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Release path must be repository-relative: {relative}")
        source = (root / relative).resolve()
        if not source.is_relative_to(resolved_root):
            raise ValueError(f"Release path escapes repository root: {relative}")
        if not source.is_file():
            raise FileNotFoundError(f"Required release file is missing: {relative}")
        media_type = mimetypes.guess_type(relative.name)[0] or "application/octet-stream"
        manifest[relative.as_posix()] = {
            "bytes": source.stat().st_size,
            "media_type": media_type,
            "sha256": sha256_file(source),
        }
    return manifest


def validate_artifact_environment(
    environment: object,
    *,
    expected_commit: str,
    expected_source_tree: str,
    artifact_name: str,
) -> None:
    if not isinstance(environment, dict):
        raise ValueError(f"{artifact_name} has no environment manifest")
    if environment.get("git_commit") != expected_commit:
        raise ValueError(f"{artifact_name} was not produced by Git commit {expected_commit}")
    if environment.get("source_tree_sha256") != expected_source_tree:
        raise ValueError(f"{artifact_name} was not produced by the current source tree")


def write_deterministic_zip(source_dir: Path, destination: Path) -> None:
    """Create a byte-stable ZIP by fixing member order, timestamps, and permissions."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for source in sorted(path for path in source_dir.rglob("*") if path.is_file()):
                relative = source.relative_to(source_dir).as_posix()
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def artifact_environment(value: dict[str, Any], location: str) -> object:
    """Read the environment block from one of the four reportable artifact schemas."""
    if location == "selected_bundle":
        provenance = value.get("provenance")
        return provenance.get("environment") if isinstance(provenance, dict) else None
    return value.get("environment")
