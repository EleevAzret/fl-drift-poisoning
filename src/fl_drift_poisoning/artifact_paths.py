from __future__ import annotations

from pathlib import Path


def resolve_artifact_path(
    requested: Path | None,
    full_default: Path,
    smoke_default: Path,
    *,
    smoke: bool,
    force: bool,
) -> Path:
    """Resolve a CLI artifact path without silently mixing smoke and full outputs."""
    output = requested if requested is not None else (smoke_default if smoke else full_default)
    if smoke and not force and output.resolve() == full_default.resolve():
        raise ValueError(
            f"Smoke mode cannot write to reserved full-experiment path {full_default}; "
            "choose another path or pass --force"
        )
    return output


def require_within_root(path: Path, root: Path) -> Path:
    """Reject versioned protocol outputs that escape their immutable artifact root."""
    resolved = path.resolve()
    resolved_root = root.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"Artifact path {path} must remain below {root}")
    return path
