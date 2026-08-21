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
