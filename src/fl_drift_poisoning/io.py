from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .data import Normalization
from .experiment import AttributionBundle
from .reproducibility import write_json


def load_normalization(processed_dir: Path) -> Normalization:
    with np.load(processed_dir / "normalization.npz") as values:
        return Normalization(values["mean"], values["std"])


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def save_bundle(path: Path, bundle: AttributionBundle, provenance: dict[str, object]) -> None:
    write_json(path, {"bundle": bundle.to_dict(), "provenance": provenance})


def load_bundle(path: Path) -> tuple[AttributionBundle, dict[str, object]]:
    value = load_json(path)
    bundle = AttributionBundle.from_dict(value["bundle"])
    return bundle, dict(value.get("provenance", {}))
