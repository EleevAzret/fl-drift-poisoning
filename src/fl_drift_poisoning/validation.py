from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import load_yaml
from .experiment import AttributionBundle, run_federated
from .io import load_json, load_normalization
from .reproducibility import derive_seed


@dataclass(frozen=True)
class ValidationTask:
    candidate_index: int
    tau_attack: float
    tau_drift: float
    attack_scale: float
    replicate: int
    seed_namespace: str

    @property
    def task_id(self) -> str:
        return (
            f"c{self.candidate_index:03d}"
            f"-a{self.tau_attack:.6f}"
            f"-d{self.tau_drift:.6f}"
            f"-s{self.attack_scale:.6f}"
            f"-r{self.replicate:03d}"
            f"-{self.seed_namespace}"
        )


@dataclass
class _ValidationContext:
    config: dict[str, Any]
    training_config: dict[str, Any]
    validation_subjects: list[int]
    processed_dir: Path
    normalization: Any
    candidates: list[dict[str, object]]


_CONTEXT: _ValidationContext | None = None


def build_validation_tasks(
    candidate_count: int,
    thresholds: list[float],
    scales: list[float],
    replicates: int,
    seed_namespace: str,
) -> list[ValidationTask]:
    return [
        ValidationTask(
            candidate, float(tau_attack), float(tau_drift), float(scale), replicate, seed_namespace
        )
        for candidate in range(candidate_count)
        for tau_attack in thresholds
        for tau_drift in thresholds
        for scale in scales
        for replicate in range(replicates)
    ]


def initialize_validation_worker(
    config_path: str,
    training_config_path: str,
    splits_path: str,
    candidates_path: str,
    processed_dir: str,
    torch_threads: int,
) -> None:
    global _CONTEXT
    if torch_threads <= 0:
        raise ValueError("torch_threads must be positive")
    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)
    splits = load_yaml(Path(splits_path))
    artifact = load_json(Path(candidates_path))
    directory = Path(processed_dir)
    _CONTEXT = _ValidationContext(
        config=load_yaml(Path(config_path)),
        training_config=load_yaml(Path(training_config_path)),
        validation_subjects=[int(value) for value in splits["validation"]],
        processed_dir=directory,
        normalization=load_normalization(directory),
        candidates=artifact["candidates"],
    )


def run_validation_task(task: ValidationTask) -> dict[str, object]:
    if _CONTEXT is None:
        raise RuntimeError("Validation worker was not initialised")
    candidate = AttributionBundle.from_dict(_CONTEXT.candidates[task.candidate_index])
    bundle = AttributionBundle(
        candidate.scaler,
        candidate.model,
        tau_attack=task.tau_attack,
        tau_drift=task.tau_drift,
    )
    seed = derive_seed(
        int(_CONTEXT.config["master_seed"]),
        task.seed_namespace,
        task.replicate,
        task.attack_scale,
    )
    result = run_federated(
        config=_CONTEXT.config,
        training_config=_CONTEXT.training_config,
        processed_dir=_CONTEXT.processed_dir,
        subject_ids=_CONTEXT.validation_subjects,
        normalization=_CONTEXT.normalization,
        run_seed=seed,
        attack_family=str(_CONTEXT.config["event"]["training_attack"]),
        attack_scale=task.attack_scale,
        bundle=bundle,
    )
    return {
        "task_id": task.task_id,
        "task": asdict(task),
        "seed": seed,
        "metrics": result.metrics,
    }


def select_validation_bundle(
    results: list[dict[str, object]], candidates: list[dict[str, object]]
) -> tuple[AttributionBundle, list[dict[str, object]]]:
    grouped: dict[tuple[int, float, float], list[dict[str, float]]] = defaultdict(list)
    for result in results:
        task = result["task"]
        key = (
            int(task["candidate_index"]),
            float(task["tau_attack"]),
            float(task["tau_drift"]),
        )
        grouped[key].append(result["metrics"])

    rows: list[dict[str, object]] = []
    best_key: tuple[float, float, float, int, float, float] | None = None
    best_bundle: AttributionBundle | None = None
    for (candidate_index, tau_attack, tau_drift), run_metrics in sorted(grouped.items()):
        base = AttributionBundle.from_dict(candidates[candidate_index])
        macro_f1 = float(np.mean([row["attribution_macro_f1"] for row in run_metrics]))
        acceptance = float(np.mean([row["poisoning_acceptance"] for row in run_metrics]))
        drift_rejection = float(np.mean([row["drift_to_attack_rejection"] for row in run_metrics]))
        selection_key = (
            -macro_f1,
            acceptance,
            drift_rejection,
            candidate_index,
            tau_attack,
            tau_drift,
        )
        row = {
            "candidate": candidate_index,
            "model_family": base.model.model_family,
            **base.model.selection_parameters(),
            "tau_attack": tau_attack,
            "tau_drift": tau_drift,
            "macro_f1": macro_f1,
            "poisoning_acceptance": acceptance,
            "drift_to_attack_rejection": drift_rejection,
            "runs": len(run_metrics),
        }
        rows.append(row)
        if best_key is None or selection_key < best_key:
            best_key = selection_key
            best_bundle = AttributionBundle(
                base.scaler, base.model, tau_attack=tau_attack, tau_drift=tau_drift
            )
    if best_bundle is None:
        raise ValueError("No completed validation groups are available")
    return best_bundle, rows
