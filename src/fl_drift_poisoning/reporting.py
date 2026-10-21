from __future__ import annotations

from collections.abc import Iterable
from statistics import mean, stdev
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from .metrics import summarize_runs

RUN_METADATA = frozenset({"regime", "attack_family", "scale", "replicate", "seed"})
LEGACY_METRIC_NAMES = {
    "detection_delay_participations": "penalized_detection_latency_score",
}


def attack_scale_definition(attack_family: str) -> str:
    definitions = {
        "inverse_direction": "multiplicative reversal factor a in -a * u",
        "inverse_sign": (
            "mean sign-perturbation factor c in gamma = c * ||b|| / sqrt(d); "
            "not geometry-matched to inverse_direction"
        ),
    }
    try:
        return definitions[attack_family]
    except KeyError as error:
        raise ValueError(f"Unknown attack family: {attack_family}") from error


def metric_rows(rows: Iterable[dict[str, object]]) -> list[dict[str, float]]:
    output: list[dict[str, float]] = []
    for row in rows:
        metrics = {key: float(value) for key, value in row.items() if key not in RUN_METADATA}
        if not metrics:
            raise ValueError("A run row contains no metrics")
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("Run metrics must be finite")
        output.append(metrics)
    if not output:
        raise ValueError("At least one run row is required")
    return output


def long_summary_rows(
    policy: str,
    scope: str,
    rows: list[dict[str, object]],
    confidence: float,
    scale: float | None = None,
) -> list[dict[str, object]]:
    summary = summarize_runs(metric_rows(rows), confidence)
    metrics = summary["metrics"]
    if not isinstance(metrics, dict):
        raise TypeError("Invalid summary metric structure")
    output = []
    for metric, values in sorted(metrics.items()):
        if not isinstance(values, dict):
            raise TypeError("Invalid metric summary structure")
        output.append(
            {
                "policy": policy,
                "scope": scope,
                "scale": "all" if scale is None else scale,
                "metric": LEGACY_METRIC_NAMES.get(metric, metric),
                "mean": float(values["mean"]),
                "ci_low": float(values["ci_low"]),
                "ci_high": float(values["ci_high"]),
                "runs": int(summary["runs"]),
                "confidence": float(summary["confidence"]),
            }
        )
    return output


def rows_at_scale(rows: list[dict[str, object]], scale: float) -> list[dict[str, object]]:
    selected = [row for row in rows if float(row["scale"]) == float(scale)]
    if not selected:
        raise ValueError(f"No rows exist for scale {scale}")
    return selected


def paired_difference(
    left_rows: list[dict[str, object]],
    right_rows: list[dict[str, object]],
    metric: str,
    confidence: float,
) -> dict[str, float | int]:
    def index(rows: list[dict[str, object]]) -> dict[tuple[float, int, int], float]:
        output: dict[tuple[float, int, int], float] = {}
        for row in rows:
            key = (float(row["scale"]), int(row["replicate"]), int(row["seed"]))
            if key in output:
                raise ValueError(f"Duplicate run identifier: {key}")
            value = float(row[metric])
            if not np.isfinite(value):
                raise ValueError("Paired metric values must be finite")
            output[key] = value
        return output

    left = index(left_rows)
    right = index(right_rows)
    if left.keys() != right.keys():
        raise ValueError("Paired policies do not contain identical run identifiers")
    differences = [left[key] - right[key] for key in sorted(left)]
    average = mean(differences)
    if len(differences) == 1:
        half_width = 0.0
    else:
        half_width = student_t.ppf((1.0 + confidence) / 2.0, len(differences) - 1) * (
            stdev(differences) / np.sqrt(len(differences))
        )
    return {
        "mean_difference": float(average),
        "ci_low": float(average - half_width),
        "ci_high": float(average + half_width),
        "runs": len(differences),
        "confidence": confidence,
    }


def stratified_paired_difference(
    left_rows: list[dict[str, object]],
    right_rows: list[dict[str, object]],
    metric: str,
    confidence: float,
) -> dict[str, float | int | str | None]:
    """Equal-weight scale-stratified paired mean and Welch-Satterthwaite interval."""
    scales = sorted({float(row["scale"]) for row in left_rows})
    if scales != sorted({float(row["scale"]) for row in right_rows}):
        raise ValueError("Paired policies do not contain identical scale strata")
    stratum_means: list[float] = []
    variance_terms: list[tuple[float, int]] = []
    total_runs = 0
    for scale in scales:
        left = rows_at_scale(left_rows, scale)
        right = rows_at_scale(right_rows, scale)
        left_index = {(int(row["replicate"]), int(row["seed"])): float(row[metric]) for row in left}
        right_index = {
            (int(row["replicate"]), int(row["seed"])): float(row[metric]) for row in right
        }
        if left_index.keys() != right_index.keys():
            raise ValueError("Paired policies do not contain identical run identifiers")
        differences = [left_index[key] - right_index[key] for key in sorted(left_index)]
        if len(differences) < 2:
            raise ValueError("Each scale stratum requires at least two paired runs")
        stratum_means.append(mean(differences))
        variance_terms.append((stdev(differences) ** 2 / len(differences), len(differences)))
        total_runs += len(differences)
    average = mean(stratum_means)
    stratum_count = len(scales)
    variance = sum(term for term, _ in variance_terms) / (stratum_count**2)
    standard_error = np.sqrt(variance)
    numerator = sum(term for term, _ in variance_terms) ** 2
    denominator = sum(term**2 / (count - 1) for term, count in variance_terms)
    if denominator > 0:
        degrees_of_freedom: float | None = numerator / denominator
        degrees_of_freedom_status = "finite"
        half_width = float(
            student_t.ppf((1.0 + confidence) / 2.0, degrees_of_freedom) * standard_error
        )
    else:
        degrees_of_freedom = None
        degrees_of_freedom_status = "infinite_zero_variance"
        half_width = 0.0
    return {
        "mean_difference": float(average),
        "ci_low": float(average - half_width),
        "ci_high": float(average + half_width),
        "runs": total_runs,
        "strata": stratum_count,
        "degrees_of_freedom": degrees_of_freedom,
        "degrees_of_freedom_status": degrees_of_freedom_status,
        "confidence": confidence,
    }


def find_summary_metric(
    rows: list[dict[str, object]], scope: str, scale: float | str, metric: str
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["scope"] == scope and row["scale"] == scale and row["metric"] == metric
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one summary row for scope={scope}, scale={scale}, metric={metric}"
        )
    return matches[0]
