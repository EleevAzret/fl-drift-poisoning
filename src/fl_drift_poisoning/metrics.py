from __future__ import annotations

from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as student_t

from .federated import LABEL_ATTACK, LABEL_DRIFT


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[int, ...]) -> float:
    scores: list[float] = []
    for label in labels:
        true_positive = int(np.sum((y_true == label) & (y_pred == label)))
        false_positive = int(np.sum((y_true != label) & (y_pred == label)))
        false_negative = int(np.sum((y_true == label) & (y_pred != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def class_f1(y_true: np.ndarray, y_pred: np.ndarray, label: int) -> float:
    true_positive = int(np.sum((y_true == label) & (y_pred == label)))
    false_positive = int(np.sum((y_true != label) & (y_pred == label)))
    false_negative = int(np.sum((y_true == label) & (y_pred != label)))
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else 2 * true_positive / denominator


def attribution_metrics(
    oracle: np.ndarray,
    predicted: np.ndarray,
    client_ids: np.ndarray,
    drift_clients: tuple[int, ...],
    drift_label_participations: int,
    abstained_rounds: int,
    total_rounds: int,
) -> dict[str, float]:
    attack_mask = oracle == LABEL_ATTACK
    drift_mask = oracle == LABEL_DRIFT
    metrics = {
        "attribution_macro_f1": macro_f1(oracle, predicted, (0, 1, 2)),
        "poisoning_acceptance": float(np.mean(predicted[attack_mask] != LABEL_ATTACK))
        if np.any(attack_mask)
        else 0.0,
        "drift_to_attack_rejection": float(np.mean(predicted[drift_mask] == LABEL_ATTACK))
        if np.any(drift_mask)
        else 0.0,
        "abstention": abstained_rounds / total_rounds,
        "empty_round_fraction": abstained_rounds / total_rounds,
    }
    label_names = {0: "normal", 1: "drift", 2: "attack"}
    for label, name in label_names.items():
        metrics[f"attribution_f1_{name}"] = class_f1(oracle, predicted, label)
        true_mask = oracle == label
        if not np.any(true_mask):
            raise ValueError(f"Attribution run contains no oracle class {name}")
        for predicted_label, predicted_name in label_names.items():
            metrics[f"confusion_true_{name}_pred_{predicted_name}"] = float(
                np.mean(predicted[true_mask] == predicted_label)
            )
    delays: list[float] = []
    for client_id in drift_clients:
        mask = (client_ids == client_id) & (oracle == LABEL_DRIFT)
        client_predictions = predicted[mask]
        positions = np.flatnonzero(client_predictions == LABEL_DRIFT)
        # Non-detection is encoded as a fixed penalty; this is not a censoring-aware mean delay.
        delays.append(float(positions[0]) if len(positions) else drift_label_participations + 1.0)
    metrics["penalized_detection_latency_score"] = float(np.mean(delays))
    return metrics


def summarize_runs(rows: list[dict[str, float]], confidence: float = 0.95) -> dict[str, object]:
    if not rows:
        raise ValueError("At least one result row is required")
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            grouped[key].append(float(value))
    summary: dict[str, object] = {"runs": len(rows), "confidence": confidence, "metrics": {}}
    for key, values in grouped.items():
        average = mean(values)
        if len(values) == 1:
            half_width = 0.0
        else:
            half_width = student_t.ppf((1.0 + confidence) / 2.0, len(values) - 1) * (
                stdev(values) / np.sqrt(len(values))
            )
        summary["metrics"][key] = {
            "mean": average,
            "ci_low": average - half_width,
            "ci_high": average + half_width,
        }
    return summary
