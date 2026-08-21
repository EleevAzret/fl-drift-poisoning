from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when an experiment configuration violates the protocol."""


FROZEN_MODEL = {
    "input_channels": 3,
    "classes": 5,
    "conv1_channels": 32,
    "conv1_kernel": 5,
    "pool_kernel": 2,
    "conv2_channels": 64,
    "conv2_kernel": 3,
    "padding": "same",
    "activation": "relu",
    "initialization": "pytorch_default",
}

FROZEN_LOCAL_TRAINING = {
    "optimizer": "adam",
    "learning_rate": 0.001,
    "local_steps": 10,
    "batch_size": 6,
    "reset_optimizer_each_participation": True,
    "loss": "cross_entropy",
}


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name} must be a mapping")
    return value


def _positive(value: object, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"{name} must be positive") from error
    if number <= 0:
        raise ConfigurationError(f"{name} must be positive")
    return number


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected a mapping in {path}")
    return value


def validate_config(
    config: dict[str, Any],
    splits: dict[str, Any],
    training_config: dict[str, Any] | None = None,
) -> None:
    """Fail fast when a configuration diverges from the implemented frozen protocol."""
    if config.get("schema_version") != 2:
        raise ConfigurationError("The experiment schema_version must be 2")

    data = _mapping(config.get("data"), "data")
    fed = _mapping(config.get("federated"), "federated")
    event = _mapping(config.get("event"), "event")
    attribution = _mapping(config.get("attribution"), "attribution")
    reps = _mapping(config.get("replicates"), "replicates")
    reporting = _mapping(config.get("reporting"), "reporting")
    execution = _mapping(config.get("execution"), "execution")

    if data["window_samples"] <= 0 or data["stride_samples"] <= 0:
        raise ConfigurationError("Window and stride must be positive")
    if not 0.0 < data["stream_fraction"] < 1.0:
        raise ConfigurationError("stream_fraction must lie strictly between zero and one")
    if list(data["activities"]) != ["A", "B", "C", "D", "E"]:
        raise ConfigurationError("The core protocol requires activity codes A--E in order")
    if data["timestamp_unit"] != "nanoseconds":
        raise ConfigurationError("The WISDM parser expects nanosecond timestamps")
    for field in ("sampling_hz", "max_gap_seconds", "normalization_std_floor"):
        _positive(data[field], f"data.{field}")
    if data.get("no_window_crosses_split_boundary") is not True:
        raise ConfigurationError("no_window_crosses_split_boundary must be true")
    if not isinstance(data.get("raw_glob"), str) or not data["raw_glob"]:
        raise ConfigurationError("data.raw_glob must be a non-empty string")

    subject_min, subject_max = (int(value) for value in data["expected_subject_id_range"])
    expected_ids = set(range(subject_min, subject_max + 1))
    exclusions = data.get("excluded_subjects", [])
    excluded_ids = [int(item["id"]) for item in exclusions]
    if len(excluded_ids) != len(set(excluded_ids)):
        raise ConfigurationError("Excluded subject identifiers must be unique")
    if not set(excluded_ids).issubset(expected_ids):
        raise ConfigurationError("Excluded subjects must lie in the expected subject range")

    group_total = fed["drift_clients"] + fed["attack_clients"] + fed["normal_clients"]
    selected_total = fed["selected_drift"] + fed["selected_attack"] + fed["selected_normal"]
    for field in (
        "rounds",
        "clients_per_run",
        "clients_per_round",
        "drift_clients",
        "attack_clients",
        "normal_clients",
        "count_cap",
    ):
        _positive(fed[field], f"federated.{field}")
    for role in ("drift", "attack", "normal"):
        selected = int(fed[f"selected_{role}"])
        available = int(fed[f"{role}_clients"])
        if selected < 0 or selected > available:
            raise ConfigurationError(f"selected_{role} must lie between zero and {available}")
    if group_total != fed["clients_per_run"]:
        raise ConfigurationError("Client roles do not sum to clients_per_run")
    if selected_total != fed["clients_per_round"]:
        raise ConfigurationError("Selected roles do not sum to clients_per_round")

    onset = int(event["onset_round"])
    last_attack = int(event["last_attack_round"])
    if not 1 <= onset <= last_attack <= int(fed["rounds"]):
        raise ConfigurationError("event rounds must satisfy 1 <= onset <= last_attack <= rounds")
    _positive(event["drift_label_participations"], "event.drift_label_participations")
    rotation = _positive(event["rotation_degrees"], "event.rotation_degrees")
    if rotation >= 180:
        raise ConfigurationError("event.rotation_degrees must be below 180")
    scales = [float(value) for value in event["attack_scales"]]
    if not scales or any(value < 0 for value in scales) or scales != sorted(set(scales)):
        raise ConfigurationError("attack scales must be unique, sorted, and nonnegative")
    allowed_attacks = {"inverse_direction", "inverse_sign"}
    if (
        event.get("training_attack") not in allowed_attacks
        or event.get("held_out_attack") not in allowed_attacks
    ):
        raise ConfigurationError("attack family identifiers are not implemented")
    if event["training_attack"] == event["held_out_attack"]:
        raise ConfigurationError("training and held-out attack families must differ")

    history_size = int(attribution["history_size"])
    minimum_history = int(attribution["minimum_history"])
    if history_size <= 0 or not 1 <= minimum_history <= history_size:
        raise ConfigurationError("attribution history bounds are invalid")
    for field in (
        "minimum_temporal_training_values",
        "clip",
        "epsilon_norm_floor",
        "epsilon_cosine_factor",
        "epsilon_scale",
        "optimizer_function_tolerance",
        "optimizer_gradient_tolerance",
        "optimizer_max_iterations",
    ):
        _positive(attribution[field], f"attribution.{field}")
    lambdas = [float(value) for value in attribution["lambdas"]]
    if not lambdas or any(value <= 0 for value in lambdas):
        raise ConfigurationError("attribution lambdas must be positive")
    thresholds = [float(value) for value in attribution["thresholds"]]
    if (
        not thresholds
        or any(not 0 <= value <= 1 for value in thresholds)
        or thresholds != sorted(set(thresholds))
    ):
        raise ConfigurationError("thresholds must be unique, sorted, and lie in [0, 1]")
    if attribution.get("optimizer") != "L-BFGS-B":
        raise ConfigurationError("The attribution optimizer must be L-BFGS-B")

    all_ids: list[int] = []
    for split_name in ("train", "validation", "test"):
        ids = splits.get(split_name)
        if not isinstance(ids, list) or len(ids) != fed["clients_per_run"]:
            raise ConfigurationError(
                f"Split {split_name!r} must contain {fed['clients_per_run']} subjects"
            )
        all_ids.extend(int(subject_id) for subject_id in ids)
    if len(all_ids) != len(set(all_ids)):
        raise ConfigurationError("Subject splits must be disjoint")
    if set(all_ids).intersection(excluded_ids):
        raise ConfigurationError("Excluded subjects cannot occur in a model split")
    if set(all_ids).union(excluded_ids) != expected_ids:
        raise ConfigurationError("Splits and exclusions must cover the expected subject range")
    if any(int(reps[name]) <= 0 for name in ("training", "validation", "test")):
        raise ConfigurationError("Replicate counts must be positive")

    confidence = float(reporting["confidence_level"])
    if not 0 < confidence < 1:
        raise ConfigurationError("reporting confidence_level must lie between zero and one")
    if reporting.get("interval") != "student_t":
        raise ConfigurationError("reporting interval must be student_t")
    if reporting.get("primary_metric") != "attribution_macro_f1":
        raise ConfigurationError("The primary metric must be attribution_macro_f1")
    if reporting.get("tie_breakers") != [
        "poisoning_acceptance",
        "drift_to_attack_rejection",
    ]:
        raise ConfigurationError("The reporting tie breakers do not match model selection")
    _positive(execution["validation_workers"], "execution.validation_workers")
    _positive(execution["torch_threads_per_worker"], "execution.torch_threads_per_worker")
    if not isinstance(execution.get("checkpoint_fsync"), bool):
        raise ConfigurationError("execution.checkpoint_fsync must be boolean")

    if training_config is None:
        return
    model = _mapping(training_config.get("model"), "model")
    local = _mapping(training_config.get("local_training"), "local_training")
    if model != FROZEN_MODEL:
        raise ConfigurationError("The frozen model description does not match CompactCNN")
    if local != FROZEN_LOCAL_TRAINING:
        raise ConfigurationError("The frozen local training description is not implemented")
    if int(fed["count_cap"]) != int(local["batch_size"]):
        raise ConfigurationError("federated.count_cap must equal the local training batch size")
