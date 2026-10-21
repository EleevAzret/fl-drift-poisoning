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


def validate_extension_config(
    extension: dict[str, Any], experiment: dict[str, Any], splits: dict[str, Any]
) -> None:
    """Validate the locked post-hoc CatBoost and Test-ID extension protocol."""
    if extension.get("schema_version") != 1:
        raise ConfigurationError("The extension schema_version must be 1")
    if extension.get("status") != "post_hoc_locked_before_extension_test":
        raise ConfigurationError("The extension must be explicitly marked as locked post-hoc work")
    if extension.get("output_root") != "artifacts/v0.3":
        raise ConfigurationError("Extension outputs must be isolated under artifacts/v0.3")

    source = _mapping(extension.get("source_release"), "source_release")
    if source.get("version") != "0.2.0" or source.get("doi") != "10.5281/zenodo.22114709":
        raise ConfigurationError("The extension must identify the frozen 0.2.0 source release")
    artifacts = _mapping(extension.get("source_artifacts"), "source_artifacts")
    for name in (
        "training_candidates",
        "training_features",
        "logistic_bundle",
        "processed_manifest",
        "frozen_test_results",
    ):
        artifact = _mapping(artifacts.get(name), f"source_artifacts.{name}")
        if not isinstance(artifact.get("path"), str) or not artifact["path"]:
            raise ConfigurationError(f"source_artifacts.{name}.path must be non-empty")
        digest = artifact.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ConfigurationError(f"source_artifacts.{name}.sha256 must be a SHA-256 digest")

    catboost = _mapping(extension.get("catboost"), "catboost")
    if catboost.get("version") != "1.2.10":
        raise ConfigurationError("CatBoost version must be pinned to 1.2.10")
    if catboost.get("loss_function") != "MultiClass":
        raise ConfigurationError("CatBoost loss_function must be MultiClass")
    if int(catboost.get("iterations", 0)) != 300:
        raise ConfigurationError("CatBoost iterations must be frozen at 300")
    if float(catboost.get("learning_rate", 0.0)) != 0.05:
        raise ConfigurationError("CatBoost learning_rate must be frozen at 0.05")
    if [int(value) for value in catboost.get("depths", [])] != [3, 5]:
        raise ConfigurationError("CatBoost depths must be [3, 5]")
    if [float(value) for value in catboost.get("l2_leaf_regs", [])] != [3.0, 10.0]:
        raise ConfigurationError("CatBoost l2_leaf_regs must be [3, 10]")
    if catboost.get("task_type") != "CPU" or int(catboost.get("thread_count", 0)) != 1:
        raise ConfigurationError("CatBoost must use CPU with one training thread")
    if catboost.get("allow_writing_files") is not False:
        raise ConfigurationError("CatBoost allow_writing_files must be false")
    if catboost.get("use_class_weights") is not False:
        raise ConfigurationError("CatBoost class weighting must remain disabled")
    if catboost.get("use_best_model") is not False:
        raise ConfigurationError("CatBoost use_best_model must be false")
    if catboost.get("early_stopping") != "none" or catboost.get("eval_set") != "none":
        raise ConfigurationError("CatBoost early stopping and eval_set must remain disabled")
    if catboost.get("expected_class_order") != [0, 1, 2]:
        raise ConfigurationError("CatBoost class order must be [0, 1, 2]")
    if not isinstance(catboost.get("random_seed"), int):
        raise ConfigurationError("CatBoost random_seed must be an integer")

    validation = _mapping(extension.get("validation"), "validation")
    if validation.get("attack_family") != experiment["event"]["training_attack"]:
        raise ConfigurationError("Extension validation must use the training attack family")
    if validation.get("selection_rule") != experiment["reporting"]["primary_metric"]:
        raise ConfigurationError("Extension validation must preserve the primary selection metric")
    if validation.get("tie_breakers") != experiment["reporting"]["tie_breakers"]:
        raise ConfigurationError("Extension validation must preserve the tie breakers")

    test = _mapping(extension.get("test"), "test")
    regimes = _mapping(test.get("regimes"), "test.regimes")
    expected_regimes = {
        "test_inverse_direction": experiment["event"]["training_attack"],
        "test_inverse_sign": experiment["event"]["held_out_attack"],
    }
    if regimes != expected_regimes:
        raise ConfigurationError("Test-ID and Test-IS attack families are not frozen correctly")
    if test.get("subject_split") != "test" or not splits.get("test"):
        raise ConfigurationError("Both extension regimes must use the frozen test subjects")
    if test.get("seed_namespace") != "test":
        raise ConfigurationError("Extension tests must preserve the original paired test seeds")
    if test.get("numeric_scales_geometry_matched") is not False:
        raise ConfigurationError(
            "Cross-family numeric scales must not be declared geometry-matched"
        )
    analysis = _mapping(extension.get("analysis"), "analysis")
    if analysis.get("arms") != [
        "fixed_fedavg_trace_attribution",
        "closed_loop_filtering_policy",
    ]:
        raise ConfigurationError("The extension must preserve both analysis arms")
    primary = _mapping(analysis.get("primary_estimand"), "analysis.primary_estimand")
    if primary != {
        "arm": "fixed_fedavg_trace_attribution",
        "regime": "test_inverse_sign",
        "metric": "attribution_macro_f1",
        "contrast": "catboost_minus_logistic_regression",
    }:
        raise ConfigurationError("The extension primary estimand has changed")
