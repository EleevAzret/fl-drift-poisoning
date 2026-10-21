from copy import deepcopy
from pathlib import Path

import pytest

from fl_drift_poisoning.config import (
    ConfigurationError,
    load_yaml,
    validate_config,
    validate_extension_config,
)

ROOT = Path(__file__).parents[1]


def test_prespecified_configuration_is_valid() -> None:
    config = load_yaml(ROOT / "configs/experiment.yaml")
    splits = load_yaml(ROOT / "configs/splits.yaml")
    training = load_yaml(ROOT / "configs/training.yaml")
    validate_config(config, splits, training)
    assert config["federated"]["clients_per_run"] == 16
    assert {item["id"] for item in config["data"]["excluded_subjects"]} == {
        1609,
        1616,
        1642,
    }
    assert len(set(splits["train"] + splits["validation"] + splits["test"])) == 48
    validate_extension_config(load_yaml(ROOT / "configs/extension.yaml"), config, splits)


def protocol() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    return (
        load_yaml(ROOT / "configs/experiment.yaml"),
        load_yaml(ROOT / "configs/splits.yaml"),
        load_yaml(ROOT / "configs/training.yaml"),
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda c: c["event"].update(onset_round=0), "event rounds"),
        (lambda c: c["event"].update(last_attack_round=51), "event rounds"),
        (lambda c: c["federated"].update(selected_attack=5), "selected_attack"),
        (lambda c: c["attribution"].update(thresholds=[0.2, 1.1]), "thresholds"),
        (lambda c: c["event"].update(training_attack="unknown"), "attack family"),
        (lambda c: c["reporting"].update(interval="bootstrap"), "reporting interval"),
    ],
)
def test_invalid_experiment_protocol_fails_fast(mutation, message: str) -> None:
    config, splits, training = protocol()
    invalid = deepcopy(config)
    mutation(invalid)

    with pytest.raises(ConfigurationError, match=message):
        validate_config(invalid, splits, training)


def test_frozen_model_description_cannot_silently_diverge_from_code() -> None:
    config, splits, training = protocol()
    invalid = deepcopy(training)
    invalid["model"]["conv1_channels"] = 16

    with pytest.raises(ConfigurationError, match="frozen model"):
        validate_config(config, splits, invalid)


@pytest.mark.parametrize(
    ("field", "value"),
    [("optimizer", "sgd"), ("learning_rate", 0), ("local_steps", 0), ("batch_size", 0)],
)
def test_invalid_local_training_protocol_fails_fast(field: str, value: object) -> None:
    config, splits, training = protocol()
    invalid = deepcopy(training)
    invalid["local_training"][field] = value

    with pytest.raises(ConfigurationError, match="local training"):
        validate_config(config, splits, invalid)
