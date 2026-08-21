from copy import deepcopy
from pathlib import Path

import numpy as np

from fl_drift_poisoning.config import load_yaml
from fl_drift_poisoning.data import Normalization, SubjectWindows, save_subject
from fl_drift_poisoning.experiment import run_federated


def test_one_round_federated_smoke(tmp_path) -> None:
    root = Path(__file__).parents[1]
    config = deepcopy(load_yaml(root / "configs/experiment.yaml"))
    training = load_yaml(root / "configs/training.yaml")
    config["federated"]["rounds"] = 1
    config["event"]["onset_round"] = 1
    config["event"]["last_attack_round"] = 1

    rng = np.random.default_rng(9)
    subject_ids = list(range(1600, 1616))
    for subject_id in subject_ids:
        stream_y = np.repeat(np.arange(5), 3)
        evaluation_y = np.repeat(np.arange(5), 1)
        windows = SubjectWindows(
            rng.normal(size=(15, 100, 3)).astype(np.float32),
            stream_y,
            rng.normal(size=(5, 100, 3)).astype(np.float32),
            evaluation_y,
        )
        save_subject(tmp_path / f"subject_{subject_id}.npz", windows)

    result = run_federated(
        config=config,
        training_config=training,
        processed_dir=tmp_path,
        subject_ids=subject_ids,
        normalization=Normalization(np.zeros(3), np.ones(3)),
        run_seed=123,
        attack_family="inverse_direction",
        attack_scale=0.5,
        bundle=None,
        aggregation_policy="fedavg",
    )
    assert len(result.records) == 10
    assert set(result.roles) == {"drift", "attack", "normal"}
    assert 0.0 <= result.metrics["post_drift_activity_macro_f1"] <= 1.0
