import numpy as np

from fl_drift_poisoning.attribution import RobustFeatureScaler, SumToZeroSoftmax
from fl_drift_poisoning.experiment import AttributionBundle
from fl_drift_poisoning.validation import build_validation_tasks, select_validation_bundle


def candidate() -> dict[str, object]:
    scaler = RobustFeatureScaler(1.0, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1e-6, 5.0, False)
    model = SumToZeroSoftmax(1e-3, 1e-12, 1e-6, 100)
    model.coefficients = np.zeros((3, 2))
    model.intercepts = np.zeros(3)
    return AttributionBundle(scaler, model, 0.5, 0.5).to_dict()


def test_validation_tasks_are_unique_and_complete() -> None:
    tasks = build_validation_tasks(2, [0.3, 0.5], [0.25, 1.0], 3, "validation")
    assert len(tasks) == 2 * 2 * 2 * 2 * 3
    assert len({task.task_id for task in tasks}) == len(tasks)


def test_validation_selection_uses_prespecified_tie_breakers() -> None:
    results = [
        {
            "task_id": f"task-{index}",
            "task": {
                "candidate_index": 0,
                "tau_attack": threshold,
                "tau_drift": 0.3,
                "attack_scale": 0.25,
                "replicate": 0,
                "seed_namespace": "validation",
            },
            "metrics": {
                "attribution_macro_f1": 0.8,
                "poisoning_acceptance": acceptance,
                "drift_to_attack_rejection": 0.0,
            },
        }
        for index, (threshold, acceptance) in enumerate(((0.3, 0.2), (0.5, 0.1)))
    ]
    selected, rows = select_validation_bundle(results, [candidate()])
    assert len(rows) == 2
    assert selected.tau_attack == 0.5
