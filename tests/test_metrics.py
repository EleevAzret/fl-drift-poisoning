import numpy as np

from fl_drift_poisoning.metrics import attribution_metrics, summarize_runs


def test_metric_denominators_and_right_censoring() -> None:
    # Client 10 is detected on its second D-labelled participation; client 11 is not detected.
    oracle = np.array([1, 1, 1, 1, 2, 0])
    predicted = np.array([0, 1, 0, 0, 0, 0])
    clients = np.array([10, 10, 11, 11, 20, 30])
    result = attribution_metrics(
        oracle,
        predicted,
        clients,
        drift_clients=(10, 11),
        drift_label_participations=3,
        abstained_rounds=1,
        total_rounds=10,
    )
    assert result["poisoning_acceptance"] == 1.0
    assert result["drift_to_attack_rejection"] == 0.0
    # Mean of an observed zero-based delay of 1 and the non-detection penalty L_D + 1 = 4.
    assert result["penalized_detection_latency_score"] == 2.5
    assert "detection_delay_participations" not in result
    assert result["abstention"] == 0.1
    assert result["empty_round_fraction"] == 0.1
    assert np.isclose(result["attribution_f1_normal"], 1 / 3)
    assert result["attribution_f1_drift"] == 0.4
    assert result["attribution_f1_attack"] == 0.0
    assert result["confusion_true_normal_pred_normal"] == 1.0
    assert result["confusion_true_drift_pred_normal"] == 0.75
    assert result["confusion_true_attack_pred_normal"] == 1.0


def test_student_t_summary_contains_run_level_interval() -> None:
    summary = summarize_runs([{"score": 0.2}, {"score": 0.4}, {"score": 0.6}])
    score = summary["metrics"]["score"]
    assert np.isclose(score["mean"], 0.4)
    assert score["ci_low"] < score["mean"] < score["ci_high"]
