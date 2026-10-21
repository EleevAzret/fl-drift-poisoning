import numpy as np
import pytest

from fl_drift_poisoning.reporting import (
    attack_scale_definition,
    long_summary_rows,
    metric_rows,
    paired_difference,
    rows_at_scale,
    stratified_paired_difference,
)


def runs() -> list[dict[str, object]]:
    return [
        {"scale": 0.25, "replicate": 0, "seed": 10, "score": 0.4},
        {"scale": 0.25, "replicate": 1, "seed": 11, "score": 0.6},
        {"scale": 0.50, "replicate": 0, "seed": 12, "score": 0.8},
    ]


def test_metric_rows_and_long_summary_exclude_run_metadata() -> None:
    values = metric_rows(runs())
    assert values == [{"score": 0.4}, {"score": 0.6}, {"score": 0.8}]
    summary = long_summary_rows("method", "test", runs(), 0.95)
    assert len(summary) == 1
    assert summary[0]["metric"] == "score"
    assert summary[0]["runs"] == 3
    np.testing.assert_allclose(summary[0]["mean"], 0.6)


def test_scale_selection_and_paired_difference() -> None:
    left = rows_at_scale(runs(), 0.25)
    right = [dict(row, score=float(row["score"]) - 0.1) for row in left]
    result = paired_difference(left, right, "score", 0.95)
    np.testing.assert_allclose(result["mean_difference"], 0.1)
    np.testing.assert_allclose(result["ci_low"], 0.1)
    np.testing.assert_allclose(result["ci_high"], 0.1)
    assert result["runs"] == 2


def test_reporting_rejects_invalid_or_unpaired_rows() -> None:
    with pytest.raises(ValueError, match="finite"):
        metric_rows([{"scale": 1.0, "replicate": 0, "seed": 1, "score": np.nan}])
    with pytest.raises(ValueError, match="identical"):
        paired_difference(runs()[:1], runs()[1:2], "score", 0.95)


def test_long_summary_uses_the_explicit_name_for_legacy_penalized_delay() -> None:
    rows = [
        {
            "scale": 0.25,
            "replicate": 0,
            "seed": 10,
            "detection_delay_participations": 4.0,
        }
    ]

    summary = long_summary_rows("method", "test", rows, 0.95)

    assert summary[0]["metric"] == "penalized_detection_latency_score"


def test_attack_scale_definitions_are_explicitly_family_specific() -> None:
    direction = attack_scale_definition("inverse_direction")
    sign_perturbation = attack_scale_definition("inverse_sign")

    assert "-a * u" in direction
    assert "gamma" in sign_perturbation
    assert "not geometry-matched" in sign_perturbation
    assert direction != sign_perturbation


def test_stratified_paired_difference_equal_weights_scales() -> None:
    left = [
        {"scale": scale, "replicate": replicate, "seed": replicate, "score": value}
        for scale, values in ((0.25, (0.4, 0.6)), (1.0, (0.7, 0.9)))
        for replicate, value in enumerate(values)
    ]
    right = [
        dict(row, score=float(row["score"]) - (0.1 if row["scale"] == 0.25 else 0.3))
        for row in left
    ]

    result = stratified_paired_difference(left, right, "score", 0.95)

    np.testing.assert_allclose(result["mean_difference"], 0.2)
    assert result["strata"] == 2
    assert result["runs"] == 4


def test_stratified_paired_difference_represents_zero_variance_with_strict_json() -> None:
    left = [
        {"scale": scale, "replicate": replicate, "seed": replicate, "score": 0.5}
        for scale in (0.25, 1.0)
        for replicate in range(2)
    ]
    right = [dict(row) for row in left]

    result = stratified_paired_difference(left, right, "score", 0.95)

    assert result["mean_difference"] == 0.0
    assert result["ci_low"] == 0.0
    assert result["ci_high"] == 0.0
    assert result["degrees_of_freedom"] is None
    assert result["degrees_of_freedom_status"] == "infinite_zero_variance"
