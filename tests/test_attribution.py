import numpy as np

from fl_drift_poisoning.attribution import (
    CatBoostAttribution,
    RawFeatureRecord,
    RobustFeatureScaler,
    SumToZeroSoftmax,
    attribution_model_from_dict,
    threshold_predictions,
)


def records() -> list[RawFeatureRecord]:
    output = []
    for label, center in enumerate((0.1, 1.0, 3.0)):
        for index in range(12):
            output.append(
                RawFeatureRecord(
                    client_id=index,
                    round_index=index + 1,
                    update_norm=center + index * 0.001,
                    reference_disagreement=center / 4,
                    temporal_disagreement=center / 5,
                    history_available=True,
                    oracle_label=label,
                )
            )
    return output


def test_scaler_and_sum_to_zero_classifier() -> None:
    training = records()
    scaler = RobustFeatureScaler.fit(
        training,
        epsilon_norm_floor=1e-12,
        epsilon_scale=1e-6,
        clip=5.0,
        minimum_temporal_values=10,
    )
    x = scaler.transform(training)
    y = np.asarray([record.oracle_label for record in training])
    model = SumToZeroSoftmax(1e-3, 1e-12, 1e-6, 1000).fit(x, y)
    np.testing.assert_allclose(model.coefficients.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(model.intercepts.sum(), 0.0, atol=1e-12)
    probabilities = model.predict_proba(x)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    predictions = threshold_predictions(probabilities, 0.5, 0.5)
    assert np.mean(predictions == y) > 0.9


def test_unavailable_temporal_feature_is_zero_with_indicator() -> None:
    training = records()
    scaler = RobustFeatureScaler.fit(
        training,
        epsilon_norm_floor=1e-12,
        epsilon_scale=1e-6,
        clip=5.0,
        minimum_temporal_values=10,
    )
    unavailable = RawFeatureRecord(1, 1, 1.0, 0.2, None, False, 0)
    transformed = scaler.transform_one(unavailable)
    np.testing.assert_allclose(transformed[-2:], [0.0, 0.0])


def test_catboost_round_trip_preserves_probability_columns() -> None:
    training = records()
    scaler = RobustFeatureScaler.fit(
        training,
        epsilon_norm_floor=1e-12,
        epsilon_scale=1e-6,
        clip=5.0,
        minimum_temporal_values=10,
    )
    x = scaler.transform(training)
    y = np.asarray([record.oracle_label for record in training])
    model = CatBoostAttribution(
        {
            "loss_function": "MultiClass",
            "iterations": 5,
            "learning_rate": 0.05,
            "depth": 3,
            "l2_leaf_reg": 3.0,
            "random_seed": 1,
            "task_type": "CPU",
            "thread_count": 1,
            "allow_writing_files": False,
            "verbose": False,
            "use_best_model": False,
        }
    ).fit(x, y)

    restored = attribution_model_from_dict(model.to_dict())

    assert restored.model_family == "catboost"
    np.testing.assert_allclose(restored.predict_proba(x), model.predict_proba(x))
    np.testing.assert_allclose(restored.predict_proba(x).sum(axis=1), 1.0)
