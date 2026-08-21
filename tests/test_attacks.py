import numpy as np

from fl_drift_poisoning.attacks import inverse_direction, inverse_sign


def test_inverse_direction_has_opposite_direction_and_requested_scale() -> None:
    update = np.array([1.0, -2.0, 3.0])
    attacked = inverse_direction(update, 0.5)
    np.testing.assert_allclose(attacked, -0.5 * update)
    assert np.dot(update, attacked) < 0


def test_inverse_sign_matches_prespecified_definition() -> None:
    updates = [np.array([2.0, -1.0, 0.0]), np.array([0.0, -3.0, 2.0])]
    output = inverse_sign(updates, 0.5)
    mean = np.mean(updates, axis=0)
    gamma = 0.5 * np.linalg.norm(mean) / np.sqrt(mean.size)
    expected = mean - gamma * np.sign(mean)
    np.testing.assert_allclose(output[0], expected)
    np.testing.assert_allclose(output[1], expected)
