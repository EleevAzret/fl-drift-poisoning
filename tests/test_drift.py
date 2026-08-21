import numpy as np

from fl_drift_poisoning.drift import rotate_windows, seeded_rotation


def test_seeded_rotation_is_proper_and_norm_preserving() -> None:
    rotation = seeded_rotation(1234, 60.0)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    x = np.array([[[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]]], dtype=np.float32)
    rotated = rotate_windows(x, rotation)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(x, axis=-1))
