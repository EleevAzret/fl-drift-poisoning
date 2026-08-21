from __future__ import annotations

import numpy as np


def seeded_rotation(seed: int, degrees: float) -> np.ndarray:
    """Return a reproducible proper 3-D rotation using Rodrigues' formula."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    radians = np.deg2rad(degrees)
    rotation = np.eye(3) + np.sin(radians) * skew + (1.0 - np.cos(radians)) * (skew @ skew)
    return rotation.astype(np.float32)


def rotate_windows(x: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    if x.shape[-1] != 3 or rotation.shape != (3, 3):
        raise ValueError("Rotation requires three-axis windows and a 3 x 3 matrix")
    return (x @ rotation.T).astype(np.float32)
