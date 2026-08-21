import numpy as np

from fl_drift_poisoning.model import CompactCNN, load_vector, local_update, state_to_vector


def test_local_update_shape_and_round_trip() -> None:
    model = CompactCNN()
    before = state_to_vector(model)
    x = np.random.default_rng(1).normal(size=(6, 100, 3)).astype(np.float32)
    y = np.arange(6) % 5
    update = local_update(model, x, y, learning_rate=1e-3, local_steps=2)
    assert update.shape == before.shape
    assert np.all(np.isfinite(update))
    load_vector(model, before + update)
    np.testing.assert_allclose(state_to_vector(model), before + update, rtol=1e-5, atol=1e-7)
