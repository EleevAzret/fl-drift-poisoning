import numpy as np

from fl_drift_poisoning.federated import (
    BalancedParticipation,
    aggregate,
    aggregate_coordinate_median,
    assign_roles,
)


def test_capped_fedavg_and_rejection() -> None:
    global_vector = np.zeros(2)
    updates = {1: np.array([1.0, 0.0]), 2: np.array([3.0, 2.0])}
    result = aggregate(global_vector, updates, {1: 100, 2: 2}, {1, 2}, count_cap=6)
    np.testing.assert_allclose(result, 0.75 * updates[1] + 0.25 * updates[2])
    rejected = aggregate(global_vector, updates, {1: 6, 2: 6}, {1}, count_cap=6)
    np.testing.assert_allclose(rejected, updates[1])


def test_coordinate_median() -> None:
    updates = {
        1: np.array([0.0, 10.0]),
        2: np.array([1.0, 11.0]),
        3: np.array([100.0, 12.0]),
    }
    np.testing.assert_allclose(aggregate_coordinate_median(np.zeros(2), updates), [1.0, 11.0])


def test_roles_and_participation_follow_configuration_counts() -> None:
    roles = assign_roles(list(range(16)), seed=8, drift_count=4, attack_count=4)
    assert (len(roles.drift), len(roles.attack), len(roles.normal)) == (4, 4, 8)
    schedule = BalancedParticipation(roles, seed=9, selected={"drift": 2, "attack": 2, "normal": 6})
    selected = set(schedule.round())
    assert len(selected.intersection(roles.drift)) == 2
    assert len(selected.intersection(roles.attack)) == 2
    assert len(selected.intersection(roles.normal)) == 6
    for _ in range(49):
        schedule.round()
    for role_counts in schedule.participations.values():
        assert max(role_counts.values()) - min(role_counts.values()) <= 1
