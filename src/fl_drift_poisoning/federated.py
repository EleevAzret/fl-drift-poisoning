from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LABEL_NORMAL = 0
LABEL_DRIFT = 1
LABEL_ATTACK = 2
LABEL_NAMES = ("N", "D", "A")


@dataclass(frozen=True)
class ClientRoles:
    drift: tuple[int, ...]
    attack: tuple[int, ...]
    normal: tuple[int, ...]


def assign_roles(
    subject_ids: list[int], seed: int, drift_count: int, attack_count: int
) -> ClientRoles:
    if drift_count < 0 or attack_count < 0 or drift_count + attack_count > len(subject_ids):
        raise ValueError("Invalid client-role counts")
    shuffled = np.random.default_rng(seed).permutation(subject_ids).tolist()
    attack_end = drift_count + attack_count
    return ClientRoles(
        tuple(shuffled[:drift_count]),
        tuple(shuffled[drift_count:attack_end]),
        tuple(shuffled[attack_end:]),
    )


class BalancedParticipation:
    """Role-stratified participation balanced to within one selection per role."""

    def __init__(
        self, roles: ClientRoles, seed: int, selected: dict[str, int] | None = None
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.groups = {
            "drift": tuple(roles.drift),
            "attack": tuple(roles.attack),
            "normal": tuple(roles.normal),
        }
        self.selected = selected or {"drift": 2, "attack": 2, "normal": 6}
        if set(self.selected) != set(self.groups):
            raise ValueError("Participation counts must be defined for every role")
        self.participations = {
            name: {client_id: 0 for client_id in group} for name, group in self.groups.items()
        }

    def _take(self, name: str, count: int) -> list[int]:
        group = self.groups[name]
        if count > len(group):
            raise ValueError("Cannot select more clients than a role contains")
        tie_order = self.rng.permutation(group).tolist()
        rank = {client_id: index for index, client_id in enumerate(tie_order)}
        chosen = sorted(
            group,
            key=lambda client_id: (self.participations[name][client_id], rank[client_id]),
        )[:count]
        for client_id in chosen:
            self.participations[name][client_id] += 1
        return chosen

    def round(self) -> list[int]:
        selected = sum(
            (self._take(name, self.selected[name]) for name in ("drift", "attack", "normal")),
            [],
        )
        return self.rng.permutation(selected).tolist()


def coordinate_median(updates: dict[int, np.ndarray]) -> np.ndarray:
    if not updates:
        raise ValueError("At least one update is required")
    return np.median(np.stack(list(updates.values())), axis=0)


def aggregate(
    global_vector: np.ndarray,
    updates: dict[int, np.ndarray],
    counts: dict[int, int],
    accepted: set[int] | None,
    count_cap: int,
) -> np.ndarray:
    admitted = set(updates) if accepted is None else set(updates).intersection(accepted)
    if not admitted:
        return global_vector.copy()
    weights = {client_id: min(int(counts[client_id]), count_cap) for client_id in admitted}
    denominator = sum(weights.values())
    if denominator <= 0:
        return global_vector.copy()
    change = sum((weights[k] / denominator) * updates[k] for k in sorted(admitted))
    return global_vector + change


def aggregate_coordinate_median(
    global_vector: np.ndarray, updates: dict[int, np.ndarray]
) -> np.ndarray:
    if not updates:
        return global_vector.copy()
    return global_vector + coordinate_median(updates)
