from __future__ import annotations

import numpy as np


def inverse_direction(update: np.ndarray, scale: float) -> np.ndarray:
    if scale < 0:
        raise ValueError("Attack scale must be nonnegative")
    return -scale * np.asarray(update, dtype=np.float64)


def inverse_sign(updates: list[np.ndarray], scale: float) -> list[np.ndarray]:
    if not updates:
        raise ValueError("At least one colluding update is required")
    if scale < 0:
        raise ValueError("Attack scale must be nonnegative")
    stacked = np.stack(updates).astype(np.float64)
    colluder_mean = stacked.mean(axis=0)
    gamma = scale * np.linalg.norm(colluder_mean) / np.sqrt(colluder_mean.size)
    malicious = colluder_mean - gamma * np.sign(colluder_mean)
    return [malicious.copy() for _ in updates]


def apply_attack(
    updates: dict[int, np.ndarray], compromised: list[int], family: str, scale: float
) -> dict[int, np.ndarray]:
    result = {client_id: update.copy() for client_id, update in updates.items()}
    active = [client_id for client_id in compromised if client_id in result]
    if family == "inverse_direction":
        for client_id in active:
            result[client_id] = inverse_direction(result[client_id], scale)
    elif family == "inverse_sign":
        poisoned = inverse_sign([result[client_id] for client_id in active], scale)
        for client_id, update in zip(active, poisoned, strict=True):
            result[client_id] = update
    else:
        raise ValueError(f"Unknown attack family: {family}")
    return result
