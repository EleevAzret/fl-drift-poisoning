from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .attacks import apply_attack
from .attribution import (
    AttributionModel,
    FeatureExtractor,
    RawFeatureRecord,
    RobustFeatureScaler,
    attribution_model_from_dict,
    threshold_predictions,
)
from .data import BalancedClientStream, Normalization, load_subject
from .drift import rotate_windows, seeded_rotation
from .federated import (
    LABEL_ATTACK,
    LABEL_DRIFT,
    LABEL_NORMAL,
    BalancedParticipation,
    aggregate,
    aggregate_coordinate_median,
    assign_roles,
)
from .metrics import attribution_metrics, macro_f1
from .model import CompactCNN, load_vector, local_update, predict, state_to_vector
from .reproducibility import derive_seed, seed_everything


@dataclass(frozen=True)
class AttributionBundle:
    scaler: RobustFeatureScaler
    model: AttributionModel
    tau_attack: float
    tau_drift: float

    def to_dict(self) -> dict[str, object]:
        return {
            "scaler": self.scaler.to_dict(),
            "model": self.model.to_dict(),
            "tau_attack": self.tau_attack,
            "tau_drift": self.tau_drift,
        }

    @staticmethod
    def from_dict(value: dict[str, object]) -> AttributionBundle:
        return AttributionBundle(
            RobustFeatureScaler.from_dict(value["scaler"]),  # type: ignore[arg-type]
            attribution_model_from_dict(value["model"]),  # type: ignore[arg-type]
            float(value["tau_attack"]),
            float(value["tau_drift"]),
        )


@dataclass
class RunResult:
    records: list[RawFeatureRecord]
    predictions: list[int]
    metrics: dict[str, float]
    roles: dict[str, list[int]]


def evaluate_attribution_records(
    records: list[RawFeatureRecord],
    bundle: AttributionBundle,
    drift_clients: tuple[int, ...],
    drift_label_participations: int,
    total_rounds: int,
) -> tuple[list[int], dict[str, float]]:
    """Evaluate one model on a fixed trace without feeding decisions back into training."""
    if not records:
        raise ValueError("A fixed attribution trace must contain records")
    probabilities = bundle.model.predict_proba(bundle.scaler.transform(records))
    predictions_array = threshold_predictions(probabilities, bundle.tau_attack, bundle.tau_drift)
    predictions = predictions_array.tolist()
    accepted_by_round = {round_index: 0 for round_index in range(1, total_rounds + 1)}
    for record, predicted in zip(records, predictions, strict=True):
        if predicted != LABEL_ATTACK:
            accepted_by_round[record.round_index] += 1
    abstained_rounds = sum(value == 0 for value in accepted_by_round.values())
    metrics = attribution_metrics(
        np.asarray([record.oracle_label for record in records]),
        predictions_array,
        np.asarray([record.client_id for record in records]),
        drift_clients,
        drift_label_participations,
        abstained_rounds,
        total_rounds,
    )
    return predictions, metrics


def _evaluation_macro_f1(
    model: CompactCNN,
    processed_dir: Path,
    subject_ids: list[int],
    drift_clients: tuple[int, ...],
    rotations: dict[int, np.ndarray],
    normalization: Normalization,
) -> float:
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for client_id in subject_ids:
        subject = load_subject(processed_dir, client_id)
        x = subject.evaluation_x
        if client_id in drift_clients:
            x = rotate_windows(x, rotations[client_id])
        x = normalization.transform(x).astype(np.float32)
        y_true.append(subject.evaluation_y)
        y_pred.append(predict(model, x))
    return macro_f1(np.concatenate(y_true), np.concatenate(y_pred), (0, 1, 2, 3, 4))


def run_federated(
    *,
    config: dict[str, object],
    training_config: dict[str, object],
    processed_dir: Path,
    subject_ids: list[int],
    normalization: Normalization,
    run_seed: int,
    attack_family: str,
    attack_scale: float,
    bundle: AttributionBundle | None,
    aggregation_policy: str = "filtered",
    epsilon_cosine_override: float | None = None,
    enable_drift: bool = True,
    enable_attack: bool = True,
) -> RunResult:
    seed_everything(run_seed)
    fed = config["federated"]
    event = config["event"]
    attribution = config["attribution"]
    local = training_config["local_training"]
    assert isinstance(fed, dict) and isinstance(event, dict)
    assert isinstance(attribution, dict) and isinstance(local, dict)

    roles = assign_roles(
        subject_ids,
        derive_seed(run_seed, "roles"),
        int(fed["drift_clients"]),
        int(fed["attack_clients"]),
    )
    participation = BalancedParticipation(
        roles,
        derive_seed(run_seed, "participation"),
        {
            "drift": int(fed["selected_drift"]),
            "attack": int(fed["selected_attack"]),
            "normal": int(fed["selected_normal"]),
        },
    )
    streams = {
        client_id: BalancedClientStream(
            load_subject(processed_dir, client_id), derive_seed(run_seed, "stream", client_id)
        )
        for client_id in subject_ids
    }
    rotations = {
        client_id: seeded_rotation(
            derive_seed(run_seed, "rotation", client_id), float(event["rotation_degrees"])
        )
        for client_id in roles.drift
    }

    model = CompactCNN(classes=5)
    global_vector = state_to_vector(model)
    if epsilon_cosine_override is not None:
        epsilon_cosine = epsilon_cosine_override
    elif bundle is not None:
        epsilon_cosine = bundle.scaler.epsilon_norm * float(attribution["epsilon_cosine_factor"])
    else:
        epsilon_cosine = float(attribution["epsilon_norm_floor"])
    feature_extractor = FeatureExtractor(
        int(attribution["history_size"]),
        int(attribution["minimum_history"]),
        epsilon_cosine,
    )
    drift_participations = {client_id: 0 for client_id in roles.drift}
    all_records: list[RawFeatureRecord] = []
    all_predictions: list[int] = []
    abstained_rounds = 0

    for round_index in range(1, int(fed["rounds"]) + 1):
        selected = participation.round()
        honest_updates: dict[int, np.ndarray] = {}
        counts: dict[int, int] = {}
        for client_id in selected:
            x_raw, y = streams[client_id].take(int(local["batch_size"]))
            drift_active = (
                enable_drift
                and client_id in roles.drift
                and round_index >= int(event["onset_round"])
            )
            if drift_active:
                x_raw = rotate_windows(x_raw, rotations[client_id])
            x = normalization.transform(x_raw).astype(np.float32)
            honest_updates[client_id] = local_update(
                model,
                x,
                y,
                learning_rate=float(local["learning_rate"]),
                local_steps=int(local["local_steps"]),
            )
            counts[client_id] = len(y)

        attack_active = enable_attack and int(event["onset_round"]) <= round_index <= int(
            event["last_attack_round"]
        )
        selected_attackers = [client_id for client_id in selected if client_id in roles.attack]
        updates = (
            apply_attack(honest_updates, selected_attackers, attack_family, attack_scale)
            if attack_active
            else honest_updates
        )

        oracle: dict[int, int] = {}
        for client_id in selected:
            if attack_active and client_id in roles.attack:
                oracle[client_id] = LABEL_ATTACK
            elif (
                enable_drift
                and client_id in roles.drift
                and round_index >= int(event["onset_round"])
            ):
                position = drift_participations[client_id]
                oracle[client_id] = (
                    LABEL_DRIFT
                    if position < int(event["drift_label_participations"])
                    else LABEL_NORMAL
                )
                drift_participations[client_id] += 1
            else:
                oracle[client_id] = LABEL_NORMAL

        round_records = feature_extractor.extract_round(round_index, updates, oracle)
        if bundle is None:
            accepted = None
            predictions = [LABEL_NORMAL] * len(round_records)
        else:
            x_attr = bundle.scaler.transform(round_records)
            probabilities = bundle.model.predict_proba(x_attr)
            predictions_array = threshold_predictions(
                probabilities, bundle.tau_attack, bundle.tau_drift
            )
            predictions = predictions_array.tolist()
            accepted = {
                record.client_id
                for record, predicted_label in zip(round_records, predictions, strict=True)
                if predicted_label != LABEL_ATTACK
            }
            if not accepted:
                abstained_rounds += 1

        if aggregation_policy == "coordinate_median":
            global_vector = aggregate_coordinate_median(global_vector, updates)
        elif aggregation_policy == "fedavg":
            global_vector = aggregate(global_vector, updates, counts, None, int(fed["count_cap"]))
        elif aggregation_policy == "filtered":
            global_vector = aggregate(
                global_vector, updates, counts, accepted, int(fed["count_cap"])
            )
        else:
            raise ValueError(f"Unknown aggregation policy: {aggregation_policy}")
        load_vector(model, global_vector)
        all_records.extend(round_records)
        all_predictions.extend(predictions)

    metrics: dict[str, float] = {
        "post_drift_activity_macro_f1": _evaluation_macro_f1(
            model,
            processed_dir,
            subject_ids,
            roles.drift if enable_drift else tuple(),
            rotations,
            normalization,
        )
    }
    if bundle is not None:
        metrics.update(
            attribution_metrics(
                np.asarray([record.oracle_label for record in all_records]),
                np.asarray(all_predictions),
                np.asarray([record.client_id for record in all_records]),
                roles.drift,
                int(event["drift_label_participations"]),
                abstained_rounds,
                int(fed["rounds"]),
            )
        )
    return RunResult(
        all_records,
        all_predictions,
        metrics,
        {
            "drift": list(roles.drift),
            "attack": list(roles.attack),
            "normal": list(roles.normal),
        },
    )
