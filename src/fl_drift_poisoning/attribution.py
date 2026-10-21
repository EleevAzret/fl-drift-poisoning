from __future__ import annotations

import json
import tempfile
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.optimize import minimize


class AttributionModel(Protocol):
    @property
    def model_family(self) -> str: ...

    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...

    def selection_parameters(self) -> dict[str, object]: ...

    def to_dict(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class RawFeatureRecord:
    client_id: int
    round_index: int
    update_norm: float
    reference_disagreement: float
    temporal_disagreement: float | None
    history_available: bool
    oracle_label: int


def cosine_dissimilarity(left: np.ndarray, right: np.ndarray, epsilon: float) -> float | None:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < epsilon or right_norm < epsilon:
        return None
    cosine = float(np.dot(left, right) / (left_norm * right_norm))
    return 1.0 - float(np.clip(cosine, -1.0, 1.0))


class FeatureExtractor:
    def __init__(self, history_size: int, minimum_history: int, epsilon_cosine: float) -> None:
        self.history_size = history_size
        self.minimum_history = minimum_history
        self.epsilon_cosine = epsilon_cosine
        self.histories: dict[int, deque[np.ndarray]] = defaultdict(
            lambda: deque(maxlen=history_size)
        )

    def extract_round(
        self,
        round_index: int,
        updates: dict[int, np.ndarray],
        oracle_labels: dict[int, int],
    ) -> list[RawFeatureRecord]:
        valid = {
            client_id: np.asarray(update, dtype=np.float64)
            for client_id, update in updates.items()
            if update.ndim == 1 and np.all(np.isfinite(update))
        }
        if len(valid) < 3:
            return []
        dimensions = {update.size for update in valid.values()}
        if len(dimensions) != 1:
            raise ValueError("All structurally valid updates must have equal dimension")
        reference = np.median(np.stack(list(valid.values())), axis=0)
        records: list[RawFeatureRecord] = []
        for client_id, update in valid.items():
            reference_q = cosine_dissimilarity(update, reference, self.epsilon_cosine)
            if reference_q is None:
                reference_q = 0.0
            history_q: float | None = None
            previous = list(self.histories[client_id])
            if (
                np.linalg.norm(update) >= self.epsilon_cosine
                and len(previous) >= self.minimum_history
            ):
                disagreements = []
                for past in previous:
                    value = cosine_dissimilarity(update, past, self.epsilon_cosine)
                    if value is not None:
                        disagreements.append(value)
                if len(disagreements) >= self.minimum_history:
                    history_q = float(np.median(disagreements))
            records.append(
                RawFeatureRecord(
                    client_id=client_id,
                    round_index=round_index,
                    update_norm=float(np.linalg.norm(update)),
                    reference_disagreement=reference_q,
                    temporal_disagreement=history_q,
                    history_available=history_q is not None,
                    oracle_label=int(oracle_labels[client_id]),
                )
            )
        # Histories are changed only after all current-round features are computed.
        for client_id, update in valid.items():
            if np.linalg.norm(update) >= self.epsilon_cosine:
                self.histories[client_id].append(update.copy())
        return records


@dataclass(frozen=True)
class RobustFeatureScaler:
    epsilon_norm: float
    medians: tuple[float, float, float]
    mads: tuple[float, float, float]
    epsilon_scale: float
    clip: float
    temporal_enabled: bool

    @staticmethod
    def fit(
        records: list[RawFeatureRecord],
        *,
        epsilon_norm_floor: float,
        epsilon_scale: float,
        clip: float,
        minimum_temporal_values: int,
    ) -> RobustFeatureScaler:
        if not records:
            raise ValueError("Cannot fit feature scaling without training records")
        norms = np.asarray([record.update_norm for record in records])
        epsilon_norm = max(float(np.median(norms)), epsilon_norm_floor)
        norm_q = np.log1p(norms / epsilon_norm)
        reference_q = np.asarray([record.reference_disagreement for record in records])
        temporal_q = np.asarray(
            [
                record.temporal_disagreement
                for record in records
                if record.temporal_disagreement is not None
            ],
            dtype=np.float64,
        )
        temporal_enabled = len(temporal_q) >= minimum_temporal_values
        arrays = [norm_q, reference_q, temporal_q]
        medians: list[float] = []
        mads: list[float] = []
        for index, values in enumerate(arrays):
            if index == 2 and not temporal_enabled:
                medians.append(0.0)
                mads.append(1.0)
                continue
            median = float(np.median(values))
            medians.append(median)
            mads.append(float(np.median(np.abs(values - median))))
        return RobustFeatureScaler(
            epsilon_norm,
            tuple(medians),
            tuple(mads),
            epsilon_scale,
            clip,
            temporal_enabled,
        )

    @property
    def dimension(self) -> int:
        return 4 if self.temporal_enabled else 2

    def transform_one(self, record: RawFeatureRecord) -> np.ndarray:
        raw = [
            np.log1p(record.update_norm / self.epsilon_norm),
            record.reference_disagreement,
        ]
        scaled = [
            np.clip(
                (value - self.medians[index]) / max(self.mads[index], self.epsilon_scale),
                -self.clip,
                self.clip,
            )
            for index, value in enumerate(raw)
        ]
        if self.temporal_enabled:
            if record.temporal_disagreement is None:
                scaled.append(0.0)
                scaled.append(0.0)
            else:
                scaled.append(
                    float(
                        np.clip(
                            (record.temporal_disagreement - self.medians[2])
                            / max(self.mads[2], self.epsilon_scale),
                            -self.clip,
                            self.clip,
                        )
                    )
                )
                scaled.append(1.0)
        return np.asarray(scaled, dtype=np.float64)

    def transform(self, records: Iterable[RawFeatureRecord]) -> np.ndarray:
        return np.stack([self.transform_one(record) for record in records])

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @staticmethod
    def from_dict(value: dict[str, object]) -> RobustFeatureScaler:
        return RobustFeatureScaler(
            epsilon_norm=float(value["epsilon_norm"]),
            medians=tuple(float(item) for item in value["medians"]),  # type: ignore[arg-type]
            mads=tuple(float(item) for item in value["mads"]),  # type: ignore[arg-type]
            epsilon_scale=float(value["epsilon_scale"]),
            clip=float(value["clip"]),
            temporal_enabled=bool(value["temporal_enabled"]),
        )


class SumToZeroSoftmax:
    """Three-class softmax with an explicit sum-to-zero reparameterisation."""

    def __init__(
        self,
        regularization: float,
        function_tolerance: float,
        gradient_tolerance: float,
        max_iterations: int,
    ) -> None:
        self.regularization = regularization
        self.function_tolerance = function_tolerance
        self.gradient_tolerance = gradient_tolerance
        self.max_iterations = max_iterations
        self.coefficients: np.ndarray | None = None
        self.intercepts: np.ndarray | None = None
        self.optimization: dict[str, object] = {}

    @property
    def model_family(self) -> str:
        return "logistic_regression"

    def selection_parameters(self) -> dict[str, object]:
        return {"lambda": self.regularization}

    @staticmethod
    def _unpack(parameters: np.ndarray, feature_count: int) -> tuple[np.ndarray, np.ndarray]:
        free_beta = parameters[: 2 * feature_count].reshape(2, feature_count)
        free_bias = parameters[2 * feature_count :]
        beta = np.vstack((-free_beta.sum(axis=0), free_beta))
        bias = np.concatenate(([-free_bias.sum()], free_bias))
        return beta, bias

    def fit(self, x: np.ndarray, y: np.ndarray) -> SumToZeroSoftmax:
        if x.ndim != 2 or y.shape != (len(x),):
            raise ValueError("Invalid feature or label shape")
        if set(np.unique(y)) != {0, 1, 2}:
            raise ValueError("All N/D/A classes must occur in attribution training")
        sample_count, feature_count = x.shape

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            beta, bias = self._unpack(parameters, feature_count)
            logits = x @ beta.T + bias
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -float(np.log(probabilities[np.arange(sample_count), y]).mean())
            loss += 0.5 * self.regularization * float(np.square(beta).sum())

            error = probabilities
            error[np.arange(sample_count), y] -= 1.0
            gradient_beta = error.T @ x / sample_count + self.regularization * beta
            gradient_bias = error.mean(axis=0)
            free_gradient_beta = np.vstack(
                (gradient_beta[1] - gradient_beta[0], gradient_beta[2] - gradient_beta[0])
            )
            free_gradient_bias = np.asarray(
                [gradient_bias[1] - gradient_bias[0], gradient_bias[2] - gradient_bias[0]]
            )
            gradient = np.concatenate((free_gradient_beta.ravel(), free_gradient_bias))
            return loss, gradient

        initial = np.zeros(2 * feature_count + 2, dtype=np.float64)
        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            options={
                "ftol": self.function_tolerance,
                "gtol": self.gradient_tolerance,
                "maxiter": self.max_iterations,
            },
        )
        gradient_infinity_norm = float(np.linalg.norm(result.jac, ord=np.inf))
        if (
            not result.success
            or not np.all(np.isfinite(result.x))
            or not np.isfinite(gradient_infinity_norm)
            or gradient_infinity_norm > self.gradient_tolerance
        ):
            raise RuntimeError(f"Attribution optimisation failed: {result.message}")
        self.coefficients, self.intercepts = self._unpack(result.x, feature_count)
        self.optimization = {
            "success": bool(result.success),
            "message": str(result.message),
            "iterations": int(result.nit),
            "objective": float(result.fun),
            "gradient_infinity_norm": gradient_infinity_norm,
        }
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.coefficients is None or self.intercepts is None:
            raise RuntimeError("Attribution model has not been fitted")
        logits = x @ self.coefficients.T + self.intercepts
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict[str, object]:
        if self.coefficients is None or self.intercepts is None:
            raise RuntimeError("Attribution model has not been fitted")
        return {
            "model_family": self.model_family,
            "regularization": self.regularization,
            "function_tolerance": self.function_tolerance,
            "gradient_tolerance": self.gradient_tolerance,
            "max_iterations": self.max_iterations,
            "coefficients": self.coefficients.tolist(),
            "intercepts": self.intercepts.tolist(),
            "optimization": self.optimization,
        }

    @staticmethod
    def from_dict(value: dict[str, object]) -> SumToZeroSoftmax:
        model = SumToZeroSoftmax(
            float(value["regularization"]),
            float(value["function_tolerance"]),
            float(value["gradient_tolerance"]),
            int(value["max_iterations"]),
        )
        model.coefficients = np.asarray(value["coefficients"], dtype=np.float64)
        model.intercepts = np.asarray(value["intercepts"], dtype=np.float64)
        model.optimization = dict(value.get("optimization", {}))  # type: ignore[arg-type]
        return model


class CatBoostAttribution:
    """Serializable CatBoost multiclass model for the frozen four-feature representation."""

    def __init__(self, parameters: dict[str, object]) -> None:
        self.parameters = dict(parameters)
        self.effective_parameters: dict[str, object] = {}
        self._model: Any | None = None

    @property
    def model_family(self) -> str:
        return "catboost"

    def selection_parameters(self) -> dict[str, object]:
        return {
            "depth": int(self.parameters["depth"]),
            "l2_leaf_reg": float(self.parameters["l2_leaf_reg"]),
        }

    @staticmethod
    def _classifier_type() -> Any:
        try:
            from catboost import CatBoostClassifier
        except ImportError as error:  # pragma: no cover - dependency failure has a clear message
            raise RuntimeError(
                "CatBoost is required for the nonlinear attribution extension"
            ) from error
        return CatBoostClassifier

    def fit(self, x: np.ndarray, y: np.ndarray) -> CatBoostAttribution:
        if x.ndim != 2 or y.shape != (len(x),):
            raise ValueError("Invalid feature or label shape")
        if set(np.unique(y)) != {0, 1, 2}:
            raise ValueError("All N/D/A classes must occur in attribution training")
        classifier = self._classifier_type()
        self._model = classifier(**self.parameters)
        self._model.fit(x, y)
        classes = tuple(int(value) for value in self._model.classes_)
        if classes != (0, 1, 2):
            raise RuntimeError(f"Unexpected CatBoost class order: {classes}")
        self.effective_parameters = dict(self._model.get_all_params())
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Attribution model has not been fitted")
        probabilities = np.asarray(self._model.predict_proba(x), dtype=np.float64)
        if probabilities.shape != (len(x), 3):
            raise RuntimeError("CatBoost returned an unexpected probability shape")
        return probabilities

    def to_dict(self) -> dict[str, object]:
        if self._model is None:
            raise RuntimeError("Attribution model has not been fitted")
        with tempfile.TemporaryDirectory(prefix="catboost-attribution-") as directory:
            model_path = Path(directory) / "model.json"
            self._model.save_model(str(model_path), format="json")
            model_json = json.loads(model_path.read_text(encoding="utf-8"))
        return {
            "model_family": self.model_family,
            "parameters": self.parameters,
            "effective_parameters": self.effective_parameters,
            "class_order": [0, 1, 2],
            "model_json": model_json,
        }

    @staticmethod
    def from_dict(value: dict[str, object]) -> CatBoostAttribution:
        parameters = value.get("parameters")
        model_json = value.get("model_json")
        if not isinstance(parameters, dict) or not isinstance(model_json, dict):
            raise ValueError("Invalid serialized CatBoost attribution model")
        if value.get("class_order") != [0, 1, 2]:
            raise ValueError("Serialized CatBoost probability columns are not [N, D, A]")
        model = CatBoostAttribution(parameters)
        effective = value.get("effective_parameters", {})
        if not isinstance(effective, dict):
            raise ValueError("Invalid effective CatBoost parameters")
        model.effective_parameters = dict(effective)
        classifier = model._classifier_type()
        with tempfile.TemporaryDirectory(prefix="catboost-attribution-") as directory:
            model_path = Path(directory) / "model.json"
            model_path.write_text(
                json.dumps(model_json, ensure_ascii=False, sort_keys=True), encoding="utf-8"
            )
            fitted = classifier()
            fitted.load_model(str(model_path), format="json")
        classes = tuple(int(item) for item in fitted.classes_)
        if classes != (0, 1, 2):
            raise ValueError(f"Unexpected serialized CatBoost class order: {classes}")
        model._model = fitted
        return model


def attribution_model_from_dict(value: dict[str, object]) -> AttributionModel:
    family = str(value.get("model_family", "logistic_regression"))
    if family == "logistic_regression":
        return SumToZeroSoftmax.from_dict(value)
    if family == "catboost":
        return CatBoostAttribution.from_dict(value)
    raise ValueError(f"Unknown attribution model family: {family}")


def threshold_predictions(
    probabilities: np.ndarray, tau_attack: float, tau_drift: float
) -> np.ndarray:
    predictions = np.zeros(len(probabilities), dtype=np.int64)
    attack = probabilities[:, 2] >= tau_attack
    drift = (~attack) & (probabilities[:, 1] >= tau_drift)
    predictions[drift] = 1
    predictions[attack] = 2
    return predictions
