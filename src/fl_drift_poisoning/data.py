from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ACTIVITY_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
RAW_LINE = re.compile(
    r"^\s*(?P<subject>\d+),(?P<activity>[A-S]),(?P<timestamp>\d+),"
    r"(?P<x>[-+0-9.eE]+),(?P<y>[-+0-9.eE]+),(?P<z>[-+0-9.eE]+);?\s*$"
)


@dataclass(frozen=True)
class SubjectWindows:
    stream_x: np.ndarray
    stream_y: np.ndarray
    evaluation_x: np.ndarray
    evaluation_y: np.ndarray


@dataclass(frozen=True)
class Normalization:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean.reshape(1, 1, 3)) / self.std.reshape(1, 1, 3)


def parse_raw_file(
    path: Path, allowed: set[str], expected_subject_id: int | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rows: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            match = RAW_LINE.match(line)
            if match is None:
                if line.strip():
                    raise ValueError(f"Malformed WISDM row at {path}:{line_number}")
                continue
            if (
                expected_subject_id is not None
                and int(match.group("subject")) != expected_subject_id
            ):
                raise ValueError(
                    f"Subject identifier mismatch at {path}:{line_number}; "
                    f"expected {expected_subject_id}"
                )
            activity = match.group("activity")
            if activity in allowed:
                axes = tuple(float(match.group(axis)) for axis in ("x", "y", "z"))
                if not np.all(np.isfinite(axes)):
                    raise ValueError(f"Non-finite accelerometer value at {path}:{line_number}")
                rows[activity].append(
                    (
                        int(match.group("timestamp")),
                        *axes,
                    )
                )

    parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for activity, values in rows.items():
        array = np.asarray(values, dtype=np.float64)
        order = np.argsort(array[:, 0], kind="stable")
        array = array[order]
        duplicate_positions = np.flatnonzero(np.diff(array[:, 0]) == 0)
        if any(
            not np.array_equal(array[position, 1:4], array[position + 1, 1:4])
            for position in duplicate_positions
        ):
            raise ValueError(f"Conflicting values occur at a duplicate timestamp in {path}")
        _, unique_positions = np.unique(array[:, 0], return_index=True)
        array = array[np.sort(unique_positions)]
        parsed[activity] = (array[:, 0].astype(np.int64), array[:, 1:4])
    return parsed


def _contiguous_segments(
    timestamps_seconds: np.ndarray, values: np.ndarray, max_gap_seconds: float
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    if len(timestamps_seconds) == 0:
        return
    boundaries = np.flatnonzero(np.diff(timestamps_seconds) > max_gap_seconds) + 1
    for time_part, value_part in zip(
        np.split(timestamps_seconds, boundaries), np.split(values, boundaries), strict=True
    ):
        if len(time_part) >= 2:
            yield time_part, value_part


def resample_uniform(
    timestamps: np.ndarray,
    values: np.ndarray,
    sampling_hz: float,
    max_gap_seconds: float,
    timestamp_scale: float = 1.0e9,
) -> list[np.ndarray]:
    time_seconds = timestamps.astype(np.float64) / timestamp_scale
    output: list[np.ndarray] = []
    step = 1.0 / sampling_hz
    for segment_time, segment_values in _contiguous_segments(time_seconds, values, max_gap_seconds):
        grid = (
            segment_time[0]
            + np.arange(int(np.floor((segment_time[-1] - segment_time[0]) / step)) + 1) * step
        )
        if len(grid) < 2:
            continue
        axes = [np.interp(grid, segment_time, segment_values[:, axis]) for axis in range(3)]
        output.append(np.column_stack(axes).astype(np.float32))
    return output


def _windows(sequence: np.ndarray, size: int, stride: int) -> np.ndarray:
    if len(sequence) < size:
        return np.empty((0, size, 3), dtype=np.float32)
    starts = np.arange(0, len(sequence) - size + 1, stride)
    return np.stack([sequence[start : start + size] for start in starts]).astype(np.float32)


def build_subject_windows(
    records: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    activities: list[str],
    sampling_hz: float,
    max_gap_seconds: float,
    stream_fraction: float,
    window_samples: int,
    stride_samples: int,
) -> SubjectWindows:
    stream_x: list[np.ndarray] = []
    stream_y: list[np.ndarray] = []
    evaluation_x: list[np.ndarray] = []
    evaluation_y: list[np.ndarray] = []

    for activity in activities:
        if activity not in records:
            continue
        timestamp, values = records[activity]
        for segment in resample_uniform(timestamp, values, sampling_hz, max_gap_seconds):
            boundary = int(np.floor(len(segment) * stream_fraction))
            # Splitting precedes windowing, so no window crosses the boundary.
            stream_windows = _windows(segment[:boundary], window_samples, stride_samples)
            evaluation_windows = _windows(segment[boundary:], window_samples, stride_samples)
            label = ACTIVITY_TO_INDEX[activity]
            stream_x.append(stream_windows)
            stream_y.append(np.full(len(stream_windows), label, dtype=np.int64))
            evaluation_x.append(evaluation_windows)
            evaluation_y.append(np.full(len(evaluation_windows), label, dtype=np.int64))

    def concatenate(parts: list[np.ndarray], shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        return np.concatenate(parts) if parts else np.empty(shape, dtype=dtype)

    return SubjectWindows(
        concatenate(stream_x, (0, window_samples, 3), np.float32),
        concatenate(stream_y, (0,), np.int64),
        concatenate(evaluation_x, (0, window_samples, 3), np.float32),
        concatenate(evaluation_y, (0,), np.int64),
    )


def save_subject(path: Path, windows: SubjectWindows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        stream_x=windows.stream_x,
        stream_y=windows.stream_y,
        evaluation_x=windows.evaluation_x,
        evaluation_y=windows.evaluation_y,
    )


def load_subject(processed_dir: Path, subject_id: int) -> SubjectWindows:
    with np.load(processed_dir / f"subject_{subject_id}.npz") as values:
        return SubjectWindows(
            values["stream_x"],
            values["stream_y"],
            values["evaluation_x"],
            values["evaluation_y"],
        )


def compute_normalization(
    processed_dir: Path, training_subjects: list[int], std_floor: float
) -> Normalization:
    total = np.zeros(3, dtype=np.float64)
    squared = np.zeros(3, dtype=np.float64)
    count = 0
    for subject_id in training_subjects:
        x = load_subject(processed_dir, subject_id).stream_x.astype(np.float64)
        flattened = x.reshape(-1, 3)
        total += flattened.sum(axis=0)
        squared += np.square(flattened).sum(axis=0)
        count += len(flattened)
    if count == 0:
        raise ValueError("Training streams contain no samples")
    mean = total / count
    variance = np.maximum(squared / count - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(variance), std_floor)
    return Normalization(mean.astype(np.float32), std.astype(np.float32))


class BalancedClientStream:
    """Deterministic, approximately class-balanced FIFO sampling without replacement."""

    def __init__(self, windows: SubjectWindows, seed: int, classes: int = 5) -> None:
        self.x = windows.stream_x
        self.y = windows.stream_y
        rng = np.random.default_rng(seed)
        self.queues: dict[int, np.ndarray] = {}
        self.cursors: dict[int, int] = {}
        for label in range(classes):
            indices = np.flatnonzero(self.y == label)
            self.queues[label] = rng.permutation(indices)
            self.cursors[label] = 0
        self.classes = classes
        self.next_extra_label = 0

    def take(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        labels = [index % self.classes for index in range(batch_size)]
        if batch_size > self.classes:
            for offset in range(batch_size - self.classes):
                labels[self.classes + offset] = (self.next_extra_label + offset) % self.classes
            self.next_extra_label = (
                self.next_extra_label + batch_size - self.classes
            ) % self.classes

        selected: list[int] = []
        for label in labels:
            cursor = self.cursors[label]
            queue = self.queues[label]
            if cursor >= len(queue):
                raise RuntimeError(
                    f"Client exhausted activity label {label}; windows are never reused"
                )
            selected.append(int(queue[cursor]))
            self.cursors[label] = cursor + 1
        return self.x[selected].copy(), self.y[selected].copy()


def write_dataset_metadata(path: Path, metadata: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
