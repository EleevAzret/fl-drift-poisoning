from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .data import SubjectWindows

ACCELEROMETER_PATH = re.compile(
    r"^RawData/acc_exp(?P<experiment>[0-9]{2})_user(?P<subject>[0-9]{2})\.txt$"
)


def _read_axes(archive: ZipFile, name: str) -> np.ndarray:
    with archive.open(name) as handle:
        values = np.loadtxt(handle, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"HAPT accelerometer file must contain exactly three columns: {name}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"HAPT accelerometer file contains non-finite values: {name}")
    return values


def _resample_interval(values: np.ndarray, source_hz: int, target_hz: int) -> np.ndarray:
    target_length = (len(values) - 1) * target_hz // source_hz + 1
    source_times = np.arange(len(values), dtype=np.float64) / source_hz
    target_times = np.arange(target_length, dtype=np.float64) / target_hz
    axes = [np.interp(target_times, source_times, values[:, axis]) for axis in range(3)]
    return np.column_stack(axes).astype(np.float32)


def _windows(values: np.ndarray, size: int, stride: int) -> np.ndarray:
    if len(values) < size:
        return np.empty((0, size, 3), dtype=np.float32)
    starts = range(0, len(values) - size + 1, stride)
    return np.stack([values[start : start + size] for start in starts]).astype(np.float32)


def load_hapt_windows(
    archive_path: Path,
    *,
    expected_subject_ids: list[int],
    source_activity_to_output: dict[int, int],
    output_class_count: int,
    source_sampling_hz: int,
    target_sampling_hz: int,
    stream_fraction: float,
    window_samples: int,
    stride_samples: int,
) -> tuple[dict[int, SubjectWindows], dict[str, dict[str, dict[str, int]]]]:
    """Load a HAPT archive into subject-disjoint stream and evaluation windows."""
    expected = set(expected_subject_ids)
    parts: dict[int, dict[str, list[np.ndarray]]] = {
        subject_id: defaultdict(list) for subject_id in expected_subject_ids
    }
    with ZipFile(archive_path) as archive:
        accelerometers: dict[tuple[int, int], str] = {}
        for name in archive.namelist():
            match = ACCELEROMETER_PATH.fullmatch(name)
            if match is None:
                continue
            key = (int(match.group("experiment")), int(match.group("subject")))
            if key in accelerometers:
                raise ValueError(f"Duplicate HAPT accelerometer recording for {key}")
            accelerometers[key] = name

        labels_name = "RawData/labels.txt"
        if labels_name not in archive.namelist():
            raise ValueError("HAPT archive has no RawData/labels.txt")
        labels_by_recording: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        with archive.open(labels_name) as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                fields = raw_line.decode("ascii").split()
                if len(fields) != 5:
                    raise ValueError(f"Malformed HAPT label row {line_number}")
                experiment, subject, activity, start, end = (int(value) for value in fields)
                if subject not in expected:
                    raise ValueError(f"Unexpected HAPT subject ID {subject}")
                if activity not in range(1, 13):
                    raise ValueError(f"Unexpected HAPT activity ID {activity}")
                labels_by_recording[(experiment, subject)].append((start, end, activity))

        observed_subjects: set[int] = set()
        for key, labels in sorted(labels_by_recording.items()):
            source_name = accelerometers.get(key)
            if source_name is None:
                raise ValueError(f"Missing HAPT accelerometer recording for {key}")
            values = _read_axes(archive, source_name)
            previous_end = 0
            for start, end, activity in sorted(labels):
                if start < 1 or end < start or end > len(values):
                    raise ValueError(f"HAPT label bounds exceed accelerometer data for {key}")
                if start <= previous_end:
                    raise ValueError(f"Overlapping HAPT label intervals for {key}")
                previous_end = end
                output_label = source_activity_to_output.get(activity)
                if output_label is None:
                    continue
                observed_subjects.add(key[1])
                interval = _resample_interval(
                    values[start - 1 : end], source_sampling_hz, target_sampling_hz
                )
                boundary = int(np.floor(len(interval) * stream_fraction))
                stream = _windows(interval[:boundary], window_samples, stride_samples)
                evaluation = _windows(interval[boundary:], window_samples, stride_samples)
                parts[key[1]][f"stream_x_{output_label}"].append(stream)
                parts[key[1]][f"evaluation_x_{output_label}"].append(evaluation)

    missing = sorted(expected - observed_subjects)
    if missing:
        raise ValueError(f"HAPT subjects have no mapped activity intervals: {missing}")

    subjects: dict[int, SubjectWindows] = {}
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for subject_id in expected_subject_ids:
        stream_x: list[np.ndarray] = []
        stream_y: list[np.ndarray] = []
        evaluation_x: list[np.ndarray] = []
        evaluation_y: list[np.ndarray] = []
        per_class: dict[str, dict[str, int]] = {}
        for label in range(output_class_count):
            subject_parts = parts[subject_id]
            stream_parts = subject_parts[f"stream_x_{label}"]
            evaluation_parts = subject_parts[f"evaluation_x_{label}"]
            stream = (
                np.concatenate(stream_parts)
                if stream_parts
                else np.empty((0, window_samples, 3), dtype=np.float32)
            )
            evaluation = (
                np.concatenate(evaluation_parts)
                if evaluation_parts
                else np.empty((0, window_samples, 3), dtype=np.float32)
            )
            stream_x.append(stream)
            stream_y.append(np.full(len(stream), label, dtype=np.int64))
            evaluation_x.append(evaluation)
            evaluation_y.append(np.full(len(evaluation), label, dtype=np.int64))
            per_class[str(label)] = {
                "stream_windows": len(stream),
                "evaluation_windows": len(evaluation),
            }
        subjects[subject_id] = SubjectWindows(
            np.concatenate(stream_x),
            np.concatenate(stream_y),
            np.concatenate(evaluation_x),
            np.concatenate(evaluation_y),
        )
        counts[str(subject_id)] = per_class
    return subjects, counts
