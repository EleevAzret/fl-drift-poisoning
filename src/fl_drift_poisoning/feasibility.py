from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

KU_HAR_FILENAME = re.compile(r"^(?P<subject>[0-9]+)_.+\.csv$")
HAPT_ACCELEROMETER = re.compile(
    r"^RawData/acc_exp(?P<experiment>[0-9]{2})_user(?P<user>[0-9]{2})\.txt$"
)
HAPT_CLASS_NAMES = {
    1: "walking",
    2: "stairs",
    3: "stairs",
    4: "sitting",
    5: "standing",
    6: "lying",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_subject_activity_coverage(
    archive: Path,
    *,
    target_activity_directories: tuple[str, ...],
    minimum_eligible_subjects: int,
) -> dict[str, object]:
    """Audit subject/activity coverage without reading sensor values or model outcomes."""
    if minimum_eligible_subjects <= 0:
        raise ValueError("minimum_eligible_subjects must be positive")
    if not target_activity_directories or len(set(target_activity_directories)) != len(
        target_activity_directories
    ):
        raise ValueError("target activity directories must be non-empty and unique")

    targets = set(target_activity_directories)
    coverage: dict[int, set[str]] = defaultdict(set)
    file_counts: Counter[str] = Counter()
    with ZipFile(archive) as handle:
        for info in handle.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or len(path.parts) != 2 or path.parts[0] not in targets:
                continue
            match = KU_HAR_FILENAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Malformed KU-HAR target filename: {info.filename}")
            subject_id = int(match.group("subject"))
            coverage[subject_id].add(path.parts[0])
            file_counts[path.parts[0]] += 1

    eligible = sorted(
        subject_id for subject_id, activities in coverage.items() if activities == targets
    )
    histogram = Counter(len(activities) for activities in coverage.values())
    return {
        "schema_version": 1,
        "archive": str(archive),
        "archive_sha256": _sha256_file(archive),
        "target_activity_directories": list(target_activity_directories),
        "files_by_activity": {
            activity: file_counts[activity] for activity in target_activity_directories
        },
        "subjects_observed": len(coverage),
        "coverage_histogram": {str(count): histogram[count] for count in sorted(histogram)},
        "eligible_subject_ids": eligible,
        "minimum_eligible_subjects": minimum_eligible_subjects,
        "observed_eligible_subjects": len(eligible),
        "gate_passed": len(eligible) >= minimum_eligible_subjects,
    }


def _window_count(length: int, window: int, stride: int) -> int:
    if length < window:
        return 0
    return (length - window) // stride + 1


def audit_hapt_window_feasibility(
    archive: Path,
    *,
    source_sampling_hz: int,
    target_sampling_hz: int,
    stream_fraction: float,
    window_duration_candidates_seconds: tuple[int, ...],
    stride_fraction: float,
    minimum_stream_windows_per_class: int,
    minimum_evaluation_windows_per_class: int,
    expected_subject_ids: tuple[int, ...],
) -> dict[str, object]:
    """Select a HAPT window mechanically from label spans, without model evaluation."""
    if source_sampling_hz <= 0 or target_sampling_hz <= 0:
        raise ValueError("sampling rates must be positive")
    if not 0 < stream_fraction < 1 or not 0 < stride_fraction <= 1:
        raise ValueError("fractions must lie in their open/closed unit intervals")
    candidates = sorted(set(window_duration_candidates_seconds), reverse=True)
    if not candidates or candidates[-1] <= 0:
        raise ValueError("window duration candidates must be positive")
    expected = set(expected_subject_ids)
    if not expected or len(expected) != len(expected_subject_ids):
        raise ValueError("expected subject IDs must be non-empty and unique")

    spans: dict[tuple[int, str], list[int]] = defaultdict(list)
    with ZipFile(archive) as handle:
        names = set(handle.namelist())
        accelerometer_rows: dict[tuple[int, int], int] = {}
        for name in names:
            match = HAPT_ACCELEROMETER.fullmatch(name)
            if match is None:
                continue
            key = (int(match.group("experiment")), int(match.group("user")))
            accelerometer_rows[key] = sum(1 for _ in handle.open(name))

        with handle.open("RawData/labels.txt") as labels:
            for line_number, raw_line in enumerate(labels, start=1):
                fields = raw_line.decode("ascii").split()
                if not fields:
                    continue
                if len(fields) != 5:
                    raise ValueError(f"Malformed HAPT label row {line_number}")
                experiment, user, activity, start, end = (int(value) for value in fields)
                if activity not in HAPT_CLASS_NAMES:
                    continue
                if user not in expected:
                    raise ValueError(f"Unexpected HAPT subject ID {user}")
                available = accelerometer_rows.get((experiment, user))
                if available is None:
                    raise ValueError(
                        f"Missing HAPT accelerometer file for experiment {experiment}, user {user}"
                    )
                if start < 1 or end < start or end > available:
                    raise ValueError(
                        f"HAPT label bounds exceed accelerometer data at row {line_number}"
                    )
                spans[(user, HAPT_CLASS_NAMES[activity])].append(end - start + 1)

    class_names = tuple(sorted(set(HAPT_CLASS_NAMES.values())))
    by_window: dict[str, dict[str, object]] = {}
    selected_duration: int | None = None
    selected_eligible: list[int] = []
    selected_counts: dict[str, object] = {}
    best_eligible: list[int] = []
    for duration in candidates:
        window = duration * target_sampling_hz
        stride = max(1, int(round(window * stride_fraction)))
        subject_counts: dict[str, object] = {}
        eligible: list[int] = []
        for user in sorted(expected):
            per_class: dict[str, dict[str, int]] = {}
            for class_name in class_names:
                stream_windows = 0
                evaluation_windows = 0
                for source_length in spans.get((user, class_name), []):
                    resampled_length = (
                        source_length - 1
                    ) * target_sampling_hz // source_sampling_hz + 1
                    boundary = int(resampled_length * stream_fraction)
                    stream_windows += _window_count(boundary, window, stride)
                    evaluation_windows += _window_count(resampled_length - boundary, window, stride)
                per_class[class_name] = {
                    "stream_windows": stream_windows,
                    "evaluation_windows": evaluation_windows,
                }
            subject_counts[str(user)] = per_class
            if all(
                counts["stream_windows"] >= minimum_stream_windows_per_class
                and counts["evaluation_windows"] >= minimum_evaluation_windows_per_class
                for counts in per_class.values()
            ):
                eligible.append(user)
        by_window[str(duration)] = {
            "eligible_subject_ids": eligible,
            "eligible_subject_count": len(eligible),
        }
        if len(eligible) > len(best_eligible):
            best_eligible = eligible
        if selected_duration is None and eligible == sorted(expected):
            selected_duration = duration
            selected_eligible = eligible
            selected_counts = subject_counts

    if selected_duration is None:
        selected_eligible = best_eligible
    return {
        "schema_version": 1,
        "archive": str(archive),
        "archive_sha256": _sha256_file(archive),
        "source_sampling_hz": source_sampling_hz,
        "target_sampling_hz": target_sampling_hz,
        "stream_fraction": stream_fraction,
        "stride_fraction": stride_fraction,
        "minimum_stream_windows_per_class": minimum_stream_windows_per_class,
        "minimum_evaluation_windows_per_class": minimum_evaluation_windows_per_class,
        "expected_subject_ids": sorted(expected),
        "window_candidates": by_window,
        "selected_window_duration_seconds": selected_duration,
        "eligible_subject_ids": selected_eligible,
        "selected_subject_class_window_counts": selected_counts,
        "gate_passed": selected_duration is not None,
    }
