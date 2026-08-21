from pathlib import Path

import numpy as np
import pytest

from fl_drift_poisoning.data import (
    BalancedClientStream,
    SubjectWindows,
    build_subject_windows,
    parse_raw_file,
)


def test_split_precedes_windowing() -> None:
    samples = 400
    timestamps = np.arange(samples, dtype=np.int64) * 50_000_000
    values = np.column_stack((np.arange(samples), np.ones(samples), np.zeros(samples)))
    records = {"A": (timestamps, values)}
    result = build_subject_windows(
        records,
        activities=["A"],
        sampling_hz=20,
        max_gap_seconds=0.25,
        stream_fraction=0.8,
        window_samples=100,
        stride_samples=50,
    )
    # 320 stream samples -> 5 windows; 80 evaluation samples -> no windows.
    assert result.stream_x.shape == (5, 100, 3)
    assert result.evaluation_x.shape == (0, 100, 3)
    assert result.stream_x[-1, -1, 0] < 320


def test_balanced_stream_does_not_reuse_windows() -> None:
    labels = np.repeat(np.arange(5), 4)
    x = np.arange(20 * 6, dtype=np.float32).reshape(20, 2, 3)
    subject = SubjectWindows(x, labels, x[:0], labels[:0])
    stream = BalancedClientStream(subject, seed=7)
    first_x, first_y = stream.take(6)
    second_x, second_y = stream.take(6)
    assert set(first_y) == set(range(5))
    assert set(second_y) == set(range(5))
    first_ids = {tuple(item.ravel()) for item in first_x}
    second_ids = {tuple(item.ravel()) for item in second_x}
    assert first_ids.isdisjoint(second_ids)


def test_parser_rejects_non_finite_axis_values(tmp_path: Path) -> None:
    source = tmp_path / "data_1600_accel_phone.txt"
    source.write_text("1600,A,0,1e999,0,0;\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Non-finite"):
        parse_raw_file(source, {"A"}, expected_subject_id=1600)
