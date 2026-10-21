import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from fl_drift_poisoning.feasibility import (
    audit_hapt_window_feasibility,
    audit_subject_activity_coverage,
)


def test_ku_har_coverage_gate_counts_only_subjects_with_every_target_activity(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "trimmed.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        for name in (
            "0.Stand/1001_A_1.csv",
            "1.Sit/1001_B_1.csv",
            "0.Stand/1002_A_1.csv",
            "1.Sit/1002_B_1.csv",
            "11.Walk/1002_M_1.csv",
            "17.Table-tennis/1003_R_1.csv",
        ):
            handle.writestr(name, "0,0,0,0,0,0,0,0\n")

    result = audit_subject_activity_coverage(
        archive,
        target_activity_directories=("0.Stand", "1.Sit", "11.Walk"),
        minimum_eligible_subjects=2,
    )

    assert result["eligible_subject_ids"] == [1002]
    assert result["coverage_histogram"] == {"2": 1, "3": 1}
    assert result["observed_eligible_subjects"] == 1
    assert result["gate_passed"] is False


def test_ku_har_audit_cli_publishes_failed_gate_manifest(tmp_path: Path) -> None:
    archive = tmp_path / "trimmed.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        handle.writestr("0.Stand/1001_A_1.csv", "0,0,0,0,0,0,0,0\n")
    output = tmp_path / "audit.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/audit_ku_har.py",
            "--archive",
            str(archive),
            "--output",
            str(output),
            "--activity-directory",
            "0.Stand",
            "--activity-directory",
            "1.Sit",
            "--minimum-eligible-subjects",
            "2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert json.loads(output.read_text(encoding="utf-8"))["gate_passed"] is False


def test_hapt_audit_selects_longest_window_that_meets_resource_gate(tmp_path: Path) -> None:
    archive = tmp_path / "hapt.zip"
    labels = "\n".join(
        f"1 1 {activity} {start} {start + 100}"
        for activity, start in enumerate(range(1, 602, 120), start=1)
    )
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        handle.writestr("RawData/labels.txt", labels + "\n")
        handle.writestr("RawData/acc_exp01_user01.txt", "0 0 0\n" * 720)

    result = audit_hapt_window_feasibility(
        archive,
        source_sampling_hz=10,
        target_sampling_hz=10,
        stream_fraction=0.8,
        window_duration_candidates_seconds=(1, 2),
        stride_fraction=0.5,
        minimum_stream_windows_per_class=7,
        minimum_evaluation_windows_per_class=1,
        expected_subject_ids=(1,),
    )

    assert result["selected_window_duration_seconds"] == 2
    assert result["eligible_subject_ids"] == [1]
    assert result["gate_passed"] is True


def test_hapt_audit_cli_publishes_manifest_without_model_metrics(tmp_path: Path) -> None:
    archive = tmp_path / "hapt.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        handle.writestr("RawData/labels.txt", "1 1 1 1 100\n")
        handle.writestr("RawData/acc_exp01_user01.txt", "0 0 0\n" * 100)
    output = tmp_path / "audit.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/audit_hapt.py",
            "--archive",
            str(archive),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["gate_passed"] is False
    assert "model_metrics" not in manifest


def test_hapt_audit_rejects_zero_based_label_bounds(tmp_path: Path) -> None:
    archive = tmp_path / "hapt.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        handle.writestr("RawData/labels.txt", "1 1 1 0 99\n")
        handle.writestr("RawData/acc_exp01_user01.txt", "0 0 0\n" * 100)

    with pytest.raises(ValueError, match="bounds"):
        audit_hapt_window_feasibility(
            archive,
            source_sampling_hz=50,
            target_sampling_hz=20,
            stream_fraction=0.8,
            window_duration_candidates_seconds=(1,),
            stride_fraction=0.5,
            minimum_stream_windows_per_class=1,
            minimum_evaluation_windows_per_class=1,
            expected_subject_ids=(1,),
        )
