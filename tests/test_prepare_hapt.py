import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def _write_complete_hapt_fixture(path: Path) -> None:
    labels: list[str] = []
    source_activity_ids = (1, 6, 2, 4, 5)
    interval_length = 2_000
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for subject_id in range(1, 31):
            rows = "".join(
                f"{subject_id} {subject_id + 1} {subject_id + 2}\n"
                for _ in range(interval_length * len(source_activity_ids))
            )
            archive.writestr(f"RawData/acc_exp{subject_id:02d}_user{subject_id:02d}.txt", rows)
            for offset, activity_id in enumerate(source_activity_ids):
                start = offset * interval_length + 1
                end = start + interval_length - 1
                labels.append(f"{subject_id} {subject_id} {activity_id} {start} {end}")
        archive.writestr("RawData/labels.txt", "\n".join(labels) + "\n")


def test_prepare_hapt_cli_builds_nonreportable_synthetic_dataset(tmp_path: Path) -> None:
    archive = tmp_path / "hapt-fixture.zip"
    output = tmp_path / "processed"
    _write_complete_hapt_fixture(archive)

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_hapt.py",
            "--archive",
            str(archive),
            "--output-dir",
            str(output),
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset"] == "UCI_HAPT"
    assert metadata["synthetic_fixture"] is True
    assert metadata["reportable"] is False
    assert metadata["provenance"]["protocol_producing_commit"] == (
        "9abec71eef444de3d095dbfef7ea62bd7240f099"
    )
    assert metadata["provenance"]["implementation_commit"] is None
    assert len(metadata["provenance"]["environment"]["source_tree_sha256"]) == 64
    assert metadata["provenance"]["environment"]["catboost"] == "1.2.10"
    assert metadata["included_subjects"] == list(range(1, 31))
    assert metadata["window_counts"]["1"]["per_output_class"]["walking"] == {
        "evaluation_windows": 15,
        "stream_windows": 63,
    }

    with np.load(output / "subject_1.npz") as subject:
        assert subject["stream_x"].shape == (315, 20, 3)
        assert subject["evaluation_x"].shape == (75, 20, 3)
        assert np.bincount(subject["stream_y"], minlength=5).tolist() == [63] * 5
    with np.load(output / "normalization.npz") as normalization:
        np.testing.assert_allclose(normalization["mean"], [14.5, 15.5, 16.5])
    assert (output / "processed_manifest.json").is_file()


def test_prepare_hapt_cli_rejects_unlocked_protocol(tmp_path: Path) -> None:
    archive = tmp_path / "empty.zip"
    with ZipFile(archive, "w"):
        pass
    config = tmp_path / "replication.yaml"
    config.write_text(
        Path("configs/replication.yaml")
        .read_text(encoding="utf-8")
        .replace("prospective_locked_before_implementation", "draft_pending_review"),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_hapt.py",
            "--archive",
            str(archive),
            "--output-dir",
            str(tmp_path / "processed"),
            "--config",
            str(config),
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "prospective_locked_before_implementation" in completed.stderr


def test_prepare_hapt_cli_keeps_synthetic_data_out_of_reportable_path(tmp_path: Path) -> None:
    archive = tmp_path / "empty.zip"
    with ZipFile(archive, "w"):
        pass

    completed = subprocess.run(
        [sys.executable, "scripts/prepare_hapt.py", "--archive", str(archive), "--synthetic"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Synthetic HAPT output cannot use data/processed/hapt" in completed.stderr


def test_prepare_hapt_cli_rejects_changed_locked_config_bytes(tmp_path: Path) -> None:
    archive = tmp_path / "empty.zip"
    with ZipFile(archive, "w"):
        pass
    config = tmp_path / "replication.yaml"
    config.write_text(
        Path("configs/replication.yaml")
        .read_text(encoding="utf-8")
        .replace(
            "lying_replaces_wisdm_jogging_and_cross_dataset_classwise_effects_are_not_comparable",
            "changed_nonoperative_note",
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_hapt.py",
            "--archive",
            str(archive),
            "--output-dir",
            str(tmp_path / "processed"),
            "--config",
            str(config),
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "locked replication config sha-256 mismatch" in completed.stderr.lower()
