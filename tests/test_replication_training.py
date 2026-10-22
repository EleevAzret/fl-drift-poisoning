import json
import runpy
import sys
from pathlib import Path

import numpy as np

from fl_drift_poisoning.data import SubjectWindows, compute_normalization, save_subject
from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    processed_data_identity,
    replication_provenance,
    replication_required_file_sha256,
    write_json,
    write_processed_manifest,
)

TRAIN_SUBJECTS = [4, 6, 9, 12, 13, 16, 17, 18, 22, 28]


def _write_processed_fixture(path: Path) -> None:
    path.mkdir()
    for subject_id in TRAIN_SUBJECTS:
        rng = np.random.default_rng(subject_id)
        labels = np.repeat(np.arange(5, dtype=np.int64), 35)
        stream_x = rng.normal(size=(len(labels), 20, 3)).astype(np.float32)
        evaluation_y = np.arange(5, dtype=np.int64)
        evaluation_x = rng.normal(size=(5, 20, 3)).astype(np.float32)
        save_subject(
            path / f"subject_{subject_id}.npz",
            SubjectWindows(stream_x, labels, evaluation_x, evaluation_y),
        )
    normalization = compute_normalization(path, TRAIN_SUBJECTS, 1.0e-8)
    np.savez(path / "normalization.npz", mean=normalization.mean, std=normalization.std)
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": "UCI_HAPT",
                "synthetic_fixture": True,
                "reportable": False,
                "archive_sha256": "synthetic-archive",
                "included_subjects": TRAIN_SUBJECTS,
            }
        ),
        encoding="utf-8",
    )
    write_processed_manifest(path)
    identity = processed_data_identity(path)
    provenance = replication_provenance(
        protocol_producing_commit="9abec71eef444de3d095dbfef7ea62bd7240f099",
        implementation_commit=None,
        processed_data_identity=identity,
        required_file_sha256=replication_required_file_sha256(
            protocol=Path("REPLICATION_PROTOCOL.md"),
            config=Path("configs/replication.yaml"),
            splits=Path("configs/replication_splits.yaml"),
            feasibility=Path("provenance/hapt_feasibility.json"),
            raw_archive_sha256="synthetic-archive",
        ),
        config_paths=[Path("configs/replication.yaml")],
    )
    write_json(
        path / "prepare_manifest.json",
        build_stage_manifest(
            stage="prepare_hapt",
            root=path,
            files=[path / "metadata.json", path / "processed_manifest.json"],
            replication_id="hapt_prospective_conceptual_replication_v1",
            synthetic_fixture=True,
            provenance=provenance,
        ),
    )


def test_replication_training_stage_publishes_synthetic_hapt_features(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    output = tmp_path / "training"
    _write_processed_fixture(processed)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/generate_replication_training.py",
            "--processed-dir",
            str(processed),
            "--output-dir",
            str(output),
            "--synthetic",
        ],
    )
    runpy.run_path("scripts/generate_replication_training.py", run_name="__main__")
    artifact = json.loads((output / "candidates.json").read_text(encoding="utf-8"))
    assert artifact["synthetic_fixture"] is True
    assert artifact["reportable"] is False
    assert artifact["class_counts"] == {"0": 258, "1": 6, "2": 6}
    assert len(artifact["runs"]) == 1
    assert len(artifact["candidates"]) == 1
    assert artifact["candidates"][0]["model"]["model_family"] == "logistic_regression"

    with np.load(output / "training_features.npz") as features:
        assert features["x"].shape == (270, 4)
        assert features["y"].shape == (270,)
        assert np.bincount(features["y"], minlength=3).tolist() == [258, 6, 6]
    assert sum(1 for _ in (output / "raw_feature_records.jsonl").open()) == 270
    assert (output / "training_manifest.json").is_file()
