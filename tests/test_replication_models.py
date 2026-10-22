import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    replication_provenance,
    replication_required_file_sha256,
    write_json,
)


def _logistic_bundle() -> dict[str, object]:
    scaler = {
        "epsilon_norm": 1.0,
        "medians": [0.0, 0.0, 0.0],
        "mads": [1.0, 1.0, 1.0],
        "epsilon_scale": 1.0e-6,
        "clip": 5.0,
        "temporal_enabled": False,
    }
    model = {
        "model_family": "logistic_regression",
        "regularization": 0.0001,
        "function_tolerance": 1.0e-12,
        "gradient_tolerance": 1.0e-6,
        "max_iterations": 1000,
        "coefficients": [[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]],
        "intercepts": [0.0, 0.0, 0.0],
        "optimization": {"success": True},
    }
    return {
        "scaler": scaler,
        "model": model,
        "tau_attack": 0.5,
        "tau_drift": 0.5,
    }


def _write_training_manifest(training_dir: Path) -> None:
    processed = {"manifest_sha256": "fixture"}
    provenance = replication_provenance(
        protocol_producing_commit="9abec71eef444de3d095dbfef7ea62bd7240f099",
        implementation_commit=None,
        processed_data_identity=processed,
        required_file_sha256=replication_required_file_sha256(
            protocol=Path("REPLICATION_PROTOCOL.md"),
            config=Path("configs/replication.yaml"),
            splits=Path("configs/replication_splits.yaml"),
            feasibility=Path("provenance/hapt_feasibility.json"),
            raw_archive_sha256="synthetic-archive",
        ),
        config_paths=[Path("configs/replication.yaml")],
    )
    source = json.loads((training_dir / "candidates.json").read_text(encoding="utf-8"))
    source["provenance"] = provenance
    (training_dir / "candidates.json").write_text(json.dumps(source), encoding="utf-8")
    (training_dir / "raw_feature_records.jsonl").write_text("{}\n", encoding="utf-8")
    write_json(
        training_dir / "training_manifest.json",
        build_stage_manifest(
            stage="generate_training_features",
            root=training_dir,
            files=[
                training_dir / "training_features.npz",
                training_dir / "candidates.json",
                training_dir / "raw_feature_records.jsonl",
            ],
            replication_id="hapt_prospective_conceptual_replication_v1",
            synthetic_fixture=True,
            provenance=provenance,
        ),
    )


def test_replication_candidate_stage_fits_both_families_on_shared_features(
    tmp_path: Path,
) -> None:
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    x = np.asarray(
        [
            [-2.0, -1.0],
            [-1.5, -0.5],
            [-1.0, -1.5],
            [1.5, -1.0],
            [2.0, -0.5],
            [1.0, -1.5],
            [0.0, 1.0],
            [0.5, 1.5],
            [-0.5, 2.0],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    np.savez_compressed(training_dir / "training_features.npz", x=x, y=y)
    (training_dir / "candidates.json").write_text(
        json.dumps(
            {
                "smoke_run": True,
                "processed_data": {"manifest_sha256": "fixture"},
                "candidates": [_logistic_bundle()],
                "scaler": _logistic_bundle()["scaler"],
            }
        ),
        encoding="utf-8",
    )
    _write_training_manifest(training_dir)
    output = tmp_path / "replication_candidates.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/train_replication_candidates.py",
            "--training-dir",
            str(training_dir),
            "--output",
            str(output),
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["reportable"] is False
    assert artifact["class_counts"] == {"0": 3, "1": 3, "2": 3}
    assert len(artifact["candidate_sets"]["logistic_regression"]) == 1
    assert len(artifact["candidate_sets"]["catboost"]) == 1
    assert artifact["candidate_sets"]["catboost"][0]["model"]["class_order"] == [0, 1, 2]
    assert (
        artifact["candidate_sets"]["logistic_regression"][0]["scaler"]
        == artifact["candidate_sets"]["catboost"][0]["scaler"]
    )
    assert output.with_name("replication_candidates_manifest.json").is_file()


def test_replication_candidate_stage_rejects_a_logistic_scaler_mismatch(
    tmp_path: Path,
) -> None:
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    np.savez_compressed(
        training_dir / "training_features.npz",
        x=np.asarray([[-1.0, 0.0], [-0.5, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]]),
        y=np.asarray([0, 0, 1, 1, 2, 2]),
    )
    bundle = _logistic_bundle()
    bundle["scaler"] = {**bundle["scaler"], "clip": 4.0}
    source_scaler = {**_logistic_bundle()["scaler"], "temporal_enabled": False}
    source_scaler["medians"] = [0.0, 0.0, 0.0]
    (training_dir / "candidates.json").write_text(
        json.dumps(
            {
                "smoke_run": True,
                "processed_data": {"manifest_sha256": "fixture"},
                "candidates": [bundle],
                "scaler": source_scaler,
            }
        ),
        encoding="utf-8",
    )
    _write_training_manifest(training_dir)

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/train_replication_candidates.py",
            "--training-dir",
            str(training_dir),
            "--output",
            str(tmp_path / "result.json"),
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "shared training scaler" in completed.stderr


def test_replication_candidate_stage_rejects_training_features_changed_after_manifest(
    tmp_path: Path,
) -> None:
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    np.savez_compressed(
        training_dir / "training_features.npz",
        x=np.asarray([[-1.0, 0.0], [-0.5, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]]),
        y=np.asarray([0, 0, 1, 1, 2, 2]),
    )
    bundle = _logistic_bundle()
    (training_dir / "candidates.json").write_text(
        json.dumps(
            {
                "smoke_run": True,
                "processed_data": {"manifest_sha256": "fixture"},
                "candidates": [bundle],
                "scaler": bundle["scaler"],
            }
        ),
        encoding="utf-8",
    )
    _write_training_manifest(training_dir)
    with (training_dir / "training_features.npz").open("ab") as handle:
        handle.write(b"post-manifest-mutation")

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/train_replication_candidates.py",
            "--training-dir",
            str(training_dir),
            "--output",
            str(tmp_path / "result.json"),
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Stage artifact SHA-256 mismatch" in completed.stderr


def test_replication_candidate_stage_keeps_synthetic_output_out_of_reportable_root(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/train_replication_candidates.py",
            "--training-dir",
            str(tmp_path),
            "--output",
            "artifacts/v0.4/training/candidates.json",
            "--synthetic",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Synthetic candidate output cannot use artifacts/v0.4" in completed.stderr


def test_replication_candidate_stage_requires_reportable_root_for_real_output(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/train_replication_candidates.py",
            "--training-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "candidates.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Reportable candidate output must use artifacts/v0.4" in completed.stderr
