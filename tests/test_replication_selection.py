import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from fl_drift_poisoning.attribution import (
    CatBoostAttribution,
    RobustFeatureScaler,
    SumToZeroSoftmax,
)
from fl_drift_poisoning.data import SubjectWindows, compute_normalization, save_subject
from fl_drift_poisoning.experiment import AttributionBundle
from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    processed_data_identity,
    replication_provenance,
    replication_required_file_sha256,
    write_json,
    write_processed_manifest,
)

VALIDATION_SUBJECTS = [1, 8, 10, 15, 19, 21, 23, 24, 25, 27]


def _write_processed_fixture(path: Path) -> None:
    path.mkdir()
    for subject_id in VALIDATION_SUBJECTS:
        rng = np.random.default_rng(subject_id)
        labels = np.repeat(np.arange(5, dtype=np.int64), 35)
        save_subject(
            path / f"subject_{subject_id}.npz",
            SubjectWindows(
                rng.normal(size=(len(labels), 20, 3)).astype(np.float32),
                labels,
                rng.normal(size=(5, 20, 3)).astype(np.float32),
                np.arange(5, dtype=np.int64),
            ),
        )
    normalization = compute_normalization(path, VALIDATION_SUBJECTS, 1.0e-8)
    np.savez(path / "normalization.npz", mean=normalization.mean, std=normalization.std)
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": "UCI_HAPT",
                "synthetic_fixture": True,
                "reportable": False,
                "archive_sha256": "synthetic-archive",
                "included_subjects": VALIDATION_SUBJECTS,
            }
        ),
        encoding="utf-8",
    )
    write_processed_manifest(path)


def _write_candidate_pool(path: Path, processed_dir: Path) -> None:
    scaler = RobustFeatureScaler(
        epsilon_norm=1.0,
        medians=(0.0, 0.0, 0.0),
        mads=(1.0, 1.0, 1.0),
        epsilon_scale=1.0e-6,
        clip=5.0,
        temporal_enabled=True,
    )
    logistic = SumToZeroSoftmax(0.0001, 1.0e-12, 1.0e-6, 1000)
    logistic.coefficients = np.zeros((3, 4), dtype=np.float64)
    logistic.intercepts = np.zeros(3, dtype=np.float64)
    logistic.optimization = {"success": True}
    x = np.asarray(
        [
            [-2.0, -1.0, 0.0, 1.0],
            [-1.5, -0.5, 0.0, 1.0],
            [-1.0, -1.5, 0.0, 1.0],
            [1.5, -1.0, 0.0, 1.0],
            [2.0, -0.5, 0.0, 1.0],
            [1.0, -1.5, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.5, 1.5, 0.0, 1.0],
            [-0.5, 2.0, 0.0, 1.0],
        ]
    )
    y = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2])
    catboost = CatBoostAttribution(
        {
            "loss_function": "MultiClass",
            "iterations": 300,
            "learning_rate": 0.05,
            "random_seed": 20261022,
            "task_type": "CPU",
            "thread_count": 1,
            "allow_writing_files": False,
            "verbose": False,
            "use_best_model": False,
            "depth": 3,
            "l2_leaf_reg": 3.0,
        }
    ).fit(x, y)
    bundles = {
        "logistic_regression": [AttributionBundle(scaler, logistic, 0.5, 0.5).to_dict()],
        "catboost": [AttributionBundle(scaler, catboost, 0.5, 0.5).to_dict()],
    }
    provenance = replication_provenance(
        protocol_producing_commit="9abec71eef444de3d095dbfef7ea62bd7240f099",
        implementation_commit=None,
        processed_data_identity=processed_data_identity(processed_dir),
        required_file_sha256=replication_required_file_sha256(
            protocol=Path("REPLICATION_PROTOCOL.md"),
            config=Path("configs/replication.yaml"),
            splits=Path("configs/replication_splits.yaml"),
            feasibility=Path("provenance/hapt_feasibility.json"),
            raw_archive_sha256="synthetic-archive",
        ),
        config_paths=[Path("configs/replication.yaml")],
    )
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "replication_id": "hapt_prospective_conceptual_replication_v1",
                "synthetic_fixture": True,
                "reportable": False,
                "processed_data": processed_data_identity(processed_dir),
                "shared_scaler": scaler.to_dict(),
                "candidate_sets": bundles,
                "provenance": {
                    **provenance,
                },
            }
        ),
        encoding="utf-8",
    )
    _write_candidate_manifest(path, provenance)


def _write_candidate_manifest(path: Path, provenance: dict[str, object] | None = None) -> None:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    selected_provenance = provenance or artifact["provenance"]
    write_json(
        path.with_name(f"{path.stem}_manifest.json"),
        build_stage_manifest(
            stage="train_attribution_candidates",
            root=path.parent,
            files=[path],
            replication_id="hapt_prospective_conceptual_replication_v1",
            synthetic_fixture=True,
            provenance=selected_provenance,
        ),
    )


def test_replication_selection_uses_one_shared_synthetic_validation_trace(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    candidates = tmp_path / "candidate_pool.json"
    output = tmp_path / "selection"
    _write_processed_fixture(processed)
    _write_candidate_pool(candidates, processed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/select_replication_parameters.py",
            "--processed-dir",
            str(processed),
            "--candidates",
            str(candidates),
            "--output-dir",
            str(output),
            "--synthetic",
        ],
    )

    runpy.run_path("scripts/select_replication_parameters.py", run_name="__main__")

    result = json.loads((output / "validation_results.json").read_text(encoding="utf-8"))
    assert result["reportable"] is False
    assert result["trace_runs"] == 1
    assert result["thresholds"] == [0.3, 0.4]
    assert len(result["validation_grids"]["logistic_regression"]) == 4
    assert len(result["validation_grids"]["catboost"]) == 4
    assert len(result["run_level_results"]["logistic_regression"]) == 4
    assert len(result["run_level_results"]["catboost"]) == 4
    for family in ("logistic_regression", "catboost"):
        selected = json.loads(
            (output / f"selected_{family}_bundle.json").read_text(encoding="utf-8")
        )
        assert selected["bundle"]["model"]["model_family"] == family
        assert selected["provenance"]["validation_trace_sha256"] == result["trace_sha256"]


def test_replication_selection_requires_explicit_candidate_reportable_status(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    candidates = tmp_path / "candidate_pool.json"
    _write_processed_fixture(processed)
    _write_candidate_pool(candidates, processed)
    artifact = json.loads(candidates.read_text(encoding="utf-8"))
    del artifact["reportable"]
    candidates.write_text(json.dumps(artifact), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/select_replication_parameters.py",
            "--processed-dir",
            str(processed),
            "--candidates",
            str(candidates),
            "--output-dir",
            str(tmp_path / "selection"),
            "--synthetic",
        ],
    )

    with pytest.raises(ValueError, match="reportable status"):
        runpy.run_path("scripts/select_replication_parameters.py", run_name="__main__")


def test_replication_selection_rejects_candidate_outside_locked_grid(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    candidates = tmp_path / "candidate_pool.json"
    _write_processed_fixture(processed)
    _write_candidate_pool(candidates, processed)
    artifact = json.loads(candidates.read_text(encoding="utf-8"))
    artifact["candidate_sets"]["logistic_regression"][0]["model"]["regularization"] = 9.0
    candidates.write_text(json.dumps(artifact), encoding="utf-8")
    _write_candidate_manifest(candidates)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/select_replication_parameters.py",
            "--processed-dir",
            str(processed),
            "--candidates",
            str(candidates),
            "--output-dir",
            str(tmp_path / "selection"),
            "--synthetic",
        ],
    )

    with pytest.raises(ValueError, match="locked logistic grid"):
        runpy.run_path("scripts/select_replication_parameters.py", run_name="__main__")
