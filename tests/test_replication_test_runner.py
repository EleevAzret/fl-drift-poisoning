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

SYNTHETIC_SUBJECTS = [1, 8, 10, 15, 19, 21, 23, 24, 25, 27]


def _write_processed_fixture(path: Path) -> None:
    path.mkdir()
    for subject_id in SYNTHETIC_SUBJECTS:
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
    normalization = compute_normalization(path, SYNTHETIC_SUBJECTS, 1.0e-8)
    np.savez(path / "normalization.npz", mean=normalization.mean, std=normalization.std)
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": "UCI_HAPT",
                "synthetic_fixture": True,
                "reportable": False,
                "archive_sha256": "synthetic-archive",
                "included_subjects": SYNTHETIC_SUBJECTS,
            }
        ),
        encoding="utf-8",
    )
    write_processed_manifest(path)


def _write_selected_bundles(path: Path, processed_dir: Path) -> None:
    path.mkdir()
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
    common = {
        **provenance,
        "synthetic_fixture": True,
        "reportable": False,
        "replication_id": "hapt_prospective_conceptual_replication_v1",
        "selection_arm": "fixed_fedavg_trace_attribution",
        "validation_trace_sha256": "synthetic-validation-trace",
        "processed_data": processed_data_identity(processed_dir),
    }
    bundles = {
        "logistic_regression": AttributionBundle(scaler, logistic, 0.4, 0.3),
        "catboost": AttributionBundle(scaler, catboost, 0.3, 0.3),
    }
    for family, bundle in bundles.items():
        (path / f"selected_{family}_bundle.json").write_text(
            json.dumps(
                {
                    "bundle": bundle.to_dict(),
                    "provenance": {**common, "model_family": family},
                }
            ),
            encoding="utf-8",
        )
    (path / "fixed_validation_traces.jsonl").write_text("{}\n", encoding="utf-8")
    write_json(path / "validation_results.json", {"synthetic_fixture": True})
    write_json(
        path / "selection_manifest.json",
        build_stage_manifest(
            stage="select_on_validation",
            root=path,
            files=[
                path / "fixed_validation_traces.jsonl",
                path / "validation_results.json",
                path / "selected_logistic_regression_bundle.json",
                path / "selected_catboost_bundle.json",
            ],
            replication_id="hapt_prospective_conceptual_replication_v1",
            synthetic_fixture=True,
            provenance=provenance,
        ),
    )


def test_replication_test_runner_preserves_pairing_across_both_synthetic_regimes(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    selection = tmp_path / "selection"
    output = tmp_path / "test_results.json"
    _write_processed_fixture(processed)
    _write_selected_bundles(selection, processed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/run_replication_tests.py",
            "--processed-dir",
            str(processed),
            "--selection-dir",
            str(selection),
            "--output",
            str(output),
            "--synthetic",
        ],
    )

    runpy.run_path("scripts/run_replication_tests.py", run_name="__main__")

    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["reportable"] is False
    assert result["subject_split"] == "validation"
    expected_regimes = {"test_inverse_direction", "test_inverse_sign"}
    for rows in result["fixed_fedavg_trace_attribution"].values():
        assert len(rows) == 2
        assert {row["regime"] for row in rows} == expected_regimes
    for rows in result["closed_loop_policies"].values():
        assert len(rows) == 2
        assert {row["regime"] for row in rows} == expected_regimes
    logistic_fixed = result["fixed_fedavg_trace_attribution"]["logistic_regression"]
    assert logistic_fixed[0]["seed"] == logistic_fixed[1]["seed"]
    assert result["pairing"]["same_seed_across_test_regimes"] is True
    assert output.with_name("test_results_manifest.json").is_file()


def test_replication_test_runner_rejects_bundle_changed_after_selection_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    selection = tmp_path / "selection"
    _write_processed_fixture(processed)
    _write_selected_bundles(selection, processed)
    bundle = selection / "selected_catboost_bundle.json"
    bundle.write_text(bundle.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/run_replication_tests.py",
            "--processed-dir",
            str(processed),
            "--selection-dir",
            str(selection),
            "--output",
            str(tmp_path / "test_results.json"),
            "--synthetic",
        ],
    )

    with pytest.raises(ValueError, match="Stage artifact SHA-256 mismatch"):
        runpy.run_path("scripts/run_replication_tests.py", run_name="__main__")
