import json
import runpy
import sys
from pathlib import Path

import pytest

from fl_drift_poisoning.reproducibility import (
    build_stage_manifest,
    replication_provenance,
    replication_required_file_sha256,
    sha256_file,
    verify_reportable_archive_provenance,
    write_json,
)

SCALES = (0.25, 0.5, 1.0)
REGIMES = {
    "test_inverse_direction": "inverse_direction",
    "test_inverse_sign": "inverse_sign",
}


def test_reportable_provenance_rejects_an_unverified_raw_archive_hash() -> None:
    with pytest.raises(ValueError, match="raw HAPT archive"):
        verify_reportable_archive_provenance(
            {"raw_hapt_archive": "test-artifact-hash"}, "verified-official-hash"
        )


def test_reportable_provenance_accepts_the_verified_raw_archive_hash() -> None:
    verify_reportable_archive_provenance(
        {"raw_hapt_archive": "verified-official-hash"}, "verified-official-hash"
    )


def _model_rows(model: str, *, closed_loop: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    primary_differences = {0.25: (0.1, 0.3), 0.5: (0.2, 0.4), 1.0: (0.3, 0.5)}
    for regime, attack_family in REGIMES.items():
        for scale in SCALES:
            for replicate in range(2):
                difference = primary_differences[scale][replicate]
                macro_f1 = 0.4
                if model == "catboost":
                    macro_f1 += difference if regime == "test_inverse_sign" else 0.05
                row: dict[str, object] = {
                    "regime": regime,
                    "attack_family": attack_family,
                    "scale": scale,
                    "replicate": replicate,
                    "seed": 1000 + int(scale * 100) + replicate,
                    "attribution_macro_f1": macro_f1,
                    "attribution_f1_normal": macro_f1,
                    "attribution_f1_drift": macro_f1,
                    "attribution_f1_attack": macro_f1,
                    "poisoning_acceptance": 0.2,
                    "drift_to_attack_rejection": 0.1,
                    "penalized_detection_latency_score": 2.0,
                    "confusion_true_attack_pred_attack": 0.7,
                    "confusion_true_attack_pred_drift": 0.2,
                    "confusion_true_attack_pred_normal": 0.1,
                }
                if closed_loop:
                    row.update(
                        {
                            "empty_round_fraction": 0.0,
                            "post_drift_activity_macro_f1": macro_f1 - 0.05,
                        }
                    )
                rows.append(row)
    return rows


def _baseline_rows(policy: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    baseline = 0.30 if policy == "fedavg" else 0.35
    for regime, attack_family in REGIMES.items():
        for scale in SCALES:
            for replicate in range(2):
                rows.append(
                    {
                        "regime": regime,
                        "attack_family": attack_family,
                        "scale": scale,
                        "replicate": replicate,
                        "seed": 1000 + int(scale * 100) + replicate,
                        "empty_round_fraction": 0.0,
                        "post_drift_activity_macro_f1": baseline,
                    }
                )
    return rows


def _write_test_fixture(path: Path) -> None:
    fixed = {
        model: _model_rows(model, closed_loop=False)
        for model in ("logistic_regression", "catboost")
    }
    closed = {
        model: _model_rows(model, closed_loop=True) for model in ("logistic_regression", "catboost")
    }
    closed.update({policy: _baseline_rows(policy) for policy in ("fedavg", "coordinate_median")})
    processed = {
        "schema_version": 1,
        "manifest_sha256": "synthetic-manifest",
        "metadata_sha256": "synthetic-metadata",
    }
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
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "replication_id": "hapt_prospective_conceptual_replication_v1",
                "synthetic_fixture": True,
                "reportable": False,
                "subject_split": "validation",
                "processed_data": processed,
                "fixed_fedavg_trace_attribution": fixed,
                "closed_loop_policies": closed,
                "pairing": {
                    "same_seed_across_test_regimes": True,
                },
                "execution_profile": {
                    "rounds": 27,
                    "local_steps": 1,
                    "replicates": 2,
                    "attack_scales": list(SCALES),
                    "seed_namespace": "v04_hapt_test",
                },
                "input_sha256": {
                    "replication_config": sha256_file("configs/replication.yaml"),
                    "replication_protocol": sha256_file("REPLICATION_PROTOCOL.md"),
                    "splits": sha256_file("configs/replication_splits.yaml"),
                },
                "provenance": provenance,
            }
        ),
        encoding="utf-8",
    )
    write_json(
        path.with_name(f"{path.stem}_manifest.json"),
        build_stage_manifest(
            stage="run_test_id_and_test_is",
            root=path.parent,
            files=[path],
            replication_id="hapt_prospective_conceptual_replication_v1",
            synthetic_fixture=True,
            provenance=provenance,
        ),
    )


def test_replication_report_computes_locked_primary_estimand_without_scientific_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_results = tmp_path / "test_results.json"
    report_dir = tmp_path / "report"
    _write_test_fixture(test_results)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/generate_replication_report.py",
            "--test",
            str(test_results),
            "--output-dir",
            str(report_dir),
            "--synthetic",
        ],
    )

    runpy.run_path("scripts/generate_replication_report.py", run_name="__main__")

    summary = json.loads((report_dir / "report_summary.json").read_text(encoding="utf-8"))
    primary = summary["primary_outcome"]
    assert primary["arm"] == "fixed_fedavg_trace_attribution"
    assert primary["regime"] == "test_inverse_sign"
    assert primary["metric"] == "attribution_macro_f1"
    assert primary["mean_difference"] == pytest.approx(0.3)
    assert primary["degrees_of_freedom"] == pytest.approx(3.0)
    assert primary["ci_low"] == pytest.approx(0.116261377, abs=1.0e-8)
    assert primary["ci_high"] == pytest.approx(0.483738623, abs=1.0e-8)
    assert primary["criterion_satisfied"] is True
    assert primary["scientific_verdict"] == "not_applicable_synthetic"
    assert summary["pool_with_wisdm_effect"] is False

    expected_outputs = {
        "normalized_confusion_matrices.csv",
        "paired_downstream_differences.csv",
        "paired_model_differences.csv",
        "report_manifest.json",
        "report_summary.json",
        "test_metrics_by_scale.csv",
    }
    assert {path.name for path in report_dir.iterdir()} == expected_outputs
    manifest = json.loads((report_dir / "report_manifest.json").read_text(encoding="utf-8"))
    assert manifest["reportable"] is False
    assert manifest["input_sha256"]["test_results"] == sha256_file(test_results)
    assert set(manifest["output_sha256"]) == expected_outputs - {"report_manifest.json"}
