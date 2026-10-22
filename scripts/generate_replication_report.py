#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fl_drift_poisoning.config import load_yaml, validate_replication_config
from fl_drift_poisoning.io import load_json
from fl_drift_poisoning.reporting import (
    RUN_METADATA,
    long_summary_rows,
    paired_difference,
    rows_at_scale,
    stratified_paired_difference,
)
from fl_drift_poisoning.reproducibility import (
    derive_seed,
    environment_manifest,
    producing_commit,
    replace_directory_atomically,
    replication_provenance,
    replication_required_file_sha256,
    require_active_replication_run,
    require_clean_commit,
    sha256_file,
    verify_replication_provenance,
    verify_reportable_archive_provenance,
    verify_stage_manifest,
    write_json,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the locked HAPT conceptual-replication report."
    )
    parser.add_argument("--test", type=Path, default=Path("artifacts/v0.4/test_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v0.4/report"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/replication.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/replication_splits.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("REPLICATION_PROTOCOL.md"))
    parser.add_argument(
        "--lock-manifest",
        type=Path,
        default=Path("provenance/replication_lock.json"),
    )
    parser.add_argument("--archive", type=Path, default=Path("data/raw/hapt/uci_hapt_341.zip"))
    parser.add_argument(
        "--environment-log",
        type=Path,
        default=Path("artifacts/v0.4/logs/environment.txt"),
    )
    return parser.parse_args(argv)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty table: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _verify_hash(path: Path, expected: object, name: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing locked {name}: {path}")
    digest = sha256_file(path)
    if digest != str(expected):
        raise ValueError(f"Locked {name} SHA-256 mismatch: {path}")
    return digest


def _regime_rows(rows: list[dict[str, object]], regime: str) -> list[dict[str, object]]:
    selected = [row for row in rows if row.get("regime") == regime]
    if not selected:
        raise ValueError(f"No rows exist for regime {regime}")
    return selected


def _run_index(rows: list[dict[str, object]]) -> dict[tuple[str, float, int], int]:
    index: dict[tuple[str, float, int], int] = {}
    for row in rows:
        key = (str(row["regime"]), float(row["scale"]), int(row["replicate"]))
        if key in index:
            raise ValueError(f"Duplicate test run: {key}")
        index[key] = int(row["seed"])
    return index


def _validate_artifact(
    artifact: dict[str, Any], config: dict[str, Any], *, synthetic: bool
) -> tuple[dict[str, list[dict[str, object]]], dict[str, list[dict[str, object]]]]:
    if artifact.get("schema_version") != 1:
        raise ValueError("Unsupported replication test artifact schema")
    if artifact.get("replication_id") != config["replication_id"]:
        raise ValueError("Test artifact belongs to another replication protocol")
    if artifact.get("synthetic_fixture") is not synthetic:
        raise ValueError("Test artifact synthetic status does not match report mode")
    if artifact.get("reportable") is not (not synthetic):
        raise ValueError("Test artifact reportable status does not match report mode")
    expected_split = "validation" if synthetic else "test"
    if artifact.get("subject_split") != expected_split:
        raise ValueError(f"Replication report requires the {expected_split} subject split")
    processed_data = artifact.get("processed_data")
    if (
        not isinstance(processed_data, dict)
        or processed_data.get("schema_version") != 1
        or not processed_data.get("manifest_sha256")
        or not processed_data.get("metadata_sha256")
    ):
        raise ValueError("Test artifact has no valid processed-data identity")
    pairing = artifact.get("pairing")
    if not isinstance(pairing, dict) or pairing.get("same_seed_across_test_regimes") is not True:
        raise ValueError("Test artifact does not certify paired seeds across regimes")

    fixed = artifact.get("fixed_fedavg_trace_attribution")
    closed = artifact.get("closed_loop_policies")
    if not isinstance(fixed, dict) or set(fixed) != {"logistic_regression", "catboost"}:
        raise ValueError("Test artifact has invalid fixed-trace policies")
    if not isinstance(closed, dict) or set(closed) != {
        "logistic_regression",
        "catboost",
        "fedavg",
        "coordinate_median",
    }:
        raise ValueError("Test artifact has invalid closed-loop policies")
    if not all(isinstance(rows, list) and rows for rows in (*fixed.values(), *closed.values())):
        raise ValueError("Every replication policy requires nonempty test rows")

    typed_fixed = {str(key): list(value) for key, value in fixed.items()}
    typed_closed = {str(key): list(value) for key, value in closed.items()}
    reference = _run_index(typed_fixed["logistic_regression"])
    for policy, rows in {**typed_fixed, **typed_closed}.items():
        if _run_index(rows) != reference:
            raise ValueError(f"Policy {policy} is not paired on identical test run identifiers")

    regimes = {
        "test_inverse_direction": str(config["event"]["training_attack"]),
        "test_inverse_sign": str(config["event"]["held_out_attack"]),
    }
    scales = {float(value) for value in config["event"]["attack_scales"]}
    for rows in (*typed_fixed.values(), *typed_closed.values()):
        for row in rows:
            regime = str(row["regime"])
            if regime not in regimes or row.get("attack_family") != regimes[regime]:
                raise ValueError("A test row has an invalid regime or attack family")
            if float(row["scale"]) not in scales:
                raise ValueError("A test row uses a scale outside the locked protocol")
    replicates = {key[2] for key in reference}
    expected_design = {
        (regime, scale, replicate)
        for regime in regimes
        for scale in scales
        for replicate in replicates
    }
    if set(reference) != expected_design:
        raise ValueError("Test artifact does not contain a complete regime-by-scale design")
    for scale, replicate in {(key[1], key[2]) for key in reference}:
        seeds = {reference[(regime, scale, replicate)] for regime in regimes}
        if len(seeds) != 1:
            raise ValueError("Test-ID and Test-IS do not share the locked paired seed")

    if not synthetic:
        expected_replicates = set(range(int(config["replicates"]["test"])))
        if replicates != expected_replicates:
            raise ValueError("Reportable test artifact has invalid replicate indices")
        expected_runs = len(regimes) * len(scales) * int(config["replicates"]["test"])
        if len(reference) != expected_runs:
            raise ValueError("Reportable test artifact has an incomplete replicate design")
        randomness = config["randomness"]
        for (_, scale, replicate), seed in reference.items():
            expected_seed = derive_seed(
                int(randomness["master_seed"]),
                str(randomness["namespaces"]["test"]),
                replicate,
                scale,
            )
            if seed != expected_seed:
                raise ValueError("Reportable test artifact has a seed outside the locked schedule")
    return typed_fixed, typed_closed


def _paired_model_rows(
    arm: str,
    policies: dict[str, list[dict[str, object]]],
    regimes: list[str],
    scales: list[float],
    confidence: float,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    metrics = sorted(
        (set(policies["catboost"][0]) & set(policies["logistic_regression"][0])) - RUN_METADATA
    )
    for regime in regimes:
        left = _regime_rows(policies["catboost"], regime)
        right = _regime_rows(policies["logistic_regression"], regime)
        for metric in metrics:
            output.append(
                {
                    "arm": arm,
                    "comparison": "catboost_minus_logistic_regression",
                    "regime": regime,
                    "scope": "equal_weight_scales",
                    "scale": "all",
                    "metric": metric,
                    **stratified_paired_difference(left, right, metric, confidence),
                }
            )
            for scale in scales:
                output.append(
                    {
                        "arm": arm,
                        "comparison": "catboost_minus_logistic_regression",
                        "regime": regime,
                        "scope": f"scale_{scale:.2f}",
                        "scale": scale,
                        "metric": metric,
                        **paired_difference(
                            rows_at_scale(left, scale),
                            rows_at_scale(right, scale),
                            metric,
                            confidence,
                        ),
                    }
                )
    return output


def _primary_outcome(
    row: dict[str, object], confirmation_rule: str, *, synthetic: bool
) -> dict[str, object]:
    estimate = float(row["mean_difference"])
    ci_low = float(row["ci_low"])
    criterion_satisfied = estimate > 0.0 and ci_low > 0.0
    if synthetic:
        verdict = "not_applicable_synthetic"
    elif criterion_satisfied:
        verdict = "confirmed"
    elif estimate <= 0.0:
        verdict = "failed_replication"
    else:
        verdict = "inconclusive"
    return {
        **row,
        "confirmation_rule": confirmation_rule,
        "criterion_satisfied": criterion_satisfied,
        "scientific_verdict": verdict,
    }


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    splits = load_yaml(args.splits)
    validate_replication_config(config, splits)
    with args.lock_manifest.open(encoding="utf-8") as handle:
        lock = json.load(handle)
    locked_files = lock.get("file_sha256") if isinstance(lock, dict) else None
    if not isinstance(locked_files, dict) or lock.get("schema_version") != 1:
        raise ValueError("Invalid replication lock manifest")

    verified_files = {
        "replication_config": _verify_hash(
            args.config, locked_files["configs/replication.yaml"], "replication config"
        ),
        "replication_protocol": _verify_hash(
            args.protocol, locked_files["REPLICATION_PROTOCOL.md"], "replication protocol"
        ),
        "splits": _verify_hash(
            args.splits, locked_files["configs/replication_splits.yaml"], "replication splits"
        ),
        "feasibility": _verify_hash(
            Path(str(config["feasibility"]["manifest"])),
            locked_files["provenance/hapt_feasibility.json"],
            "HAPT feasibility manifest",
        ),
    }
    output_root = Path(str(config["output_root"])).resolve()
    if args.synthetic and args.output_dir.resolve().is_relative_to(output_root):
        raise ValueError(f"Synthetic report cannot use {config['output_root']}")
    if not args.synthetic and not args.output_dir.resolve().is_relative_to(output_root):
        raise ValueError(f"Reportable output must use {config['output_root']}")
    if not args.synthetic:
        verified_files["raw_hapt_archive"] = _verify_hash(
            args.archive, config["dataset"]["archive_sha256"], "raw HAPT archive"
        )

    artifact = load_json(args.test)
    fixed, closed = _validate_artifact(artifact, config, synthetic=args.synthetic)
    artifact_hashes = artifact.get("input_sha256")
    if not isinstance(artifact_hashes, dict):
        raise ValueError("Test artifact has no input hashes")
    for key in ("replication_config", "replication_protocol", "splits"):
        if artifact_hashes.get(key) != verified_files[key]:
            raise ValueError(f"Test artifact has a different locked {key}")

    provenance = artifact.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Test artifact has no provenance")
    protocol_commit = str(lock.get("protocol_producing_commit"))
    if producing_commit(args.protocol) != protocol_commit:
        raise RuntimeError("Protocol-producing commit does not match the replication lock")
    if provenance.get("protocol_producing_commit") != protocol_commit:
        raise ValueError("Test artifact has a different protocol-producing commit")
    current_environment = environment_manifest(
        [args.config, args.splits, args.protocol], full_execution_tree=True
    )
    if args.synthetic:
        implementation_commit = None
    else:
        implementation_commit = require_clean_commit()
        require_active_replication_run(
            ledger_path=Path("provenance/runtime/replication_endpoint_ledger.json"),
            replication_id=config["replication_id"],
            implementation_commit=implementation_commit,
            stage="generate_replication_report",
        )
        if provenance.get("implementation_commit") != implementation_commit:
            raise ValueError("Test artifact came from another implementation commit")
        test_environment = provenance.get("environment")
        if not isinstance(test_environment, dict):
            raise ValueError("Test artifact has no environment manifest")
        for key in ("git_commit", "source_tree_sha256"):
            if test_environment.get(key) != current_environment.get(key):
                raise ValueError(f"Test artifact has a different {key}")

    upstream_required = provenance.get("required_file_sha256")
    upstream_processed = provenance.get("processed_data_identity")
    if not isinstance(upstream_required, dict) or not isinstance(upstream_processed, dict):
        raise ValueError("Test artifact has incomplete replication provenance")
    if args.synthetic:
        raw_archive_sha256 = str(upstream_required.get("raw_hapt_archive"))
    else:
        verified_archive_sha256 = verified_files["raw_hapt_archive"]
        verify_reportable_archive_provenance(upstream_required, verified_archive_sha256)
        raw_archive_sha256 = verified_archive_sha256
    required_file_sha256 = replication_required_file_sha256(
        protocol=args.protocol,
        config=args.config,
        splits=args.splits,
        feasibility=Path(str(config["feasibility"]["manifest"])),
        raw_archive_sha256=raw_archive_sha256,
    )
    current_provenance = replication_provenance(
        protocol_producing_commit=protocol_commit,
        implementation_commit=implementation_commit,
        processed_data_identity=upstream_processed,
        required_file_sha256=required_file_sha256,
        config_paths=[args.config, args.splits, args.protocol],
    )
    verify_replication_provenance(provenance, current_provenance)
    test_manifest = verify_stage_manifest(
        args.test.with_name(f"{args.test.stem}_manifest.json"),
        root=args.test.parent,
        expected_stage="run_test_id_and_test_is",
        expected_replication_id=config["replication_id"],
        synthetic_fixture=args.synthetic,
        required_files={args.test.name},
    )
    verify_replication_provenance(test_manifest["provenance"], current_provenance)
    if not args.synthetic and not args.environment_log.is_file():
        raise FileNotFoundError("Reportable report requires the captured environment log")

    analysis = config["analysis"]
    confidence = float(analysis["confidence_level"])
    scales = [float(value) for value in config["event"]["attack_scales"]]
    regimes = ["test_inverse_direction", "test_inverse_sign"]

    summary_rows: list[dict[str, object]] = []
    for arm, policies in (
        ("fixed_fedavg_trace_attribution", fixed),
        ("closed_loop_filtering_policy", closed),
    ):
        for policy, rows in policies.items():
            for regime in regimes:
                selected = _regime_rows(rows, regime)
                for scale in scales:
                    for row in long_summary_rows(
                        policy,
                        regime,
                        rows_at_scale(selected, scale),
                        confidence,
                        scale,
                    ):
                        row["arm"] = arm
                        row["attack_family"] = selected[0]["attack_family"]
                        summary_rows.append(row)

    model_differences = _paired_model_rows(
        "fixed_fedavg_trace_attribution", fixed, regimes, scales, confidence
    )
    model_differences.extend(
        _paired_model_rows("closed_loop_filtering_policy", closed, regimes, scales, confidence)
    )
    primary_spec = analysis["primary_estimand"]
    primary_matches = [
        row
        for row in model_differences
        if row["arm"] == primary_spec["arm"]
        and row["regime"] == primary_spec["regime"]
        and row["metric"] == primary_spec["metric"]
        and row["comparison"] == primary_spec["contrast"]
        and row["scale"] == "all"
    ]
    if len(primary_matches) != 1:
        raise RuntimeError("The prespecified primary estimand is missing or duplicated")
    primary = _primary_outcome(
        primary_matches[0], str(analysis["confirmation_rule"]), synthetic=args.synthetic
    )

    downstream_rows: list[dict[str, object]] = []
    downstream_metric = "post_drift_activity_macro_f1"
    for regime in regimes:
        for model in ("logistic_regression", "catboost"):
            model_rows = _regime_rows(closed[model], regime)
            for baseline in ("fedavg", "coordinate_median"):
                baseline_rows = _regime_rows(closed[baseline], regime)
                downstream_rows.append(
                    {
                        "comparison": f"{model}_minus_{baseline}",
                        "regime": regime,
                        "scope": "equal_weight_scales",
                        "scale": "all",
                        "metric": downstream_metric,
                        **stratified_paired_difference(
                            model_rows, baseline_rows, downstream_metric, confidence
                        ),
                    }
                )
                for scale in scales:
                    downstream_rows.append(
                        {
                            "comparison": f"{model}_minus_{baseline}",
                            "regime": regime,
                            "scope": f"scale_{scale:.2f}",
                            "scale": scale,
                            "metric": downstream_metric,
                            **paired_difference(
                                rows_at_scale(model_rows, scale),
                                rows_at_scale(baseline_rows, scale),
                                downstream_metric,
                                confidence,
                            ),
                        }
                    )

    confusion_rows: list[dict[str, object]] = []
    prefix = "confusion_true_"
    for row in summary_rows:
        metric = str(row["metric"])
        if metric.startswith(prefix):
            truth, prediction = metric[len(prefix) :].split("_pred_")
            confusion_rows.append(
                {
                    "arm": row["arm"],
                    "policy": row["policy"],
                    "regime": row["scope"],
                    "attack_family": row["attack_family"],
                    "scale": row["scale"],
                    "true_class": truth,
                    "predicted_class": prediction,
                    "mean": row["mean"],
                    "ci_low": row["ci_low"],
                    "ci_high": row["ci_high"],
                    "runs": row["runs"],
                }
            )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-staging-", dir=args.output_dir.parent)
    )
    try:
        _write_csv(staging / "test_metrics_by_scale.csv", summary_rows)
        _write_csv(staging / "paired_model_differences.csv", model_differences)
        _write_csv(staging / "paired_downstream_differences.csv", downstream_rows)
        _write_csv(staging / "normalized_confusion_matrices.csv", confusion_rows)
        write_json(
            staging / "report_summary.json",
            {
                "schema_version": 1,
                "replication_id": config["replication_id"],
                "synthetic_fixture": args.synthetic,
                "reportable": not args.synthetic,
                "primary_outcome": primary,
                "pool_with_wisdm_effect": bool(analysis["pool_with_wisdm_effect"]),
                "test_metrics_by_scale": summary_rows,
                "paired_model_differences": model_differences,
                "paired_downstream_differences": downstream_rows,
                "interpretation_guardrails": [
                    (
                        "This is a prospective conceptual replication on HAPT, not a pooled "
                        "extension of WISDM."
                    ),
                    "Test-ID denotes only the attack family; all reported subjects are held out.",
                    "The fixed-trace arm compares classifiers on identical ordered FedAvg records.",
                    (
                        "Closed-loop results compare complete filtering policies on paired random "
                        "streams."
                    ),
                    (
                        "Attack scales are family-specific and are not geometry-matched across "
                        "regimes."
                    ),
                    (
                        "Intervals quantify simulation variation conditional on ten fixed test "
                        "subjects."
                    ),
                    "Synthetic reports validate computation only and carry no scientific verdict.",
                ],
            },
        )
        output_hashes = {
            path.name: sha256_file(path) for path in sorted(staging.iterdir()) if path.is_file()
        }
        write_json(
            staging / "report_manifest.json",
            {
                "schema_version": 1,
                "replication_id": config["replication_id"],
                "reportable": not args.synthetic,
                "processed_data": artifact.get("processed_data"),
                "protocol_producing_commit": protocol_commit,
                "implementation_commit": implementation_commit,
                "input_sha256": {
                    "test_results": sha256_file(args.test),
                    **verified_files,
                    "generator": sha256_file(Path(__file__)),
                    "source_tree": str(current_provenance["source_tree_sha256"]),
                    "environment_log": (
                        sha256_file(args.environment_log)
                        if args.environment_log.is_file()
                        else None
                    ),
                },
                "upstream_test_input_sha256": artifact_hashes,
                "output_sha256": output_hashes,
                "provenance": current_provenance,
                "environment": current_environment,
            },
        )
        replace_directory_atomically(staging, args.output_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "reportable": not args.synthetic,
                "primary_outcome": primary,
                "summary_rows": len(summary_rows),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
