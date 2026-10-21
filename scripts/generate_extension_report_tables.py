#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

from fl_drift_poisoning.artifact_paths import require_within_root
from fl_drift_poisoning.config import load_yaml, validate_config, validate_extension_config
from fl_drift_poisoning.io import load_json
from fl_drift_poisoning.reporting import (
    long_summary_rows,
    paired_difference,
    rows_at_scale,
    stratified_paired_difference,
)
from fl_drift_poisoning.reproducibility import (
    environment_manifest,
    replace_directory_atomically,
    require_clean_commit,
    sha256_file,
    sha256_tree,
    write_json,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate v0.3 shared-trace and closed-loop report tables."
    )
    parser.add_argument("--test", type=Path, default=Path("artifacts/v0.3/test_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v0.3/report"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--extension-config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    args = parser.parse_args(argv)
    require_within_root(args.output_dir, Path("artifacts/v0.3"))
    return args


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def regime_rows(rows: list[dict[str, object]], regime: str) -> list[dict[str, object]]:
    selected = [row for row in rows if row["regime"] == regime]
    if not selected:
        raise ValueError(f"No rows exist for regime {regime}")
    return selected


def paired_model_rows(
    arm: str,
    policies: dict[str, list[dict[str, object]]],
    regimes: list[str],
    scales: list[float],
    confidence: float,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    metadata = {"regime", "attack_family", "scale", "replicate", "seed"}
    metrics = sorted(set(policies["catboost"][0]) - metadata)
    for regime in regimes:
        left = regime_rows(policies["catboost"], regime)
        right = regime_rows(policies["logistic_regression"], regime)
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


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    extension = load_yaml(args.extension_config)
    training_config = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training_config)
    validate_extension_config(extension, config, splits)
    require_clean_commit()
    artifact = load_json(args.test)
    if artifact.get("smoke_run") is not False or artifact.get("subject_split") != "test":
        raise ValueError("Report tables require the full held-out extension artifact")
    if artifact.get("extension_id") != extension["extension_id"]:
        raise ValueError("Test artifact belongs to another extension protocol")
    if artifact.get("v0.2_regression_control", {}).get("passed") is not True:
        raise ValueError("The full extension artifact did not pass the v0.2 regression check")
    input_hashes = artifact.get("input_sha256")
    if not isinstance(input_hashes, dict) or input_hashes.get("extension_config") != sha256_file(
        args.extension_config
    ):
        raise ValueError("Test artifact does not match the extension configuration")
    current_environment = environment_manifest(
        [args.config, args.extension_config, args.training_config, args.splits]
    )
    test_environment = artifact.get("environment")
    if not isinstance(test_environment, dict):
        raise ValueError("Test artifact has no environment provenance")
    for key in ("git_commit", "source_tree_sha256"):
        if test_environment.get(key) != current_environment.get(key):
            raise ValueError(f"Test artifact has a different {key}")

    fixed = artifact["fixed_fedavg_trace_attribution"]
    closed = artifact["closed_loop_policies"]
    if not isinstance(fixed, dict) or not isinstance(closed, dict):
        raise TypeError("Extension test artifact has invalid analysis arms")
    confidence = float(config["reporting"]["confidence_level"])
    scales = [float(value) for value in config["event"]["attack_scales"]]
    regimes = list(extension["test"]["regimes"])

    summary_rows: list[dict[str, object]] = []
    for arm, policies in (
        ("fixed_fedavg_trace_attribution", fixed),
        ("closed_loop_filtering_policy", closed),
    ):
        for policy, rows in policies.items():
            for regime in regimes:
                selected = regime_rows(rows, regime)
                for scale in scales:
                    for row in long_summary_rows(
                        str(policy),
                        regime,
                        rows_at_scale(selected, scale),
                        confidence,
                        scale,
                    ):
                        row["arm"] = arm
                        row["attack_family"] = selected[0]["attack_family"]
                        summary_rows.append(row)

    model_differences = paired_model_rows(
        "fixed_fedavg_trace_attribution", fixed, regimes, scales, confidence
    )
    model_differences.extend(
        paired_model_rows("closed_loop_filtering_policy", closed, regimes, scales, confidence)
    )
    primary_spec = extension["analysis"]["primary_estimand"]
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

    downstream_rows: list[dict[str, object]] = []
    downstream_metric = "post_drift_activity_macro_f1"
    for regime in regimes:
        for model in ("logistic_regression", "catboost"):
            model_rows = regime_rows(closed[model], regime)
            for baseline in ("fedavg", "coordinate_median"):
                baseline_rows = regime_rows(closed[baseline], regime)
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

    confusion_rows = []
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
        write_csv(staging / "test_metrics_by_scale.csv", summary_rows)
        write_csv(staging / "paired_model_differences.csv", model_differences)
        write_csv(staging / "paired_downstream_differences.csv", downstream_rows)
        write_csv(staging / "normalized_confusion_matrices.csv", confusion_rows)
        write_json(
            staging / "report_summary.json",
            {
                "extension_id": extension["extension_id"],
                "primary_estimand": primary_matches[0],
                "test_metrics_by_scale": summary_rows,
                "paired_model_differences": model_differences,
                "paired_downstream_differences": downstream_rows,
                "interpretation_guardrails": [
                    "This is a post-hoc exploratory extension; v0.2 test outcomes were known.",
                    (
                        "Test-ID denotes only an in-distribution attack family; test subjects "
                        "remain held out."
                    ),
                    "The fixed-trace arm compares classifier capacity on identical observations.",
                    (
                        "Closed-loop results compare complete filtering policies, not identical "
                        "observations."
                    ),
                    (
                        "Test-ID and Test-IS numeric scales are not geometry-matched; "
                        "cross-regime comparisons are descriptive only."
                    ),
                    (
                        "Intervals describe run-level variation for fixed subjects, not "
                        "population uncertainty over people."
                    ),
                ],
            },
        )
        outputs = {
            path.name: sha256_file(path) for path in sorted(staging.iterdir()) if path.is_file()
        }
        write_json(
            staging / "report_manifest.json",
            {
                "input_sha256": {
                    "test_results": sha256_file(args.test),
                    "extension_config": sha256_file(args.extension_config),
                    "generator": sha256_file(Path(__file__)),
                    "source_tree": sha256_tree(Path("src")),
                },
                "output_sha256": outputs,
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
                "primary_estimand": primary_matches[0],
                "summary_rows": len(summary_rows),
            }
        )
    )


if __name__ == "__main__":
    main()
