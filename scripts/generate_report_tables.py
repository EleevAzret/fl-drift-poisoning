#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.io import load_json
from fl_drift_poisoning.reporting import (
    attack_scale_definition,
    find_summary_metric,
    long_summary_rows,
    paired_difference,
    rows_at_scale,
)
from fl_drift_poisoning.reproducibility import (
    environment_manifest,
    replace_directory_atomically,
    sha256_file,
    sha256_tree,
    write_json,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reportable tables from frozen validation and test artifacts."
    )
    parser.add_argument("--selected", type=Path, default=Path("artifacts/selected_bundle.json"))
    parser.add_argument(
        "--validation-checkpoint",
        type=Path,
        default=Path("artifacts/selected_bundle.validation.jsonl"),
    )
    parser.add_argument("--test", type=Path, default=Path("artifacts/test_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/report"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument(
        "--processed-manifest-copy",
        type=Path,
        default=Path("provenance/processed_manifest.json"),
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_selected_validation_runs(
    selected: dict[str, object], checkpoint_path: Path, expected_runs: int
) -> tuple[list[dict[str, object]], dict[str, object]]:
    provenance = selected["provenance"]
    bundle = selected["bundle"]
    if not isinstance(provenance, dict) or not isinstance(bundle, dict):
        raise TypeError("Invalid selected bundle structure")
    if provenance.get("smoke_run") is not False:
        raise ValueError("Report tables require a full selected bundle")
    model = bundle["model"]
    if not isinstance(model, dict):
        raise TypeError("Invalid selected model structure")
    selected_parameters = {
        "lambda": float(model["regularization"]),
        "tau_attack": float(bundle["tau_attack"]),
        "tau_drift": float(bundle["tau_drift"]),
    }
    grid = provenance["validation_results"]
    if not isinstance(grid, list):
        raise TypeError("Invalid validation grid structure")
    matches = [
        row
        for row in grid
        if float(row["lambda"]) == selected_parameters["lambda"]
        and float(row["tau_attack"]) == selected_parameters["tau_attack"]
        and float(row["tau_drift"]) == selected_parameters["tau_drift"]
    ]
    if len(matches) != 1:
        raise ValueError("Selected validation tuple is not unique")
    candidate_index = int(matches[0]["candidate"])

    selected_runs = []
    with checkpoint_path.open(encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if header.get("type") != "header":
            raise ValueError("Invalid validation checkpoint header")
        for line in handle:
            entry = json.loads(line)
            result = entry["result"]
            task = result["task"]
            if (
                int(task["candidate_index"]) == candidate_index
                and float(task["tau_attack"]) == selected_parameters["tau_attack"]
                and float(task["tau_drift"]) == selected_parameters["tau_drift"]
            ):
                selected_runs.append(
                    {
                        "scale": float(task["attack_scale"]),
                        "replicate": int(task["replicate"]),
                        "seed": int(result["seed"]),
                        **{key: float(value) for key, value in result["metrics"].items()},
                    }
                )
    if len(selected_runs) != expected_runs:
        raise ValueError(
            f"Expected {expected_runs} selected validation runs, found {len(selected_runs)}"
        )
    if (
        len({(row["scale"], row["replicate"], row["seed"]) for row in selected_runs})
        != expected_runs
    ):
        raise ValueError("Selected validation run identifiers are not unique")
    selected_parameters["candidate"] = candidate_index
    return selected_runs, selected_parameters


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    training_config = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training_config)
    confidence = float(config["reporting"]["confidence_level"])
    validation_family = str(config["event"]["training_attack"])
    test_family = str(config["event"]["held_out_attack"])
    validation_scope = f"validation_{validation_family}"
    test_scope = f"test_{test_family}"
    configured_scales = sorted(float(value) for value in config["event"]["attack_scales"])
    expected_validation_runs = len(configured_scales) * int(config["replicates"]["validation"])
    selected = load_json(args.selected)
    test = load_json(args.test)
    if test.get("smoke_run") is not False or test.get("attack_family") != test_family:
        raise ValueError("Report tables require the configured full held-out test artifact")
    selected_provenance = selected.get("provenance")
    if not isinstance(selected_provenance, dict):
        raise TypeError("Selected bundle has no provenance")
    if selected_provenance.get("checkpoint_sha256") != sha256_file(args.validation_checkpoint):
        raise ValueError("Validation checkpoint does not match the selected bundle")
    input_hashes = test.get("input_sha256")
    if not isinstance(input_hashes, dict) or input_hashes.get("selected_bundle") != sha256_file(
        args.selected
    ):
        raise ValueError("Test artifact does not match the selected bundle")
    selected_identity = selected_provenance.get("processed_data")
    test_identity = test.get("processed_data")
    if not isinstance(selected_identity, dict) or not isinstance(test_identity, dict):
        raise ValueError("Reportable artifacts must embed processed-data identity")
    if selected_identity != test_identity:
        raise ValueError("Selected and test artifacts refer to different processed datasets")
    if not args.processed_manifest_copy.is_file() or sha256_file(
        args.processed_manifest_copy
    ) != selected_identity.get("manifest_sha256"):
        raise ValueError("Archived processed manifest does not match the experiment lineage")

    validation_runs, selected_parameters = load_selected_validation_runs(
        selected, args.validation_checkpoint, expected_validation_runs
    )
    test_runs = test["run_level"]
    baselines = test["baselines"]
    if not isinstance(test_runs, list) or not isinstance(baselines, dict):
        raise TypeError("Invalid test artifact structure")
    policies: dict[str, list[dict[str, object]]] = {"attribution_filter": test_runs}
    for name in ("fedavg", "coordinate_median"):
        value = baselines[name]
        if not isinstance(value, dict) or not isinstance(value.get("run_level"), list):
            raise TypeError(f"Baseline {name} has no run-level rows")
        policies[name] = value["run_level"]
    scales = sorted({float(row["scale"]) for row in test_runs})
    if scales != configured_scales:
        raise ValueError(f"Unexpected test scales: {scales}")

    validation_summary = long_summary_rows(
        "attribution_filter",
        validation_scope,
        validation_runs,
        confidence,
    )
    for scale in scales:
        validation_summary.extend(
            long_summary_rows(
                "attribution_filter",
                validation_scope,
                rows_at_scale(validation_runs, scale),
                confidence,
                scale,
            )
        )
    for row in validation_summary:
        row["attack_family"] = validation_family
        row["attack_scale_definition"] = attack_scale_definition(validation_family)

    test_summary: list[dict[str, object]] = []
    for policy, rows in policies.items():
        test_summary.extend(long_summary_rows(policy, test_scope, rows, confidence))
        for scale in scales:
            test_summary.extend(
                long_summary_rows(
                    policy,
                    test_scope,
                    rows_at_scale(rows, scale),
                    confidence,
                    scale,
                )
            )
    for row in test_summary:
        row["attack_family"] = test_family
        row["attack_scale_definition"] = attack_scale_definition(test_family)

    paired_rows = []
    activity_metric = "post_drift_activity_macro_f1"
    for baseline in ("fedavg", "coordinate_median"):
        comparisons: list[
            tuple[str, float | str, list[dict[str, object]], list[dict[str, object]]]
        ] = [("all", "all", test_runs, policies[baseline])]
        comparisons.extend(
            (
                f"scale_{scale:.2f}",
                scale,
                rows_at_scale(test_runs, scale),
                rows_at_scale(policies[baseline], scale),
            )
            for scale in scales
        )
        for scope, scale, left, right in comparisons:
            paired_rows.append(
                {
                    "comparison": f"attribution_filter_minus_{baseline}",
                    "scope": scope,
                    "scale": scale,
                    "metric": activity_metric,
                    **paired_difference(left, right, activity_metric, confidence),
                }
            )

    transfer_metrics = (
        "attribution_macro_f1",
        "poisoning_acceptance",
        "drift_to_attack_rejection",
        "penalized_detection_latency_score",
    )
    transfer_rows = []
    for scale in ["all", *scales]:
        for metric in transfer_metrics:
            validation_row = find_summary_metric(
                validation_summary, validation_scope, scale, metric
            )
            test_row = find_summary_metric(test_summary, test_scope, scale, metric)
            transfer_rows.append(
                {
                    "scale": scale,
                    "metric": metric,
                    "validation_mean": validation_row["mean"],
                    "validation_ci_low": validation_row["ci_low"],
                    "validation_ci_high": validation_row["ci_high"],
                    "test_mean": test_row["mean"],
                    "test_ci_low": test_row["ci_low"],
                    "test_ci_high": test_row["ci_high"],
                    "test_minus_validation": float(test_row["mean"])
                    - float(validation_row["mean"]),
                    "interpretation": "attack-family and subject-split shift combined",
                    "validation_attack_family": validation_family,
                    "validation_scale_definition": attack_scale_definition(validation_family),
                    "test_attack_family": test_family,
                    "test_scale_definition": attack_scale_definition(test_family),
                    "numeric_scales_geometry_matched": False,
                }
            )

    grid = selected["provenance"]["validation_results"]
    expected_grid_rows = (
        len(config["attribution"]["lambdas"]) * len(config["attribution"]["thresholds"]) ** 2
    )
    if not isinstance(grid, list) or len(grid) != expected_grid_rows:
        raise ValueError(f"Expected the complete {expected_grid_rows}-row validation grid")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}-staging-", dir=args.output_dir.parent)
    )
    try:
        write_csv(staging / "validation_selected_metrics.csv", validation_summary)
        write_csv(staging / "test_metrics.csv", test_summary)
        write_csv(staging / "paired_activity_differences.csv", paired_rows)
        write_csv(staging / "cross_family_transfer.csv", transfer_rows)
        write_csv(staging / "validation_grid.csv", grid)
        write_json(
            staging / "report_summary.json",
            {
                "framing": "limitations and held-out cross-family transfer",
                "selected_parameters": selected_parameters,
                "validation_metrics": validation_summary,
                "test_metrics": test_summary,
                "paired_activity_differences": paired_rows,
                "cross_family_transfer": transfer_rows,
                "interpretation_guardrail": (
                    "Validation-to-test differences combine attack-family and subject-split "
                    "shift; equal numeric scales are family-specific and not geometry-matched."
                ),
            },
        )
        outputs = {
            path.name: sha256_file(path) for path in sorted(staging.iterdir()) if path.is_file()
        }
        write_json(
            staging / "report_manifest.json",
            {
                "input_sha256": {
                    "selected_bundle": sha256_file(args.selected),
                    "validation_checkpoint": sha256_file(args.validation_checkpoint),
                    "test_results": sha256_file(args.test),
                    "generator": sha256_file(Path(__file__)),
                    "source_tree": sha256_tree(Path("src")),
                    "processed_manifest_copy": sha256_file(args.processed_manifest_copy),
                },
                "processed_data": selected_identity,
                "output_sha256": outputs,
                "environment": environment_manifest(
                    [args.config, args.training_config, args.splits]
                ),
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
                "validation_rows": len(validation_summary),
                "test_rows": len(test_summary),
                "paired_rows": len(paired_rows),
                "transfer_rows": len(transfer_rows),
            }
        )
    )


if __name__ == "__main__":
    main()
