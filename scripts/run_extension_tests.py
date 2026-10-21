#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fl_drift_poisoning.artifact_paths import require_within_root, resolve_artifact_path
from fl_drift_poisoning.config import load_yaml, validate_config, validate_extension_config
from fl_drift_poisoning.experiment import evaluate_attribution_records, run_federated
from fl_drift_poisoning.io import load_bundle, load_json, load_normalization
from fl_drift_poisoning.reproducibility import (
    derive_seed,
    environment_manifest,
    processed_data_identity,
    require_clean_commit,
    sha256_file,
    write_json,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the one-shot shared-trace and closed-loop v0.3 evaluation."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--logistic-bundle", type=Path)
    parser.add_argument("--catboost-bundle", type=Path)
    parser.add_argument("--frozen-logistic-bundle", type=Path)
    parser.add_argument("--frozen-test-results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--extension-config", type=Path, default=Path("configs/extension.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Exercise both attack generators on validation subjects with one seed and scale.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow smoke mode to write to the reserved full-experiment output path.",
    )
    args = parser.parse_args(argv)
    selection_root = Path(
        "artifacts/smoke/v0.3/selection" if args.smoke else "artifacts/v0.3/selection"
    )
    args.logistic_bundle = args.logistic_bundle or (
        selection_root / "selected_logistic_regression_bundle.json"
    )
    args.catboost_bundle = args.catboost_bundle or (
        selection_root / "selected_catboost_bundle.json"
    )
    args.frozen_logistic_bundle = args.frozen_logistic_bundle or Path(
        "artifacts/selected_bundle.json"
    )
    args.frozen_test_results = args.frozen_test_results or Path("artifacts/test_results.json")
    args.output = resolve_artifact_path(
        args.output,
        Path("artifacts/v0.3/test_results.json"),
        Path("artifacts/smoke/v0.3/test_results.json"),
        smoke=args.smoke,
        force=args.force,
    )
    require_within_root(
        args.output, Path("artifacts/smoke/v0.3" if args.smoke else "artifacts/v0.3")
    )
    return args


def _check_producing_revision(provenance: dict[str, object], current: dict[str, object]) -> None:
    environment = provenance.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("Selected extension bundle has no environment provenance")
    for key in ("git_commit", "source_tree_sha256"):
        if environment.get(key) != current.get(key):
            raise ValueError(f"Selected extension bundle has a different {key}")


def _index(rows: list[dict[str, object]]) -> dict[tuple[float, int, int], dict[str, object]]:
    return {(float(row["scale"]), int(row["replicate"]), int(row["seed"])): row for row in rows}


def _verify_v020_regression(
    frozen: dict[str, object],
    logistic_rows: list[dict[str, object]],
    baseline_rows: dict[str, list[dict[str, object]]],
) -> None:
    expected = _index(frozen["run_level"])
    actual = _index(logistic_rows)
    if expected.keys() != actual.keys():
        raise RuntimeError("v0.2 logistic regression-control run identifiers changed")
    aliases = {"detection_delay_participations": "penalized_detection_latency_score"}
    for key, expected_row in expected.items():
        actual_row = actual[key]
        for old_name, expected_value in expected_row.items():
            if old_name in {"scale", "replicate", "seed"}:
                continue
            new_name = aliases.get(old_name, old_name)
            if not np.isclose(
                float(expected_value),
                float(actual_row[new_name]),
                rtol=0.0,
                atol=1e-12,
            ):
                raise RuntimeError(f"v0.2 logistic regression check failed for {key}: {old_name}")
    frozen_baselines = frozen["baselines"]
    for policy, rows in baseline_rows.items():
        expected_policy = _index(frozen_baselines[policy]["run_level"])
        actual_policy = _index(rows)
        if expected_policy.keys() != actual_policy.keys():
            raise RuntimeError(f"v0.2 {policy} regression-control identifiers changed")
        for key, expected_row in expected_policy.items():
            if not np.isclose(
                float(expected_row["post_drift_activity_macro_f1"]),
                float(actual_policy[key]["post_drift_activity_macro_f1"]),
                rtol=0.0,
                atol=1e-12,
            ):
                raise RuntimeError(f"v0.2 {policy} regression check failed for {key}")


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    extension = load_yaml(args.extension_config)
    training_config = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training_config)
    validate_extension_config(extension, config, splits)
    if not args.smoke:
        require_clean_commit()

    logistic_bundle, logistic_provenance = load_bundle(args.logistic_bundle)
    catboost_bundle, catboost_provenance = load_bundle(args.catboost_bundle)
    frozen_logistic, _ = load_bundle(args.frozen_logistic_bundle)
    if logistic_bundle.model.model_family != "logistic_regression":
        raise ValueError("The selected extension baseline is not logistic regression")
    if catboost_bundle.model.model_family != "catboost":
        raise ValueError("The selected extension model is not CatBoost")
    if frozen_logistic.model.model_family != "logistic_regression":
        raise ValueError("The frozen v0.2 bundle is not logistic regression")
    for provenance in (logistic_provenance, catboost_provenance):
        if bool(provenance.get("smoke_run")) != args.smoke:
            raise ValueError("Selected bundle smoke status does not match the requested run")
        if provenance.get("extension_config_sha256") != sha256_file(args.extension_config):
            raise ValueError("Selected bundle does not match the locked extension config")

    current_environment = environment_manifest(
        [args.config, args.extension_config, args.training_config, args.splits]
    )
    if not args.smoke:
        _check_producing_revision(logistic_provenance, current_environment)
        _check_producing_revision(catboost_provenance, current_environment)
    processed_identity = processed_data_identity(args.processed_dir)
    for provenance in (logistic_provenance, catboost_provenance):
        if provenance.get("processed_data") != processed_identity:
            raise ValueError("Selected bundle does not match the processed dataset")

    sources = extension["source_artifacts"]
    locked_inputs = {
        "frozen_logistic_bundle": (args.frozen_logistic_bundle, sources["logistic_bundle"]),
        "frozen_test_results": (args.frozen_test_results, sources["frozen_test_results"]),
        "processed_manifest": (
            args.processed_dir / "processed_manifest.json",
            sources["processed_manifest"],
        ),
    }
    for name, (path, specification) in locked_inputs.items():
        if sha256_file(path) != str(specification["sha256"]):
            raise ValueError(f"Locked source artifact changed: {name}")

    normalization = load_normalization(args.processed_dir)
    subject_split = "validation" if args.smoke else "test"
    subject_ids = [int(value) for value in splits[subject_split]]
    scales = [float(value) for value in config["event"]["attack_scales"]]
    replicates = int(config["replicates"]["test"])
    if args.smoke:
        scales = scales[:1]
        replicates = 1
    master_seed = int(config["master_seed"])
    seed_namespace = (
        "smoke_extension_validation" if args.smoke else str(extension["test"]["seed_namespace"])
    )
    policies: dict[str, list[dict[str, object]]] = {
        "logistic_regression": [],
        "catboost": [],
        "fedavg": [],
        "coordinate_median": [],
    }
    fixed_trace: dict[str, list[dict[str, object]]] = {
        "logistic_regression": [],
        "catboost": [],
    }
    regression_control: list[dict[str, object]] = []
    bundles = {"logistic_regression": logistic_bundle, "catboost": catboost_bundle}
    event = config["event"]
    fed = config["federated"]
    attribution = config["attribution"]
    for regime, attack_family in extension["test"]["regimes"].items():
        for scale in scales:
            for replicate in range(replicates):
                seed = derive_seed(master_seed, seed_namespace, replicate, scale)
                metadata = {
                    "regime": str(regime),
                    "attack_family": str(attack_family),
                    "scale": scale,
                    "replicate": replicate,
                    "seed": seed,
                }
                for policy, bundle in bundles.items():
                    result = run_federated(
                        config=config,
                        training_config=training_config,
                        processed_dir=args.processed_dir,
                        subject_ids=subject_ids,
                        normalization=normalization,
                        run_seed=seed,
                        attack_family=str(attack_family),
                        attack_scale=scale,
                        bundle=bundle,
                    )
                    policies[policy].append({**metadata, **result.metrics})

                fedavg = run_federated(
                    config=config,
                    training_config=training_config,
                    processed_dir=args.processed_dir,
                    subject_ids=subject_ids,
                    normalization=normalization,
                    run_seed=seed,
                    attack_family=str(attack_family),
                    attack_scale=scale,
                    bundle=None,
                    aggregation_policy="fedavg",
                    epsilon_cosine_override=logistic_bundle.scaler.epsilon_norm
                    * float(attribution["epsilon_cosine_factor"]),
                )
                policies["fedavg"].append({**metadata, **fedavg.metrics})
                drift_clients = tuple(int(value) for value in fedavg.roles["drift"])
                for model, bundle in bundles.items():
                    _, metrics = evaluate_attribution_records(
                        fedavg.records,
                        bundle,
                        drift_clients,
                        int(event["drift_label_participations"]),
                        int(fed["rounds"]),
                    )
                    fixed_trace[model].append({**metadata, **metrics})

                median = run_federated(
                    config=config,
                    training_config=training_config,
                    processed_dir=args.processed_dir,
                    subject_ids=subject_ids,
                    normalization=normalization,
                    run_seed=seed,
                    attack_family=str(attack_family),
                    attack_scale=scale,
                    bundle=None,
                    aggregation_policy="coordinate_median",
                )
                policies["coordinate_median"].append({**metadata, **median.metrics})

                if not args.smoke and regime == "test_inverse_sign":
                    control = run_federated(
                        config=config,
                        training_config=training_config,
                        processed_dir=args.processed_dir,
                        subject_ids=subject_ids,
                        normalization=normalization,
                        run_seed=seed,
                        attack_family=str(attack_family),
                        attack_scale=scale,
                        bundle=frozen_logistic,
                    )
                    regression_control.append({**metadata, **control.metrics})

    if args.smoke:
        regression_status: dict[str, object] = {
            "performed": False,
            "reason": "smoke uses validation subjects",
        }
    else:
        frozen_test = load_json(args.frozen_test_results)
        test_is_baselines = {
            name: [row for row in rows if row["regime"] == "test_inverse_sign"]
            for name, rows in policies.items()
            if name in {"fedavg", "coordinate_median"}
        }
        _verify_v020_regression(frozen_test, regression_control, test_is_baselines)
        regression_status = {
            "performed": True,
            "passed": True,
            "absolute_tolerance": 1e-12,
            "schema_alias": {"detection_delay_participations": "penalized_detection_latency_score"},
        }

    write_json(
        args.output,
        {
            "schema_version": 1,
            "extension_id": extension["extension_id"],
            "smoke_run": args.smoke,
            "subject_split": subject_split,
            "processed_data": processed_identity,
            "fixed_fedavg_trace_attribution": fixed_trace,
            "closed_loop_policies": policies,
            "v0.2_regression_control": regression_status,
            "pairing": {
                "fixed_trace": "models classify identical ordered FedAvg trace records",
                "closed_loop": "same scale, replicate, seed, roles, schedules, and streams",
                "across_regimes": "descriptive only; family-specific scales are not matched",
            },
            "input_sha256": {
                "logistic_bundle": sha256_file(args.logistic_bundle),
                "catboost_bundle": sha256_file(args.catboost_bundle),
                "frozen_logistic_bundle": sha256_file(args.frozen_logistic_bundle),
                "frozen_test_results": sha256_file(args.frozen_test_results),
                "extension_config": sha256_file(args.extension_config),
                "processed_metadata": sha256_file(args.processed_dir / "metadata.json"),
                "processed_manifest": sha256_file(args.processed_dir / "processed_manifest.json"),
                "entrypoint": sha256_file(Path(__file__)),
            },
            "environment": current_environment,
        },
    )
    print(
        json.dumps(
            {
                "runs_per_model_and_arm": len(fixed_trace["catboost"]),
                "subject_split": subject_split,
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
