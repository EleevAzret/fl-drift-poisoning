import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from fl_drift_poisoning.artifact_paths import require_within_root, resolve_artifact_path


def load_script(name: str) -> ModuleType:
    path = Path("scripts") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_test = load_script("run_test")
select_parameters = load_script("select_parameters")
train_attribution = load_script("train_attribution")
train_catboost = load_script("train_catboost")
select_extension_parameters = load_script("select_extension_parameters")
run_extension_tests = load_script("run_extension_tests")


def test_smoke_mode_uses_isolated_default_path() -> None:
    result = resolve_artifact_path(
        requested=None,
        full_default=Path("artifacts/test_results.json"),
        smoke_default=Path("artifacts/smoke/test_results.json"),
        smoke=True,
        force=False,
    )

    assert result == Path("artifacts/smoke/test_results.json")


def test_smoke_mode_rejects_reserved_full_output_without_force() -> None:
    with pytest.raises(ValueError, match="reserved full-experiment path"):
        resolve_artifact_path(
            requested=Path("artifacts/test_results.json"),
            full_default=Path("artifacts/test_results.json"),
            smoke_default=Path("artifacts/smoke/test_results.json"),
            smoke=True,
            force=False,
        )


def test_explicit_force_allows_intentional_smoke_overwrite() -> None:
    result = resolve_artifact_path(
        requested=Path("artifacts/test_results.json"),
        full_default=Path("artifacts/test_results.json"),
        smoke_default=Path("artifacts/smoke/test_results.json"),
        smoke=True,
        force=True,
    )

    assert result == Path("artifacts/test_results.json")


def test_full_and_custom_outputs_are_unchanged() -> None:
    assert resolve_artifact_path(
        requested=None,
        full_default=Path("artifacts/test_results.json"),
        smoke_default=Path("artifacts/smoke/test_results.json"),
        smoke=False,
        force=False,
    ) == Path("artifacts/test_results.json")
    assert resolve_artifact_path(
        requested=Path("tmp/check.json"),
        full_default=Path("artifacts/test_results.json"),
        smoke_default=Path("artifacts/smoke/test_results.json"),
        smoke=True,
        force=False,
    ) == Path("tmp/check.json")


def test_versioned_output_cannot_escape_root() -> None:
    assert require_within_root(Path("artifacts/v0.3/result.json"), Path("artifacts/v0.3"))
    with pytest.raises(ValueError, match="must remain below"):
        require_within_root(Path("artifacts/result.json"), Path("artifacts/v0.3"))


def test_smoke_entrypoints_resolve_an_isolated_artifact_chain() -> None:
    training = train_attribution.arguments(["--smoke"])
    selection = select_parameters.arguments(["--smoke"])
    test = run_test.arguments(["--smoke"])

    assert training.output_dir == Path("artifacts/smoke/training")
    assert selection.candidates == Path("artifacts/smoke/training/candidates.json")
    assert selection.output == Path("artifacts/smoke/selected_bundle.json")
    assert test.bundle == Path("artifacts/smoke/selected_bundle.json")
    assert test.output == Path("artifacts/smoke/test_results.json")


def test_validation_checkpoint_tracks_a_custom_selected_output() -> None:
    selection = select_parameters.arguments(["--smoke", "--output", "tmp/smoke-selected.json"])

    assert selection.checkpoint == Path("tmp/smoke-selected.smoke-validation.jsonl")


def test_extension_smoke_chain_is_versioned_and_isolated() -> None:
    training = train_catboost.arguments(["--smoke"])
    selection = select_extension_parameters.arguments(["--smoke"])
    test = run_extension_tests.arguments(["--smoke"])

    assert training.output == Path("artifacts/smoke/v0.3/training/catboost_candidates.json")
    assert selection.output_dir == Path("artifacts/smoke/v0.3/selection")
    assert test.output == Path("artifacts/smoke/v0.3/test_results.json")
    assert "artifacts/smoke/v0.3/selection" in str(test.catboost_bundle)


def test_resume_discards_only_a_truncated_final_checkpoint_line(tmp_path: Path) -> None:
    checkpoint = tmp_path / "validation.jsonl"
    fingerprint = "protocol-fingerprint"
    header = {"type": "header", "schema_version": 1, "fingerprint": fingerprint}
    completed = {"type": "result", "result": {"task_id": "task-1", "metrics": {}}}
    checkpoint.write_bytes(
        (json.dumps(header) + "\n" + json.dumps(completed) + "\n").encode() + b'{"type":"result"'
    )

    restored = select_parameters._load_checkpoint(checkpoint, fingerprint, restart=False)

    assert restored == {"task-1": completed["result"]}
    assert checkpoint.read_text(encoding="utf-8").endswith(json.dumps(completed) + "\n")


def test_resume_rejects_corruption_before_the_final_line(tmp_path: Path) -> None:
    checkpoint = tmp_path / "validation.jsonl"
    fingerprint = "protocol-fingerprint"
    header = {"type": "header", "schema_version": 1, "fingerprint": fingerprint}
    checkpoint.write_text(
        json.dumps(header) + "\n" + "{broken}\n" + json.dumps({"type": "result"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        select_parameters._load_checkpoint(checkpoint, fingerprint, restart=False)


def test_v020_regression_control_uses_absolute_tolerance_only() -> None:
    metadata = {"scale": 0.25, "replicate": 0, "seed": 10}
    frozen = {
        "run_level": [
            {
                **metadata,
                "attribution_macro_f1": 1.0,
                "detection_delay_participations": 4.0,
            }
        ],
        "baselines": {
            name: {"run_level": [{**metadata, "post_drift_activity_macro_f1": 0.5}]}
            for name in ("fedavg", "coordinate_median")
        },
    }
    actual = [
        {
            **metadata,
            "attribution_macro_f1": 1.000001,
            "penalized_detection_latency_score": 4.0,
        }
    ]
    baselines = {
        name: [{**metadata, "post_drift_activity_macro_f1": 0.5}]
        for name in ("fedavg", "coordinate_median")
    }

    with pytest.raises(RuntimeError, match="regression check failed"):
        run_extension_tests._verify_v020_regression(frozen, actual, baselines)


@pytest.mark.parametrize(
    ("parser", "arguments"),
    [
        (train_attribution.arguments, ["--smoke", "--output-dir", "artifacts/training"]),
        (select_parameters.arguments, ["--smoke", "--output", "artifacts/selected_bundle.json"]),
        (
            select_parameters.arguments,
            ["--smoke", "--checkpoint", "artifacts/selected_bundle.validation.jsonl"],
        ),
        (run_test.arguments, ["--smoke", "--output", "artifacts/test_results.json"]),
    ],
)
def test_smoke_entrypoints_reject_full_output_without_force(parser, arguments) -> None:
    with pytest.raises(ValueError, match="reserved full-experiment path"):
        parser(arguments)
