import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_replication_runner_plan_lists_the_complete_reportable_pipeline() -> None:
    completed = subprocess.run(
        ["./reproduce_replication.sh", "--plan"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        "scripts/check_replication_readiness.py --check-only",
        "scripts/prepare_hapt.py",
        "scripts/generate_replication_training.py",
        "scripts/train_replication_candidates.py",
        "scripts/select_replication_parameters.py",
        "scripts/run_replication_tests.py",
        "scripts/generate_replication_report.py",
    ]


def test_replication_runner_synthetic_check_only_is_nonreportable() -> None:
    completed = subprocess.run(
        ["./reproduce_replication.sh", "--check-only", "--synthetic"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["status"] == "ready"
    assert result["reportable"] is False
    assert result["models_or_endpoints_executed"] is False
    assert result["stages"] == [
        "prepare_hapt",
        "generate_training_features",
        "train_attribution_candidates",
        "select_on_validation",
        "run_test_id_and_test_is",
        "generate_report",
    ]
    assert result["implemented_stage_entrypoints"] == {
        "prepare_hapt": "scripts/prepare_hapt.py",
        "generate_training_features": "scripts/generate_replication_training.py",
        "train_attribution_candidates": "scripts/train_replication_candidates.py",
        "select_on_validation": "scripts/select_replication_parameters.py",
        "run_test_id_and_test_is": "scripts/run_replication_tests.py",
        "generate_report": "scripts/generate_replication_report.py",
    }


def test_replication_runner_rejects_changed_locked_window(tmp_path: Path) -> None:
    config = tmp_path / "replication.yaml"
    config.write_text(
        Path("configs/replication.yaml")
        .read_text(encoding="utf-8")
        .replace("window_samples: 20", "window_samples: 21"),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            "./reproduce_replication.sh",
            "--check-only",
            "--synthetic",
            "--config",
            str(config),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "data.window_samples must remain 20" in completed.stderr


def test_replication_runner_rejects_any_changed_locked_config_bytes(tmp_path: Path) -> None:
    config = tmp_path / "replication.yaml"
    config.write_text(
        Path("configs/replication.yaml")
        .read_text(encoding="utf-8")
        .replace(
            "lying_replaces_wisdm_jogging_and_cross_dataset_classwise_effects_are_not_comparable",
            "changed_nonoperative_note",
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            "./reproduce_replication.sh",
            "--check-only",
            "--synthetic",
            "--config",
            str(config),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "locked replication config sha-256 mismatch" in completed.stderr.lower()


@pytest.mark.parametrize(
    "failed_stage",
    ["prepare_hapt", "generate_replication_training", "run_replication_tests", None],
)
def test_real_runner_failure_and_test_boundary_with_stubbed_endpoints(
    tmp_path: Path, failed_stage: str | None
) -> None:
    """Exercise the actual shell runner and ledger; no dataset or model is loaded."""
    shutil.copy2("reproduce_replication.sh", tmp_path / "reproduce_replication.sh")
    (tmp_path / "scripts").mkdir()
    shutil.copy2(
        "scripts/manage_replication_ledger.py", tmp_path / "scripts/manage_replication_ledger.py"
    )
    interpreter = tmp_path / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(
        f"#!{sys.executable}\n"
        "import json, os, runpy, sys\n"
        "from pathlib import Path\n"
        "name = Path(sys.argv[1]).name\n"
        "if name == 'manage_replication_ledger.py':\n"
        "    sys.argv = sys.argv[1:]\n"
        "    ns = runpy.run_path(sys.argv[0])\n"
        "    g = ns['main'].__globals__\n"
        "    g['load_yaml'] = lambda path: {'replication_id': 'fixture'}\n"
        "    g['require_clean_commit'] = lambda: 'fixture-commit'\n"
        "    g['execution_tree_sha256'] = lambda: 'fixture-source'\n"
        "    g['_scientific_contract'] = lambda: {'fixture': 'locked'}\n"
        "    ns['main']()\n"
        "elif name.endswith('.py') and name != 'check_replication_readiness.py':\n"
        "    ledger = json.loads(Path('provenance/runtime/replication_endpoint_ledger.json')"
        ".read_text())\n"
        "    assert ledger['runs'][-1]['current_stage'] == Path(name).stem\n"
        "    if name == 'run_replication_tests.py':\n"
        "        assert ledger['runs'][-1]['test_access_started_at']\n"
        "    Path('artifacts/v0.4/candidates.json').write_text('{}')\n"
        "    if Path(name).stem == os.environ.get('FIXTURE_FAIL_STAGE'):\n"
        "        sys.exit(23)\n",
        encoding="utf-8",
    )
    interpreter.chmod(0o755)
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path("src").resolve()),
        "FIXTURE_FAIL_STAGE": failed_stage or "",
    }
    completed = subprocess.run(
        ["bash", "reproduce_replication.sh"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    ledger = json.loads(
        (tmp_path / "provenance/runtime/replication_endpoint_ledger.json").read_text()
    )
    run = ledger["runs"][0]
    if failed_stage:
        assert completed.returncode == 23, completed.stderr
        assert run["status"] == "invalid"
        assert run["failed_stage"] == failed_stage
        assert run["quarantine_complete"] is True
        quarantined = tmp_path / "artifacts/v0.4/invalid" / run["run_id"]
        assert (quarantined / "candidates.json").is_file()
        assert (quarantined / "logs" / f"{failed_stage}.log").is_file()
    else:
        assert completed.returncode == 0, completed.stderr
        assert run["status"] == "complete"
        assert run["test_access_started_at"]
