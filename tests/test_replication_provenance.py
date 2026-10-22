import json
import runpy
import sys
from pathlib import Path

import pytest

from fl_drift_poisoning.reproducibility import execution_tree_sha256


def test_execution_tree_hash_covers_orchestration_scripts(tmp_path: Path) -> None:
    (tmp_path / "src" / "package").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src" / "package" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    script = tmp_path / "scripts" / "run_stage.py"
    script.write_text("print('first')\n", encoding="utf-8")
    (tmp_path / "reproduce_replication.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")

    before = execution_tree_sha256(tmp_path)
    script.write_text("print('second')\n", encoding="utf-8")

    assert execution_tree_sha256(tmp_path) != before


def test_endpoint_ledger_freezes_source_and_archives_invalid_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    namespace = runpy.run_path("scripts/manage_replication_ledger.py")
    globals_ = namespace["main"].__globals__
    monkeypatch.setitem(globals_, "require_clean_commit", lambda: "implementation-commit")
    source_digest = "source-v1"
    monkeypatch.setitem(globals_, "execution_tree_sha256", lambda: source_digest)
    ledger = tmp_path / "endpoint_ledger.json"
    output_root = tmp_path / "artifacts"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manage_replication_ledger.py",
            "start",
            "--ledger",
            str(ledger),
            "--output-root",
            str(output_root),
        ],
    )
    namespace["main"]()
    run_id = capsys.readouterr().out.strip()

    output_root.mkdir()
    (output_root / "candidates.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manage_replication_ledger.py",
            "fail",
            "--ledger",
            str(ledger),
            "--output-root",
            str(output_root),
            "--run-id",
            run_id,
            "--stage",
            "train_replication_candidates",
        ],
    )
    namespace["main"]()
    state = json.loads(ledger.read_text(encoding="utf-8"))
    assert state["runs"][0]["status"] == "invalid"
    assert (output_root / "invalid" / run_id / "candidates.json").is_file()

    monkeypatch.setitem(globals_, "execution_tree_sha256", lambda: "source-v2")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manage_replication_ledger.py",
            "start",
            "--ledger",
            str(ledger),
            "--output-root",
            str(output_root),
        ],
    )
    with pytest.raises(RuntimeError, match="recovery authorization"):
        namespace["main"]()


@pytest.fixture
def ledger_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    namespace = runpy.run_path("scripts/manage_replication_ledger.py")
    globals_ = namespace["main"].__globals__
    identity = {"commit": "original", "source": "original-source"}
    monkeypatch.setitem(globals_, "require_clean_commit", lambda: identity["commit"])
    monkeypatch.setitem(globals_, "execution_tree_sha256", lambda: identity["source"])
    ledger_path = tmp_path / "ledger.json"
    output_root = tmp_path / "output"

    def call(action, *options):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "manage_replication_ledger.py",
                action,
                "--ledger",
                str(ledger_path),
                "--output-root",
                str(output_root),
                *options,
            ],
        )
        namespace["main"]()
        return capsys.readouterr().out.strip()

    def state():
        return json.loads(ledger_path.read_text(encoding="utf-8"))

    return call, state, identity, output_root, globals_["STAGES"]


def test_pretest_correction_preserves_old_identity_and_reason(ledger_control) -> None:
    call, state, identity, output_root, _ = ledger_control
    original = call("start")
    with pytest.raises(RuntimeError, match="recovery authorization"):
        call("start")
    call("begin", "--run-id", original, "--stage", "prepare_hapt")
    output_root.mkdir()
    (output_root / "training").mkdir()
    (output_root / "training" / "partial.json").write_text("{}", encoding="utf-8")
    call("fail", "--run-id", original, "--reason", "parser correctness defect")
    identity.update(commit="corrected", source="corrected-source")
    with pytest.raises(RuntimeError, match="recovery authorization"):
        call("start")
    with pytest.raises(ValueError, match="nonempty"):
        call("authorize-recovery", "--run-id", original)
    call("authorize-recovery", "--run-id", original, "--reason", "Corrected parser bounds")
    replacement = call("start")
    history = state()
    assert history["runs"][0]["implementation_commit"] == "original"
    assert history["runs"][1]["implementation_commit"] == "corrected"
    assert history["corrections"][0]["reason"] == "Corrected parser bounds"
    assert history["recovery_authorization"]["consumed_by_run_id"] == replacement
    assert (output_root / "invalid" / original / "training" / "partial.json").is_file()


def test_test_access_marker_blocks_recovery_after_partial_test(ledger_control) -> None:
    call, state, _, _, stages = ledger_control
    run_id = call("start")
    for stage in stages[:4]:
        call("begin", "--run-id", run_id, "--stage", stage)
        call("stage", "--run-id", run_id, "--stage", stage)
    call("begin", "--run-id", run_id, "--stage", "run_replication_tests")
    assert state()["runs"][0]["test_access_started_at"]
    # The durable marker exists before the endpoint finishes, including a crash here.
    with pytest.raises(RuntimeError, match="after test access"):
        call("start")
    call("fail", "--run-id", run_id)
    with pytest.raises(RuntimeError, match="after test access"):
        call("authorize-recovery", "--run-id", run_id, "--reason", "partial test crash")


def test_completed_pipeline_cannot_be_started_again(ledger_control) -> None:
    call, _, _, _, stages = ledger_control
    run_id = call("start")
    with pytest.raises(RuntimeError, match="every frozen stage"):
        call("success", "--run-id", run_id)
    with pytest.raises(RuntimeError, match="execution order"):
        call("begin", "--run-id", run_id, "--stage", "run_replication_tests")
    for stage in stages:
        call("begin", "--run-id", run_id, "--stage", stage)
        call("stage", "--run-id", run_id, "--stage", stage)
    call("success", "--run-id", run_id)
    with pytest.raises(RuntimeError, match="after test access or completion"):
        call("start")
