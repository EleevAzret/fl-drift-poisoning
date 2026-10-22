#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fl_drift_poisoning.config import load_yaml
from fl_drift_poisoning.reproducibility import (
    execution_tree_sha256,
    require_clean_commit,
    sha256_file,
    write_json,
)

OUTPUTS = (
    "logs",
    "training",
    "candidates.json",
    "candidates_manifest.json",
    "selection",
    "test_results.json",
    "test_results_manifest.json",
    "report",
)

STAGES = (
    "prepare_hapt",
    "generate_replication_training",
    "train_replication_candidates",
    "select_replication_parameters",
    "run_replication_tests",
    "generate_replication_report",
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Maintain the durable v0.4 endpoint ledger.")
    parser.add_argument(
        "action", choices=("start", "begin", "stage", "fail", "success", "authorize-recovery")
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/v0.4"))
    parser.add_argument("--config", type=Path, default=Path("configs/replication.yaml"))
    parser.add_argument("--run-id")
    parser.add_argument("--stage")
    parser.add_argument(
        "--reason", help="Document the defect and its pre-test correction/recovery."
    )
    return parser.parse_args()


def _load(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Invalid replication endpoint ledger")
    return value


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _archive_outputs(output_root: Path, category: str, run_id: str) -> list[str]:
    destination = output_root / category / run_id
    moved: list[str] = []
    for relative in OUTPUTS:
        source = output_root / relative
        if not source.exists():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination / source.name))
        moved.append(relative)
    return moved


def _scientific_contract() -> dict[str, str]:
    """Keep recovery from silently changing the locked experimental specification."""
    lock = json.loads(Path("provenance/replication_lock.json").read_text(encoding="utf-8"))
    hashes = dict(lock["file_sha256"])
    config = load_yaml(Path("configs/replication.yaml"))
    for inherited in config["frozen_inheritance"].values():
        if isinstance(inherited, dict) and "path" in inherited and "sha256" in inherited:
            hashes[str(inherited["path"])] = str(inherited["sha256"])
    for name, expected in hashes.items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"Locked scientific contract changed: {name}")
    return hashes


def _execute(args: argparse.Namespace) -> None:
    config = load_yaml(args.config)
    replication_id = config["replication_id"]
    ledger = _load(args.ledger)
    if ledger is not None and ledger.get("replication_id") != replication_id:
        raise ValueError("Endpoint ledger belongs to another replication")

    if args.action == "start":
        implementation_commit = require_clean_commit()
        source_tree_sha256 = execution_tree_sha256()
        scientific_contract = _scientific_contract()
        if ledger is None:
            ledger = {
                "schema_version": 1,
                "replication_id": replication_id,
                "frozen_implementation_commit": implementation_commit,
                "frozen_source_tree_sha256": source_tree_sha256,
                "runs": [],
                "scientific_contract_sha256": scientific_contract,
            }
        runs = ledger.get("runs")
        if not isinstance(runs, list):
            raise ValueError("Endpoint ledger has invalid run history")
        if any(
            run.get("test_access_started_at") or run.get("status") == "complete" for run in runs
        ):
            raise RuntimeError("A fresh run is forbidden after test access or completion")
        if scientific_contract != ledger.get("scientific_contract_sha256"):
            raise RuntimeError("The locked scientific contract differs from the initial run")
        recovery = None
        if runs:
            recovery = ledger.get("recovery_authorization")
            if runs[-1].get("status") != "invalid" or not isinstance(recovery, dict):
                raise RuntimeError(
                    "A fresh run requires documented pre-test recovery authorization"
                )
            if recovery.get("previous_run_id") != runs[-1].get("run_id"):
                raise RuntimeError("Recovery authorization refers to another run")
            if recovery.get("consumed_by_run_id"):
                raise RuntimeError("Recovery authorization was already consumed")
        if ledger.get("frozen_implementation_commit") != implementation_commit:
            raise RuntimeError("Implementation commit changed after the first real endpoint")
        if ledger.get("frozen_source_tree_sha256") != source_tree_sha256:
            raise RuntimeError("Execution tree changed after the first real endpoint")
        run_id = uuid.uuid4().hex
        if any((args.output_root / name).exists() for name in OUTPUTS):
            raise RuntimeError(
                "Unbound outputs remain; invalidate/quarantine them before a new run"
            )
        runs.append(
            {
                "run_id": run_id,
                "started_at": _timestamp(),
                "status": "running",
                "current_stage": None,
                "completed_stages": [],
                "implementation_commit": implementation_commit,
                "source_tree_sha256": source_tree_sha256,
                "test_access_started_at": None,
            }
        )
        if recovery is not None:
            recovery["consumed_by_run_id"] = run_id
            for correction in ledger.get("corrections", []):
                if correction.get("authorized_at") == recovery.get("authorized_at"):
                    correction["consumed_by_run_id"] = run_id
        write_json(args.ledger, ledger)
        print(run_id)
        return

    if ledger is None or not args.run_id:
        raise ValueError("A ledger and --run-id are required for this action")
    runs = ledger.get("runs")
    if not isinstance(runs, list):
        raise ValueError("Endpoint ledger has invalid run history")
    matches = [run for run in runs if isinstance(run, dict) and run.get("run_id") == args.run_id]
    if len(matches) != 1:
        raise ValueError("Run ID is absent or duplicated in the endpoint ledger")
    run = matches[0]
    if run is not runs[-1]:
        raise RuntimeError("Only the most recent run may transition")

    if args.action == "authorize-recovery":
        if run.get("status") != "invalid" or run.get("quarantine_complete") is not True:
            raise RuntimeError("Recovery requires an invalid run with completed quarantine")
        if any(
            item.get("test_access_started_at") or item.get("status") == "complete" for item in runs
        ):
            raise RuntimeError("Recovery is forbidden after test access or completion")
        if not args.reason or not args.reason.strip():
            raise ValueError("Recovery requires a nonempty defect/correction --reason")
        if _scientific_contract() != ledger.get("scientific_contract_sha256"):
            raise RuntimeError("Recovery must preserve the locked scientific contract")
        commit = require_clean_commit()
        source = execution_tree_sha256()
        authorization = {
            "previous_run_id": args.run_id,
            "previous_implementation_commit": run["implementation_commit"],
            "previous_source_tree_sha256": run["source_tree_sha256"],
            "replacement_implementation_commit": commit,
            "replacement_source_tree_sha256": source,
            "reason": args.reason.strip(),
            "authorized_at": _timestamp(),
            "consumed_by_run_id": None,
        }
        ledger.setdefault("corrections", []).append(authorization)
        ledger["recovery_authorization"] = authorization
        ledger["frozen_implementation_commit"] = commit
        ledger["frozen_source_tree_sha256"] = source
        write_json(args.ledger, ledger)
        return

    if args.action in ("begin", "stage"):
        if not args.stage or run.get("status") != "running":
            raise ValueError("A running ledger entry and --stage are required")
        completed = run.get("completed_stages")
        if not isinstance(completed, list):
            raise ValueError("Ledger run has invalid completed stages")
        if len(completed) >= len(STAGES) or args.stage != STAGES[len(completed)]:
            raise RuntimeError("Stage does not follow the frozen execution order")
        if args.action == "begin":
            if run.get("current_stage") is not None:
                raise RuntimeError("A stage has already begun; invalidate the interrupted run")
            run["current_stage"] = args.stage
            if args.stage == "run_replication_tests":
                run["test_access_started_at"] = _timestamp()
        else:
            if run.get("current_stage") != args.stage:
                raise RuntimeError("Cannot complete a stage that has not begun")
            completed.append(args.stage)
            run["current_stage"] = None
        run["updated_at"] = _timestamp()
    elif args.action == "fail":
        if run.get("status") not in ("running", "invalid"):
            raise RuntimeError("A completed run cannot be invalidated by failure cleanup")
        run["status"] = "invalid"
        run["failed_stage"] = run.get("current_stage") or args.stage
        run["failure_reason"] = args.reason or "runner exited unsuccessfully or was interrupted"
        run["quarantine_complete"] = False
        # Persist invalidity first, so a failed move cannot leave an apparently active run.
        write_json(args.ledger, ledger)
        run["invalidated_outputs"] = _archive_outputs(args.output_root, "invalid", args.run_id)
        run["quarantine_complete"] = True
        run["finished_at"] = _timestamp()
    else:
        if (
            run.get("status") != "running"
            or run.get("completed_stages") != list(STAGES)
            or run.get("current_stage") is not None
        ):
            raise RuntimeError("Success requires completion of every frozen stage")
        run["status"] = "complete"
        run["current_stage"] = None
        run["finished_at"] = _timestamp()
    write_json(args.ledger, ledger)


def main() -> None:
    args = arguments()
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    # Serialize transitions, including competing starts and correction authorizations.
    with args.ledger.with_suffix(".lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        _execute(args)


if __name__ == "__main__":
    main()
