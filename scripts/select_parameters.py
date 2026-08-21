#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from fl_drift_poisoning.artifact_paths import resolve_artifact_path
from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.io import load_json, save_bundle
from fl_drift_poisoning.reproducibility import (
    environment_manifest,
    sha256_file,
    sha256_tree,
    verify_processed_identity,
)
from fl_drift_poisoning.validation import (
    build_validation_tasks,
    initialize_validation_worker,
    run_validation_task,
    select_validation_bundle,
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable closed-loop validation of attribution parameters."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Discard a matching or stale validation checkpoint and start again.",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Evaluate one parameter tuple and run."
    )
    parser.add_argument(
        "--smoke-grid-size",
        type=int,
        default=1,
        help="Use the first N attack and drift thresholds in smoke mode only.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow smoke mode to write to reserved full-experiment output paths.",
    )
    args = parser.parse_args(argv)
    if args.candidates is None:
        args.candidates = Path(
            "artifacts/smoke/training/candidates.json"
            if args.smoke
            else "artifacts/training/candidates.json"
        )
    args.output = resolve_artifact_path(
        args.output,
        Path("artifacts/selected_bundle.json"),
        Path("artifacts/smoke/selected_bundle.json"),
        smoke=args.smoke,
        force=args.force,
    )
    checkpoint = args.checkpoint
    if checkpoint is None:
        suffix = ".smoke-validation.jsonl" if args.smoke else ".validation.jsonl"
        checkpoint = args.output.with_name(args.output.stem + suffix)
    args.checkpoint = resolve_artifact_path(
        checkpoint,
        Path("artifacts/selected_bundle.validation.jsonl"),
        args.output.with_name(args.output.stem + ".smoke-validation.jsonl"),
        smoke=args.smoke,
        force=args.force,
    )
    return args


def _fingerprint(args: argparse.Namespace, smoke: bool, task_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for path in (
        args.config,
        args.training_config,
        args.splits,
        args.candidates,
        args.processed_dir / "processed_manifest.json",
        Path(__file__),
    ):
        digest.update(str(path).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    source_root = Path(__file__).parents[1] / "src"
    digest.update(sha256_tree(source_root).encode())
    digest.update(b"smoke" if smoke else b"full")
    for task_id in task_ids:
        digest.update(task_id.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _checkpoint_path(args: argparse.Namespace) -> Path:
    if args.checkpoint is not None:
        return args.checkpoint
    suffix = ".smoke-validation.jsonl" if args.smoke else ".validation.jsonl"
    return args.output.with_name(args.output.stem + suffix)


def _load_checkpoint(path: Path, fingerprint: str, restart: bool) -> dict[str, dict[str, object]]:
    if restart and path.exists():
        path.unlink()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"type": "header", "schema_version": 1, "fingerprint": fingerprint},
                    sort_keys=True,
                )
                + "\n"
            )
        return {}

    completed: dict[str, dict[str, object]] = {}
    lines = path.read_bytes().splitlines(keepends=True)
    if not lines:
        raise ValueError(f"Checkpoint {path} is empty")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in checkpoint header {path}:1") from error
    if header.get("type") != "header" or header.get("fingerprint") != fingerprint:
        raise ValueError(
            f"Checkpoint {path} belongs to another protocol; pass --restart to replace it"
        )
    for index, line in enumerate(lines[1:], start=1):
        line_number = index + 1
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            is_truncated_tail = index == len(lines) - 1 and not line.endswith((b"\n", b"\r"))
            if not is_truncated_tail:
                raise ValueError(f"Invalid JSON in checkpoint {path}:{line_number}") from error
            truncate_at = sum(len(part) for part in lines[:index])
            with path.open("r+b") as handle:
                handle.truncate(truncate_at)
                handle.flush()
                os.fsync(handle.fileno())
            break
        if value.get("type") != "result":
            raise ValueError(f"Invalid checkpoint entry at {path}:{line_number}")
        result = value["result"]
        task_id = str(result["task_id"])
        if task_id in completed and completed[task_id] != result:
            raise ValueError(f"Conflicting duplicate checkpoint task: {task_id}")
        completed[task_id] = result
    return completed


def _append_result(path: Path, result: dict[str, object], fsync: bool) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "result", "result": result}, sort_keys=True) + "\n")
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def main() -> None:
    args = arguments()
    config = load_yaml(args.config)
    training_config = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training_config)
    training_artifact = load_json(args.candidates)
    if training_artifact.get("smoke_run") and not args.smoke:
        raise ValueError("Smoke-trained candidates cannot be used for the full validation protocol")
    processed_identity = verify_processed_identity(
        args.processed_dir, training_artifact.get("processed_data")
    )

    candidate_values = training_artifact["candidates"]
    thresholds = [float(value) for value in config["attribution"]["thresholds"]]
    scales = [float(value) for value in config["event"]["attack_scales"]]
    replicates = int(config["replicates"]["validation"])
    if args.smoke:
        if not 1 <= args.smoke_grid_size <= len(thresholds):
            raise ValueError("smoke-grid-size must lie within the threshold grid")
        candidate_values = candidate_values[:1]
        thresholds = thresholds[: args.smoke_grid_size]
        scales = scales[:1]
        replicates = 1

    execution = config["execution"]
    workers = (
        args.workers
        if args.workers is not None
        else (1 if args.smoke else int(execution["validation_workers"]))
    )
    torch_threads = (
        args.torch_threads
        if args.torch_threads is not None
        else int(execution["torch_threads_per_worker"])
    )
    if workers <= 0 or torch_threads <= 0:
        raise ValueError("workers and torch_threads must be positive")

    seed_namespace = "smoke_validation" if args.smoke else "validation"
    tasks = build_validation_tasks(
        len(candidate_values), thresholds, scales, replicates, seed_namespace
    )
    task_by_id = {task.task_id: task for task in tasks}
    if len(task_by_id) != len(tasks):
        raise RuntimeError("Validation task identifiers are not unique")

    checkpoint = _checkpoint_path(args)
    fingerprint = _fingerprint(args, args.smoke, [task.task_id for task in tasks])
    completed = _load_checkpoint(checkpoint, fingerprint, args.restart)
    unexpected = set(completed) - set(task_by_id)
    if unexpected:
        raise ValueError(f"Checkpoint contains unexpected tasks: {sorted(unexpected)[:3]}")
    pending = [task for task in tasks if task.task_id not in completed]
    fsync = bool(execution["checkpoint_fsync"])

    initializer_args = (
        str(args.config),
        str(args.training_config),
        str(args.splits),
        str(args.candidates),
        str(args.processed_dir),
        torch_threads,
    )
    if workers == 1:
        initialize_validation_worker(*initializer_args)
        for index, task in enumerate(pending, start=1):
            result = run_validation_task(task)
            _append_result(checkpoint, result, fsync)
            completed[task.task_id] = result
            print(json.dumps({"completed": index, "remaining": len(pending) - index}))
    elif pending:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=initialize_validation_worker,
            initargs=initializer_args,
        ) as executor:
            futures = {executor.submit(run_validation_task, task): task for task in pending}
            for index, future in enumerate(as_completed(futures), start=1):
                task = futures[future]
                result = future.result()
                if result["task_id"] != task.task_id:
                    raise RuntimeError("Validation worker returned the wrong task identifier")
                _append_result(checkpoint, result, fsync)
                completed[task.task_id] = result
                print(json.dumps({"completed": index, "remaining": len(pending) - index}))

    if len(completed) != len(tasks):
        raise RuntimeError("Validation checkpoint is incomplete")
    ordered_results = [completed[task.task_id] for task in tasks]
    best_bundle, rows = select_validation_bundle(ordered_results, candidate_values)
    expected_runs = len(scales) * replicates
    if any(int(row["runs"]) != expected_runs for row in rows):
        raise RuntimeError("A validation parameter tuple has an incomplete set of runs")

    save_bundle(
        args.output,
        best_bundle,
        {
            "smoke_run": args.smoke,
            "selection_rule": "max macro-F1; min poisoning acceptance; min drift rejection",
            "validation_results": rows,
            "validation_tasks": len(tasks),
            "validation_workers": workers,
            "torch_threads_per_worker": torch_threads,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "entrypoint_sha256": sha256_file(Path(__file__)),
            "environment": environment_manifest([args.config, args.training_config, args.splits]),
            "protocol_fingerprint": fingerprint,
            "processed_data": processed_identity,
            "training_candidates_sha256": sha256_file(args.candidates),
        },
    )
    print(
        json.dumps(
            {
                "selected": str(args.output),
                "evaluated_tuples": len(rows),
                "validation_tasks": len(tasks),
                "resumed_tasks": len(tasks) - len(pending),
            }
        )
    )


if __name__ == "__main__":
    main()
