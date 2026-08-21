#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.reproducibility import environment_manifest, write_json

CHILD_CODE = r"""
import json
import sys
import time
from pathlib import Path

import torch

threads = int(sys.argv[1])
torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

from fl_drift_poisoning.config import load_yaml, validate_config
from fl_drift_poisoning.experiment import run_federated
from fl_drift_poisoning.io import load_bundle, load_normalization
from fl_drift_poisoning.reproducibility import (
    derive_seed,
    verify_processed_identity,
)

config = load_yaml(Path(sys.argv[2]))
training = load_yaml(Path(sys.argv[3]))
splits = load_yaml(Path(sys.argv[4]))
processed = Path(sys.argv[6])
replicate = int(sys.argv[7])
validate_config(config, splits, training)
bundle, provenance = load_bundle(Path(sys.argv[5]))
verify_processed_identity(processed, provenance.get("processed_data"))
scale = float(config["event"]["attack_scales"][0])
seed = derive_seed(config["master_seed"], "runtime_benchmark", replicate, scale)
start = time.perf_counter()
result = run_federated(
    config=config,
    training_config=training,
    processed_dir=processed,
    subject_ids=splits["validation"],
    normalization=load_normalization(processed),
    run_seed=seed,
    attack_family=config["event"]["training_attack"],
    attack_scale=scale,
    bundle=bundle,
)
elapsed = time.perf_counter() - start
print(json.dumps({
    "threads": threads,
    "replicate": replicate,
    "seconds": elapsed,
    "attribution_macro_f1": result.metrics["attribution_macro_f1"],
}))
"""


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark one closed-loop validation trajectory.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/selected_bundle.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/runtime_benchmark.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--training-config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.repeats <= 0 or any(value <= 0 for value in args.threads):
        raise ValueError("repeats and thread counts must be positive")
    rows = []
    for threads in args.threads:
        for replicate in range(args.repeats):
            command = [
                sys.executable,
                "-c",
                CHILD_CODE,
                str(threads),
                str(args.config),
                str(args.training_config),
                str(args.splits),
                str(args.bundle),
                str(args.processed_dir),
                str(replicate),
            ]
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode != 0:
                raise RuntimeError(
                    "Benchmark child failed "
                    f"(threads={threads}, replicate={replicate}, "
                    f"returncode={completed.returncode}):\n{completed.stderr}"
                )
            rows.append(json.loads(completed.stdout))

    config = load_yaml(args.config)
    training = load_yaml(args.training_config)
    splits = load_yaml(args.splits)
    validate_config(config, splits, training)
    task_count = (
        len(config["attribution"]["lambdas"])
        * len(config["attribution"]["thresholds"]) ** 2
        * len(config["event"]["attack_scales"])
        * int(config["replicates"]["validation"])
    )
    by_threads = {
        str(threads): statistics.median(row["seconds"] for row in rows if row["threads"] == threads)
        for threads in args.threads
    }
    best_threads = min(by_threads, key=by_threads.get)
    seconds_per_task = by_threads[best_threads]
    workers = int(config["execution"]["validation_workers"])
    output = {
        "benchmark_only": True,
        "rows": rows,
        "median_seconds_by_threads": by_threads,
        "best_torch_threads": int(best_threads),
        "validation_tasks": task_count,
        "serial_estimated_hours": task_count * seconds_per_task / 3600.0,
        "ideal_parallel_estimated_hours": task_count * seconds_per_task / workers / 3600.0,
        "configured_workers": workers,
        "environment": environment_manifest([args.config, args.training_config, args.splits]),
    }
    write_json(args.output, output)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
