#!/usr/bin/env bash
set -euo pipefail

if [[ ! -d data/raw ]]; then
  echo "data/raw is missing; follow DATA.md before running the experiment." >&2
  exit 1
fi

mkdir -p artifacts/logs

{
  python -VV
  python -m pip list --format=freeze
} > artifacts/logs/environment.txt

run_step() {
  local log_path="$1"
  shift
  "$@" 2>&1 | tee "$log_path"
}

run_step artifacts/logs/prepare_wisdm.log python scripts/prepare_wisdm.py
run_step artifacts/logs/train_attribution.log python scripts/train_attribution.py
run_step artifacts/logs/select_parameters.log python scripts/select_parameters.py
run_step artifacts/logs/run_test.log python scripts/run_test.py
run_step artifacts/logs/generate_report_tables.log python scripts/generate_report_tables.py
python scripts/build_release_bundle.py

echo "Completed. Inspect artifacts/test_results.json, artifacts/report/, and dist/."
