#!/usr/bin/env bash
set -euo pipefail

mkdir -p artifacts/v0.3/logs

{
  python -VV
  python -m pip list --format=freeze
} > artifacts/v0.3/logs/environment.txt

run_step() {
  local log_path="$1"
  shift
  "$@" 2>&1 | tee "$log_path"
}

run_step artifacts/v0.3/logs/train_catboost.log python scripts/train_catboost.py
run_step \
  artifacts/v0.3/logs/select_extension_parameters.log \
  python scripts/select_extension_parameters.py
run_step artifacts/v0.3/logs/run_extension_tests.log python scripts/run_extension_tests.py
run_step \
  artifacts/v0.3/logs/generate_extension_report_tables.log \
  python scripts/generate_extension_report_tables.py

echo "Completed. Inspect artifacts/v0.3/test_results.json and artifacts/v0.3/report/."
