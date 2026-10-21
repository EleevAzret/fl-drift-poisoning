#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPOSITORY_ROOT"
export PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p artifacts/v0.3/logs

if [[ -x .venv/bin/python ]]; then
  PYTHON_BIN=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN=python3
else
  echo "Python interpreter not found (.venv/bin/python or python3 required)." >&2
  exit 127
fi

{
  "$PYTHON_BIN" -VV
  "$PYTHON_BIN" -m pip list --format=freeze
} > artifacts/v0.3/logs/environment.txt

run_step() {
  local log_path="$1"
  shift
  "$@" 2>&1 | tee "$log_path"
}

run_step artifacts/v0.3/logs/train_catboost.log "$PYTHON_BIN" scripts/train_catboost.py
run_step \
  artifacts/v0.3/logs/select_extension_parameters.log \
  "$PYTHON_BIN" scripts/select_extension_parameters.py
run_step \
  artifacts/v0.3/logs/run_extension_tests.log \
  "$PYTHON_BIN" scripts/run_extension_tests.py
run_step \
  artifacts/v0.3/logs/generate_extension_report_tables.log \
  "$PYTHON_BIN" scripts/generate_extension_report_tables.py

echo "Completed. Inspect artifacts/v0.3/test_results.json and artifacts/v0.3/report/."
