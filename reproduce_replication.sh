#!/usr/bin/env bash
set -Eeuo pipefail

REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPOSITORY_ROOT"
export PYTHONPATH="$REPOSITORY_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -x .venv/bin/python ]]; then
  PYTHON_EXECUTABLE=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_EXECUTABLE=python3
else
  echo "Python interpreter not found (.venv/bin/python or python3 required)." >&2
  exit 127
fi

if [[ "${1:-}" == "--plan" ]]; then
  if [[ "$#" -ne 1 ]]; then
    echo "--plan does not accept additional arguments" >&2
    exit 2
  fi
  printf '%s\n' \
    "scripts/check_replication_readiness.py --check-only" \
    "scripts/prepare_hapt.py" \
    "scripts/generate_replication_training.py" \
    "scripts/train_replication_candidates.py" \
    "scripts/select_replication_parameters.py" \
    "scripts/run_replication_tests.py" \
    "scripts/generate_replication_report.py"
  exit 0
fi

if [[ "${1:-}" == "--check-only" ]]; then
  exec "$PYTHON_EXECUTABLE" scripts/check_replication_readiness.py "$@"
fi

if [[ "$#" -ne 0 ]]; then
  echo "Usage: ./reproduce_replication.sh [--plan | --check-only [--synthetic] ...]" >&2
  exit 2
fi

"$PYTHON_EXECUTABLE" scripts/check_replication_readiness.py --check-only

LEDGER_PATH=provenance/runtime/replication_endpoint_ledger.json
RUN_ID="$($PYTHON_EXECUTABLE scripts/manage_replication_ledger.py start \
  --ledger "$LEDGER_PATH")"
export REPLICATION_RUN_ID="$RUN_ID"
CURRENT_STAGE=prepare_hapt

record_run_exit() {
  local exit_code="$?"
  trap - EXIT INT TERM
  if [[ "$RUN_COMPLETE" != true ]]; then
    "$PYTHON_EXECUTABLE" scripts/manage_replication_ledger.py fail \
      --ledger "$LEDGER_PATH" \
      --run-id "$RUN_ID" \
      --stage "$CURRENT_STAGE" || {
        echo "Failed to persist invalidation; ledger must be reconciled before recovery." >&2
      }
    if [[ "$exit_code" -eq 0 ]]; then
      exit_code=1
    fi
  fi
  exit "$exit_code"
}
RUN_COMPLETE=false
trap record_run_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p artifacts/v0.4/logs
{
  "$PYTHON_EXECUTABLE" -VV
  "$PYTHON_EXECUTABLE" -m pip list --format=freeze
} > artifacts/v0.4/logs/environment.txt

run_step() {
  local log_path="$1"
  shift
  "$PYTHON_EXECUTABLE" scripts/manage_replication_ledger.py begin \
    --ledger "$LEDGER_PATH" --run-id "$RUN_ID" --stage "$CURRENT_STAGE"
  "$@" 2>&1 | tee "$log_path"
  "$PYTHON_EXECUTABLE" scripts/manage_replication_ledger.py stage \
    --ledger "$LEDGER_PATH" --run-id "$RUN_ID" --stage "$CURRENT_STAGE"
}

run_step \
  artifacts/v0.4/logs/prepare_hapt.log \
  "$PYTHON_EXECUTABLE" scripts/prepare_hapt.py
CURRENT_STAGE=generate_replication_training
run_step \
  artifacts/v0.4/logs/generate_replication_training.log \
  "$PYTHON_EXECUTABLE" scripts/generate_replication_training.py \
  --output-dir artifacts/v0.4/training
CURRENT_STAGE=train_replication_candidates
run_step \
  artifacts/v0.4/logs/train_replication_candidates.log \
  "$PYTHON_EXECUTABLE" scripts/train_replication_candidates.py \
  --training-dir artifacts/v0.4/training \
  --output artifacts/v0.4/candidates.json
CURRENT_STAGE=select_replication_parameters
run_step \
  artifacts/v0.4/logs/select_replication_parameters.log \
  "$PYTHON_EXECUTABLE" scripts/select_replication_parameters.py \
  --processed-dir data/processed/hapt \
  --candidates artifacts/v0.4/candidates.json \
  --output-dir artifacts/v0.4/selection
CURRENT_STAGE=run_replication_tests
run_step \
  artifacts/v0.4/logs/run_replication_tests.log \
  "$PYTHON_EXECUTABLE" scripts/run_replication_tests.py \
  --processed-dir data/processed/hapt \
  --selection-dir artifacts/v0.4/selection \
  --output artifacts/v0.4/test_results.json
CURRENT_STAGE=generate_replication_report
run_step \
  artifacts/v0.4/logs/generate_replication_report.log \
  "$PYTHON_EXECUTABLE" scripts/generate_replication_report.py
"$PYTHON_EXECUTABLE" scripts/manage_replication_ledger.py success \
  --ledger "$LEDGER_PATH" --run-id "$RUN_ID"
RUN_COMPLETE=true

echo "Completed. Inspect artifacts/v0.4/test_results.json and artifacts/v0.4/report/."
