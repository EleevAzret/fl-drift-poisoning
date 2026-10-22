# Federated Concept-Drift and Poisoning Attribution

This repository is the executable research artifact for an experiment on distinguishing an
abrupt, label-preserving sensor-coordinate shift from untargeted model-poisoning updates in
synchronous federated learning. The scientific configuration is validated against the implemented
frozen protocol before every stage. Reportable results must be generated from a clean, reviewed
commit that is subsequently tagged; `--smoke` runs are software checks and are marked as such in
every artifact.

## Scientific scope

- Dataset: WISDM Smartphone and Smartwatch Activity and Biometrics, smartphone accelerometer,
  activities A--E, one subject per federated client. Forty-eight complete subjects are retained;
  three prespecified subjects lacking a required activity are excluded before modelling.
- Drift: persistent client-specific proper 3-D rotation beginning at round 25.
- Training attack: multiplicative inverse direction; held-out test attack: colluding mean
  sign-perturbation (the internal protocol identifier remains `inverse_sign`). Their numerical
  scale parameters are family-specific and are not geometry-matched.
- Attribution classes: normal update (N), transient drift response (D), and attack (A).
- Downstream policies: filtered aggregation, FedAvg, and coordinate-wise median.
- Statistical unit: one independently seeded federated run on a fixed subject split.

The experiment evaluates this controlled drift/attack family. It does not establish universal
identifiability or protection against adaptive, targeted, backdoor, Sybil, or secure-aggregation
settings.

## Repository layout

```text
configs/                    Frozen scientific configuration and subject splits
data/raw/                   User-supplied WISDM archive contents (ignored by Git)
data/processed/             Deterministically generated client windows (ignored)
src/fl_drift_poisoning/     Tested reference implementation
scripts/                    Preparation, training, selection, and test entry points
tests/                      Numerical and protocol invariants
artifacts/                  Generated models, manifests, and results (ignored)
provenance/                 Tracked processed-data identity used by release verification
dist/                       Generated source/result release bundles (ignored)
```

## Installation

The reference environment is Python 3.12.3. CPU execution is used to reduce platform-dependent
kernel variation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pip==24.3.1
python -m pip install -r requirements-dev.txt -e .
pytest
```

Exact direct dependencies and development tools are pinned in `requirements.txt` and
`requirements-dev.txt`. The fully resolved local verification environment is recorded in the
platform-specific `requirements-lock-macos-arm64.txt`; a release must additionally archive the
resolved Linux CI environment exported by each GitHub Actions matrix job. New reportable stage
artifacts record their platform, Python, NumPy and PyTorch versions, Git commit, source-tree hash,
and configuration hashes. Artifacts created before the first commit do not satisfy that contract
and are not accepted as release assets.

The wheel contains the reusable Python package. Use a source checkout or the source distribution
for the complete research workflow, including scripts, configurations, tests, and provenance.

## Data preparation

Download the dataset from the [official UCI record](https://doi.org/10.24432/C5HK59), extract it
below `data/raw/`, and run:

```bash
python scripts/prepare_wisdm.py
```

The preparation script audits all 51 source accelerometer files before atomically publishing the
48 eligible client files. It records SHA-256 hashes, activity-specific window counts, exclusions,
the fixed splits, and training-only normalization statistics. `processed_manifest.json` binds
`metadata.json`, `normalization.npz`, and every client NPZ by SHA-256. See [DATA.md](DATA.md) for
the complete transformation contract.

## Reproduce the experiment

```bash
python scripts/train_attribution.py
python scripts/select_parameters.py
python scripts/run_test.py
python scripts/generate_report_tables.py
```

Or run the guarded wrapper:

```bash
./reproduce.sh
```

The wrapper records one log per stage plus the resolved Python environment, generates report
tables, and finally builds a deterministic data-free result bundle under `dist/`. The final
release step intentionally fails when the working tree is dirty, no Git commit exists, or any
stage artifact was produced by another commit/source tree.

Full validation is parallel and resumable. The committed execution profile uses four worker
processes with two PyTorch threads each. Every trajectory is appended to a fingerprinted JSONL
checkpoint, and rerunning the command resumes only missing tasks. Use `--restart` only when an
existing checkpoint is intentionally being discarded. Runtime can be measured independently:

```bash
python scripts/benchmark_runtime.py
```

Closed-loop threshold validation restarts the complete federated trajectory for every parameter
tuple and is computationally expensive. To verify installation without producing scientific
results, append `--smoke` to the training, selection, and test commands. Their default chain is
isolated below `artifacts/smoke/`; a smoke command cannot write to a reserved full-experiment path
unless `--force` is explicitly supplied. Smoke-selected artifacts cannot be used by the full test
command. Smoke runs also use separate seed namespaces, so their trajectories cannot consume any
seed reserved for reportable training, validation, or testing.

Primary outputs are:

- `artifacts/training/training_features.npz` -- frozen attribution design matrix;
- `artifacts/training/candidates.json` -- fitted regularization candidates and provenance;
- `artifacts/selected_bundle.json` -- selected scaler, classifier, and thresholds;
- `artifacts/test_results.json` -- run-level metrics, Student-t intervals, baselines, and
  environment manifest.
- `artifacts/report/` -- deterministic long-form tables, paired comparisons, transfer data, and
  an input/output hash manifest for manuscript reporting.
- `provenance/processed_manifest.json` -- the tracked identity of the verified processed dataset.

Generated outputs are ignored by Git. After a tagged, clean-commit rerun,
`python scripts/build_release_bundle.py` copies the reportable artifacts, configurations, logs,
and processed-data manifest into a checksum-bound ZIP under `dist/`. Upload that ZIP as a GitHub
release asset and to Zenodo; never add raw or processed WISDM data to the bundle.

See [REPORTING.md](REPORTING.md) for the recommended tables, figure specifications, and
interpretation guardrails for the limitations and held-out cross-family transfer study.

## Post-hoc CatBoost and Test-ID extension

The locked v0.3 protocol is specified in [EXTENSION_PROTOCOL.md](EXTENSION_PROTOCOL.md) and
`configs/extension.yaml`. It adds CatBoost 1.2.10 without changing the four training-fitted
features, selects both model families on shared unfiltered FedAvg validation traces, and separates
the classifier-capacity analysis from closed-loop filtering-policy evaluation. It evaluates the
same held-out subjects under `test_inverse_direction` and `test_inverse_sign`; the first label
means attack-family-ID only and does not imply that subjects are in distribution.

Development smoke runs use validation subjects only:

```bash
python scripts/train_catboost.py --smoke
python scripts/select_extension_parameters.py --smoke
python scripts/run_extension_tests.py --smoke
```

After committing the reviewed implementation, the full pipeline is:

```bash
./reproduce_extension.sh
```

The full training, selection, and test entry points refuse a dirty working tree. All new outputs
are written below `artifacts/v0.3/`; legacy v0.2.0 artifacts are hash-locked inputs and are never
overwritten. The test stage also reruns the frozen v0.2.0 logistic Test-IS policy and requires its
legacy metrics to match before accepting any extension result.

## Prospective HAPT replication

The v0.4 conceptual-replication contract is frozen in
[REPLICATION_PROTOCOL.md](REPLICATION_PROTOCOL.md) and `configs/replication.yaml`. Its HAPT
preprocessor and readiness gate can be exercised without opening a scientific endpoint:

```bash
python scripts/prepare_hapt.py \
  --archive /path/to/synthetic-hapt.zip \
  --output-dir /tmp/hapt-processed-fixture \
  --synthetic
./reproduce_replication.sh --check-only --synthetic
```

Synthetic outputs are marked `reportable: false` and cannot overwrite `data/processed/hapt`.
The non-synthetic readiness check additionally verifies the official archive, the clean Git
commit, locked split and feasibility manifests, inherited configuration hashes, and CatBoost
version. No HAPT model, validation trace, or test endpoint is produced by `--check-only`.

The training-feature stage runs the same CNN and federated code used by the reportable pipeline.
Its synthetic profile is explicitly non-reportable and reduces execution to one seed, one scale,
27 rounds, and one local step while retaining the locked onset at round 25, so all N/D/A labels
occur. It writes outside `artifacts/v0.4/`:

```bash
python scripts/generate_replication_training.py \
  --processed-dir /tmp/hapt-processed-fixture \
  --output-dir /tmp/hapt-training-fixture \
  --synthetic
```

The candidate-pool stage then consumes that single training-feature matrix and its logistic
candidates, verifies that every candidate carries the same training-fitted scaler, and fits the
frozen CatBoost grid to exactly that matrix. A synthetic invocation evaluates only the first
CatBoost grid point:

```bash
python scripts/train_replication_candidates.py \
  --training-dir /tmp/hapt-training-fixture \
  --output /tmp/hapt-replication-candidates.json \
  --synthetic
```

The validation stage generates one shared unfiltered FedAvg trace per run, evaluates both model
families on the identical ordered records, and applies the frozen metric and tie-breakers:

```bash
python scripts/select_replication_parameters.py \
  --processed-dir /tmp/hapt-processed-fixture \
  --candidates /tmp/hapt-replication-candidates.json \
  --output-dir /tmp/hapt-replication-selection \
  --synthetic
```

The synthetic profile uses one validation trace and the first two thresholds, remains
non-reportable, and never accesses test subjects. The paired test stage then exercises both attack
families and both analysis arms:

```bash
python scripts/run_replication_tests.py \
  --processed-dir /tmp/hapt-processed-fixture \
  --selection-dir /tmp/hapt-replication-selection \
  --output /tmp/hapt-replication-test-results.json \
  --synthetic
```

Synthetic test execution uses validation subjects, one scale and one replicate. Test-ID and
Test-IS receive the same seed; fixed-trace models classify one shared FedAvg trace, while the
closed-loop branch separately runs logistic filtering, CatBoost filtering, FedAvg, and coordinate
median.

The reporting stage consumes the completed paired-test artifact, generates long-form summaries,
paired model and downstream contrasts, normalized confusion matrices, the prespecified primary
decision, and a final input/output hash manifest. A synthetic reporting fixture verifies the
locked equal-scale estimator against a worked example but always records
`scientific_verdict: not_applicable_synthetic`. The reduced one-scale/one-replicate execution
fixture above is intentionally too small for the inferential interval.

After reviewing and committing the complete implementation, inspect the exact reportable plan and
run the full pipeline from that clean commit:

```bash
./reproduce_replication.sh --plan
./reproduce_replication.sh
```

The wrapper checks readiness before accessing HAPT, then runs preprocessing, training-feature
generation, candidate fitting, validation selection, paired Test-ID/Test-IS execution, and final
reporting. Stage logs and the resolved Python environment are stored below
`artifacts/v0.4/logs/`. Do not run the no-argument command until the implementation review and
commit are complete.

## Reproducibility safeguards

- Subject-disjoint splits and a master seed are versioned.
- Component seeds are derived by SHA-256 from the master seed and semantic identifiers.
- Participation is stratified by role and cumulative counts differ by at most one within a role.
- Raw sensor vectors are rotated before frozen training-only normalization.
- The chronological 80/20 division precedes windowing; no window crosses the boundary.
- Client windows are sampled without replacement.
- Adam state is reset for every client participation; ten local steps reuse that participation's
  six-window batch, while stream windows are not reused across participations.
- Test attack family and test subjects are not used for fitting or parameter selection.
- Reported confidence intervals use run-level observations rather than individual updates.
- Every new pipeline stage verifies the processed-data manifest against the upstream artifact;
  mismatched NPZ files, normalization, metadata, or artifact lineage stop execution.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the audit checklist and artifact interpretation.

## Citation and licensing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22114709.svg)](https://doi.org/10.5281/zenodo.22114709)

> The source code and data-free experimental artifacts for version 0.2.0 are archived on
> Zenodo: https://doi.org/10.5281/zenodo.22114709.

The code is released under the MIT License. WISDM is distributed separately by UCI under
CC BY 4.0 and must be cited as:

> Weiss, G. (2019). WISDM Smartphone and Smartwatch Activity and Biometrics Dataset [Dataset].
> UCI Machine Learning Repository. https://doi.org/10.24432/C5HK59.
