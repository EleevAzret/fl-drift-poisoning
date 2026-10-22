# Reproducibility audit

The post-hoc CatBoost/Test-ID extension is governed by `EXTENSION_PROTOCOL.md` and
`configs/extension.yaml`. Its artifacts are isolated under `artifacts/v0.3/`; smoke artifacts use
`artifacts/smoke/v0.3/`. The published v0.2.0 artifacts are immutable inputs and must not be
overwritten.

The prospective HAPT replication is governed separately by `REPLICATION_PROTOCOL.md` and
`configs/replication.yaml`. Before its implementation commit, only synthetic preprocessing tests
and structural archive checks are permitted. `./reproduce_replication.sh --check-only
--synthetic` validates the locked contract without training a model or opening validation/test.
The reportable HAPT preprocessing command requires the official archive hash and a clean commit;
its metadata records the protocol-producing commit, implementation commit, source-tree hash,
dependency versions, configuration hashes, and processed-data manifest.

`scripts/generate_replication_training.py` now generates the HAPT training trace, fits the shared
robust scaler, and publishes the scaled feature matrix plus logistic candidates. It uses the
locked HAPT client split, seed namespace, FedAvg trace, two-pass epsilon procedure, CNN, and local
training implementation. Its synthetic profile records the deliberate reductions to one seed,
one scale, 27 rounds, and one local step; the onset remains round 25, so N/D/A are all exercised.

`scripts/train_replication_candidates.py` validates those inputs and the CatBoost version, checks
finite N/D/A features and literal scaler identity, and fits CatBoost on the same matrix. Synthetic
outputs are forbidden under `artifacts/v0.4/`. Reportable execution requires a clean commit,
reportable processed HAPT data, the complete frozen logistic grid, and output under
`artifacts/v0.4/`. Neither stage may run on real HAPT before the remaining runner stages are
complete and the implementation commit is frozen.

`scripts/select_replication_parameters.py` implements the frozen validation-only selection. It
verifies explicit synthetic/reportable status, processed-data identity, protocol lineage, shared
scaler identity, and the exact logistic/CatBoost candidate grids before generating any trace.
Both families classify the same ordered unfiltered FedAvg records. Selection maximizes mean
N/D/A macro-F1 and then minimizes poisoning acceptance, D-to-A rejection, candidate index,
`tau_attack`, and `tau_drift`, in that order. The synthetic profile uses one scale, one replicate,
27 rounds, one local step, and thresholds `0.3` and `0.4`; it does not access test subjects.

`scripts/run_replication_tests.py` implements the paired Test-ID/Test-IS stage. Reportable mode
uses only the held-out test split; synthetic mode substitutes validation subjects and is explicitly
non-reportable. The seed is derived from `(master_seed, v04_hapt_test, replicate, scale)` without
the regime name, so each Test-ID/Test-IS pair shares initialization, roles, schedules, streams,
rotations, and attack parameters. The fixed arm evaluates both selected models on one FedAvg trace
per condition. The closed-loop arm independently runs logistic filtering, CatBoost filtering,
FedAvg, and coordinate median. Numeric scales across attack families remain descriptive rather
than geometry-matched.

`scripts/generate_replication_report.py` implements the frozen equal-scale paired estimator and
Welch-Satterthwaite interval, applies the prespecified confirmation rule, and emits a final
manifest binding the test artifact, locked protocol files, raw archive, processed-data identity,
implementation commit, source tree, environment, and every report table. Reportable mode requires
the complete held-out design, the same clean implementation commit, and the official archive hash.
Synthetic mode can validate the arithmetic but emits no scientific verdict. The no-argument
`reproduce_replication.sh` now wires all stages together; `--plan` is read-only, and
`--check-only --synthetic` remains the endpoint-free readiness check.

Every v0.4 boundary is content-addressed. `prepare_manifest.json`, `training_manifest.json`,
`candidates_manifest.json`, `selection_manifest.json`, and `test_results_manifest.json` bind the
exact upstream files to the processed-data identity, all five locked input hashes, the complete
execution-tree hash (`src/`, `scripts/`, shell runners, and `pyproject.toml`), and pinned NumPy,
SciPy, PyTorch, CatBoost, and PyYAML versions. A downstream stage refuses changed or incomplete
inputs before opening its model or data endpoint. The final report additionally hashes
`artifacts/v0.4/logs/environment.txt`.

Reportable endpoints can only be opened by the no-argument runner. It creates the ignored but
durable `provenance/runtime/replication_endpoint_ledger.json`, freezes the implementation commit
and execution-tree hash at the first real endpoint, and exports a run identifier inherited by all
stage provenance. A failed run is recorded as `invalid`; its generated downstream outputs are
moved with their logs under `artifacts/v0.4/invalid/<run-id>/`. The runner records each stage's
beginning before execution, including a durable test-access marker before invoking the test
stage. A fresh run or recovery is forbidden after that marker or successful completion. Direct
reportable stage invocation without the active ledger run and matching begun stage is rejected.
The EXIT handler records failures inside functions and pipelines; SIGINT/SIGTERM also invalidate
the run. An uncatchable interruption leaves a running entry that blocks a fresh start and must
be explicitly invalidated before recovery. Invalidity is persisted before quarantine is attempted;
incomplete quarantine blocks recovery.

A pre-test correctness correction or recovery requires an explicit defect rationale. After
invalidating the prior run and quarantining its outputs, commit the reviewed correction and run:

```bash
python scripts/manage_replication_ledger.py authorize-recovery \
  --ledger provenance/runtime/replication_endpoint_ledger.json \
  --run-id <invalid-run-id> \
  --reason "Describe the correctness defect and its correction"
./reproduce_replication.sh
```

This transition preserves both implementation identities, the original run, and the rationale;
it cannot change locked protocol/configuration or inherited configuration hashes, and cannot be
used after any test access. The authorization is consumed by one replacement run. A manual
`fail --run-id ... --reason ...` transition is available to reconcile an interrupted running
entry; it never clears a recorded test-access marker. Do not delete or reset the ledger.

## Before a reportable run

- [ ] Verify author/copyright metadata in `CITATION.cff`, `pyproject.toml`, and `LICENSE`.
- [ ] Create the first reviewed Git commit; add the public URL after the GitHub repository exists.
- [ ] Verify `git status` contains no unintended code or configuration changes.
- [ ] Run `ruff check .`, `ruff format --check .`, and `pytest` successfully.
- [ ] Obtain WISDM only from the official UCI record.
- [ ] Run preprocessing from an empty `data/processed/` directory.
- [ ] Inspect `metadata.json` and retain its raw-file hashes with the research archive.
- [ ] Verify `processed_manifest.json` against all client NPZ files and `normalization.npz`.
- [ ] Confirm 51 audited source subjects, 48 included clients, and the three prespecified exclusions.
- [ ] Run the full commands without `--smoke`.
- [ ] Preserve all JSON/JSONL/NPZ artifacts and terminal logs.
- [ ] Build the release bundle from the clean result-producing commit and only then create its tag.

## Randomness contract

`master_seed` is committed in `configs/experiment.yaml`. A component seed is the first 32 bits of
SHA-256 applied to the master seed and semantic components such as split, replicate, attack scale,
client, and operation. Therefore adding an unrelated random draw cannot silently shift every
later seed. Python, NumPy, and PyTorch are seeded at the start of each run and PyTorch deterministic
algorithms are requested.

The fixed 16-subject test split supports inference over run-level random initialization,
participation, client roles, rotations, and stream order. Its Student-t intervals do **not**
represent uncertainty over the population of possible people. Population-level claims require
additional repeated subject splits or a hierarchical bootstrap and are outside this protocol.

## Parameter selection contract

Attribution features are collected from unfiltered FedAvg training trajectories. A deterministic
pilot pass estimates the median training-update norm; the same trajectories are then restarted to
compute features with the frozen cosine floor. Robust feature normalization is fitted once and
frozen. A sum-to-zero three-class softmax model is fitted for each regularization value. Every
validation tuple restarts model parameters, data cursors, histories, roles, participation
schedules, event seeds, and optimizer state through a complete rerun.

Validation trajectories are independent process tasks. Their task identifiers encode the model,
two thresholds, attack scale, replicate, and seed namespace. A checkpoint is accepted only when
its protocol fingerprint matches the configurations, candidate artifact, processed-data manifest,
selection entrypoint, source tree, run mode, and exact task set. Result aggregation follows
canonical task order, so process completion order cannot affect model selection.

Ten local steps were frozen before reportable attribution training. No local-step sensitivity
result is claimed because the preliminary development traces were not preserved as a release-grade
artifact. The same six-window batch is reused within one participation, and Adam state is reset at
the next participation. Changing this choice requires a new protocol version and new untouched
selection/test stages.

Selection maximizes mean N/D/A macro-F1. Exact ties minimize poisoning acceptance, then minimize
the fraction of oracle-D updates predicted as attacks. The inverse-sign family and test subjects
are excluded from all selection. Any exploratory change made after viewing test results requires
a new untouched test protocol and must be disclosed.

## Metric denominators

- **Attribution macro-F1:** unweighted mean of classwise F1 for N, D, and A over structurally valid
  updates for which attribution is attempted.
- **Poisoning acceptance:** fraction of oracle-A updates not predicted A.
- **Drift-to-attack rejection:** fraction of oracle-D updates predicted A.
- **Penalized detection-latency score:** zero-based position of the first D prediction among valid
  post-change D-labelled participations; an undetected client receives the fixed penalty
  `L_D + 1`, after which client values are averaged. This is not an ordinary mean detection time
  and is not a censoring-aware survival estimate.
- **Abstention:** fraction of rounds in which the attribution filter admits no update.
- **Post-drift activity macro-F1:** five-class macro-F1 on the held-out 20% windows after applying
  the same client rotation and the frozen training-only normalization.

Confidence intervals are two-sided 95% Student-t intervals across independent run-level metric
values. Update-level observations are never treated as statistically independent replicates.

## Attack-scale interpretation

The numerical scale is family-specific. For inverse direction it is the multiplier `a` in
`-a * u`. For the colluding mean sign-perturbation it is `c` in
`gamma = c * ||b|| / sqrt(d)`, followed by `b - gamma * sign(b)`. Equal numeric values across
these families are not geometry-matched attack strengths. Validation-to-test differences combine
this family/geometric change with a disjoint subject split and must not be interpreted as a
family-only causal effect.

## Archival release

Create the first reviewed commit before the reportable rerun. Run the unchanged full protocol from
that clean commit, then execute `python scripts/build_release_bundle.py`. The command refuses a dirty
tree, a missing commit, incomplete artifacts, or artifacts whose embedded commit/source-tree hash
does not match the checkout. Create a tag matching `CITATION.cff`, publish the repository, and
archive the tag plus generated ZIP with Zenodo. Add the DOI to `CITATION.cff` and the manuscript's
Data and Code Availability statement. Never archive raw or processed WISDM arrays; publish only
source hashes, processed-data metadata, code, configurations, logs, and permitted result artifacts.
