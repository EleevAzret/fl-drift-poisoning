# Reproducibility audit

The post-hoc CatBoost/Test-ID extension is governed by `EXTENSION_PROTOCOL.md` and
`configs/extension.yaml`. Its artifacts are isolated under `artifacts/v0.3/`; smoke artifacts use
`artifacts/smoke/v0.3/`. The published v0.2.0 artifacts are immutable inputs and must not be
overwritten.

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
