# Changelog

## 0.2.0 - 2026-08-21

- Isolated all default smoke outputs below `artifacts/smoke/` and added an explicit `--force`
  requirement before smoke mode can target a reserved full-experiment artifact.
- Added a SHA-256 processed-data manifest covering metadata, normalization, and every client NPZ;
  new training, validation, and test stages verify and propagate this identity.
- Required candidates, selected bundles, test results, and report manifests to carry their own
  processed-data and source-revision provenance; retrospective sidecars are not accepted.
- Renamed the former detection-delay field to `penalized_detection_latency_score` for new runs and
  mapped the legacy field to that scientifically accurate label during reporting.
- Marked attack scales as family-specific and not geometry-matched in generated report tables.
- Extended the reproduction wrapper through deterministic report-table generation.
- Added strict validation for every frozen scientific configuration invariant and non-finite raw
  sensor values.
- Made JSON, model-bundle, training-directory, and interrupted-checkpoint publication resilient
  to partial writes.
- Added a commit-bound, data-free scientific release-bundle workflow.
- Added Python 3.11/3.12 CI, release metadata, and public-repository security guidance.

## 0.1.0 - 2026-08-20

- Added the prespecified WISDM preprocessing contract and fixed subject-disjoint split.
- Added compact-CNN federated training, controlled rotation drift, and two poisoning families.
- Added robust temporal attribution, constrained softmax fitting, and filtered aggregation.
- Added closed-loop validation, held-out cross-family testing, baselines, run-level intervals,
  provenance manifests, automated tests, and continuous integration.
- Audited all 51 WISDM phone-accelerometer records, prespecified three incomplete-subject
  exclusions, adopted a fixed 16/16/16 split, and made processed-data publication atomic.
