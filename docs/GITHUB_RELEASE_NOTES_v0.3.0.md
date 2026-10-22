# v0.3.0 — CatBoost/Test-ID extension and HAPT conceptual replication

This release packages the completed experimental extensions to the v0.2.0 federated
concept-drift and poisoning attribution study.

## Contents

- v0.3: CatBoost comparison and a separate Test-ID condition, alongside the original Test-IS
  analysis.
- v0.4: prospective conceptual replication on HAPT, with subject-disjoint evaluation.
- Frozen protocols and configurations, reportable results, selected model bundles, run logs,
  provenance manifests, and source snapshots at the exact experiment commits.

## Main result

The CatBoost advantage observed in the v0.3 WISDM experiment did not replicate on HAPT. On the
prespecified HAPT Test-IS endpoint, CatBoost minus logistic-regression macro-F1 was −0.009850
(95% paired CI [−0.051990, 0.032289]; 30 paired runs). The interval includes zero; this is a failed
replication of the earlier advantage, not evidence that the models are equivalent.

The v0.3 report separately records the Test-IS and Test-ID results. Neither extension changes the
original v0.2.0 results or the manuscript.

## Data and provenance

No raw or processed sensor data, training feature arrays, or record-level validation traces are
included. HAPT must be obtained separately from its official UCI record and prepared according to
the frozen replication protocol. Experiment source revisions are recorded in the bundle manifest:

- v0.3: `432a1ca2ec90dca69a82a531434f515b38178bae`
- v0.4: `e282b6f6a0c58cc82ec565c8de8991fe910a6b8f`

The extension archive SHA-256 is:

```text
8c34b72fdc931376412ac98c708861ac037162ba993f44b68c96e4436b3a0b0c
```

The previous v0.2.0 release is archived at [Zenodo, DOI 10.5281/zenodo.22114709](https://doi.org/10.5281/zenodo.22114709).
The GitHub repository is enabled for Zenodo's automatic release archiving. The v0.3.0 Zenodo
record and DOI will be added after Zenodo processes the release and its contents have been verified.
