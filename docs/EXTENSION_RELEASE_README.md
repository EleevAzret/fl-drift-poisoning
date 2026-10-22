# Experimental extension archive (v0.3 + v0.4)

This archive accompanies the previously published v0.2.0 research package, available at
[Zenodo, DOI 10.5281/zenodo.22114709](https://doi.org/10.5281/zenodo.22114709). It adds the
CatBoost/Test-ID extension (v0.3) and the prospective HAPT conceptual replication (v0.4); it does
not replace or silently revise the v0.2.0 record.

The archive contains the frozen protocols, configurations, reportable result tables, selected model
bundles, logs, and source snapshots at the exact Git commits recorded in `bundle_manifest.json`.
That manifest gives SHA-256 and byte size for every payload file (the manifest itself is excluded).
Verify the downloaded ZIP itself with the SHA-256 value printed by the builder; the bundle manifest
cannot contain its own ZIP hash without becoming self-referential.

No raw or processed sensor data, training feature arrays, or record-level validation traces are
redistributed. In particular, HAPT must be obtained separately from its official UCI record and
prepared according to `REPLICATION_PROTOCOL.md`. The v0.2.0 package remains the source of the
original experiment artifacts; its DOI is listed above.

To validate the local release plan without creating files, run:

```sh
PYTHONPATH=src python scripts/build_extension_release_bundle.py --plan
```

After committing the release tooling and confirming a clean worktree, run the command without
`--plan` to create `dist/extension-release/` and `dist/extension-release.zip`. The builder refuses to
overwrite either output. The ZIP is deterministic for identical inputs.
