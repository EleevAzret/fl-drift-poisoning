# Data contract

## Source

The experiment uses the **WISDM Smartphone and Smartwatch Activity and Biometrics Dataset**,
UCI dataset 507, DOI [`10.24432/C5HK59`](https://doi.org/10.24432/C5HK59), licensed CC BY 4.0.
The raw dataset is not redistributed by this repository.

Place the extracted UCI archive anywhere below `data/raw/`. The preparation command searches
for `**/raw/phone/accel/*.txt`, corresponding to the smartphone accelerometer files. Every raw
row must have the documented form:

```text
subject_id,activity_code,timestamp,x,y,z;
```

Source subjects 1600--1650 and activity codes A--E are audited. Their semantic labels are walking,
jogging, stairs, sitting, and standing, respectively. Raw inspection established before modelling
that subject 1609 lacks B, subject 1616 lacks B, and subject 1642 lacks C. These three subjects are
prespecified in `configs/experiment.yaml` and excluded; the remaining 48 form the experiment.

## Deterministic transformation

For every subject and retained activity, `prepare_wisdm.py` performs the following operations:

1. Parse finite three-axis samples and integer nanosecond timestamps.
2. Sort stably by timestamp. Identical duplicate timestamps are deduplicated; conflicting
   three-axis values at the same timestamp terminate preprocessing.
3. Split a record at any temporal gap greater than 0.25 seconds.
4. Linearly interpolate each contiguous record to a uniform 20-Hz grid.
5. Divide each resampled record chronologically at `floor(0.80 * n)`.
6. Independently window the two sides into 100-sample windows with stride 50.
7. Store unnormalised windows so experimental rotations can precede normalization.
8. Estimate per-axis mean and population standard deviation using only stream windows belonging
   to the 16 training subjects. Standard deviations are floored at `1e-8`.

Non-finite axis values are rejected before resampling. Short contiguous records that cannot form a
complete window are omitted. The script fails if an
included subject lacks stream or evaluation windows for any retained activity, or if an observed
exclusion differs from its prespecified missing activity. It never fills a gap, creates a window
across a gap or 80/20 boundary, or reuses an exhausted stream window.

Preparation is transactional: all 51 source files, exclusions, hashes, windows, and normalization
statistics are validated in a staging directory. `data/processed/` is replaced only after every
check succeeds, so a failed run cannot publish a partially processed dataset.

The published directory also contains `processed_manifest.json`. It records the SHA-256 of
`metadata.json`, `normalization.npz`, and every `subject_*.npz`, and records the expected subject
count. Training, validation, and testing recompute and verify these hashes before using the data.
An added, removed, or modified NPZ therefore invalidates the lineage instead of silently changing
the experiment.

## Splits and leakage controls

The immutable 16/16/16 split is stored in `configs/splits.yaml`. Training subjects determine feature
normalization and attribution fitting. Validation subjects select regularization and attribution
thresholds through restarted closed-loop trajectories. Test subjects are opened only by the
final test command. The test command uses the attack family that was withheld from training and
validation.

Processed `.npz` files and raw data are ignored by Git. `data/processed/metadata.json` records:

- the source DOI and license;
- SHA-256 of every raw phone-accelerometer file;
- stream/evaluation and per-activity window counts for every source subject;
- the 48 included and three excluded subject identifiers with reasons;
- training subject identifiers;
- fitted mean and standard deviation;
- the complete preprocessing configuration.

These records permit an independent researcher to verify that two installations used identical
source files and preprocessing decisions without distributing the dataset itself.
The tracked copy `provenance/processed_manifest.json` permits comparison with the frozen local
dataset without committing the processed arrays.
