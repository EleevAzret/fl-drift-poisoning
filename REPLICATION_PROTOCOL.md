# Prospective v0.4 protocol: independent HAPT replication

Status: `prospective_locked_before_implementation`
Drafted: 2026-10-22
Target artifact root: `artifacts/v0.4/`

No v0.4 model has been trained and no v0.4 validation or test endpoint has been inspected. This
document freezes the intended conceptual replication before implementation of the experimental
runner. The machine-readable specification is `configs/replication.yaml`; exact subject IDs are in
`configs/replication_splits.yaml`.

## Dataset decision and failed candidates

The initial candidate, KU-HAR version 5, was downloaded from Mendeley Data and subjected only to a
filename-level coverage audit. The prespecified gate required at least 48 participants covering all
five mapped activity classes. No participant had exactly five target source folders and only 18 had
all six (`Stand`, `Sit`, `Walk`, `Run`, `Stair-up`, `Stair-down`). KU-HAR is therefore rejected for
the confirmatory v0.4 role. No client-pool reduction, activity substitution, relaxed coverage rule,
or window reuse is introduced after this failure.

The preferred fallback, MobiAct v2, requires an email request and a signed database-use agreement.
No agreement can be accepted on the researcher's behalf in this workflow, so MobiAct remains a
future procedural-replication option rather than the executable v0.4 dataset.

The executable fallback is UCI HAPT, DOI `10.24432/C54G7M`: 30 volunteers, a waist-mounted Samsung
Galaxy S II, and raw tri-axial acceleration at 50 Hz. The current UCI record labels the dataset
CC BY 4.0, while the embedded historical README prohibits commercial use. This work uses it only
for non-commercial research and does not redistribute raw data. This conservative policy documents
the conflict; it does not purport to resolve it legally.

## Feasibility audit and preprocessing

The official 79,596,192-byte archive has SHA-256
`4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09`. The audit reads raw-file
identifiers and label spans but computes no learned representation or experimental endpoint.

Every subject 1--30 passes the resource gate only with a one-second window after resampling to
20 Hz. With the frozen requirement of at least 60 non-reused stream windows and one evaluation
window per class, a two-second window retains only six eligible subjects and windows of three to
five seconds retain none. The selected rule is therefore 20 samples with stride 10.

HAPT `RawData/labels.txt` start and end positions are interpreted as one-based inclusive sample
indices. A row `(start, end)` is sliced in Python as `samples[start - 1:end]`; the parser rejects
`start < 1`, `end < start`, or `end > number_of_rows`. Basic-activity IDs map to output indices as
`1 -> 0 walking`, `6 -> 1 lying`, `2 or 3 -> 2 stairs`, `4 -> 3 sitting`, and `5 -> 4 standing`.
Transition IDs 7--12 are excluded, and no window may cross a transition or any label-interval
boundary.

Each labelled interval is resampled independently. For an interval of `L` samples at 50 Hz, source
times are `i/50`, `i = 0,...,L-1`; target times are `j/20`,
`j = 0,...,floor((L-1)20/50)`. Linear interpolation is applied separately to each accelerometer
axis. The chronological 80/20 boundary is then `floor(0.8 L_resampled)`, before windowing. Axis
normalization is fitted only on training-subject stream data.

The 50-to-20 Hz conversion uses the frozen per-interval linear-interpolation rule without a
separate anti-aliasing filter; possible aliasing above the 10 Hz Nyquist frequency is a
preprocessing limitation.

The five output activities are walking, lying, stairs (up and down merged), sitting, and standing.
Lying replaces WISDM jogging. This makes v0.4 a conceptual replication; classwise activity effects
and absolute downstream levels are not directly comparable across datasets.

## Frozen subject split

The 30 eligible IDs were shuffled once with NumPy `default_rng(20261022)`, divided into consecutive
blocks of ten, and sorted within blocks. The resulting `configs/replication_splits.yaml` is bound by
SHA-256 `1c5f876c9ac1675815ca3af4227e515c0f6d17308e93172a8cdc40752dba5097`:

- train: `4, 6, 9, 12, 13, 16, 17, 18, 22, 28`;
- validation: `1, 8, 10, 15, 19, 21, 23, 24, 25, 27`;
- test: `2, 3, 5, 7, 11, 14, 20, 26, 29, 30`.

The published UCI 70/30 partition and its derived feature matrices are not used. All recordings of
one volunteer remain in exactly one split.

## Federated geometry

Each run contains ten clients: two drift, two attack, and six normal. All ten participate in every
round. This preserves the original per-round `2/2/6` update composition and the two-client
colluding attack, but removes partial participation and changes the client pools from 16 to 10.
Consequently, this is not an exact replication of the WISDM federated process.

Each client participates in 50 rounds and consumes a six-window approximately class-balanced batch
in every round. Each batch contains one window from every one of the five output classes plus one
extra class that rotates deterministically; therefore each class supplies exactly
`50 + 50/5 = 60` distinct window objects per trajectory. A constructed window is consumed at most
once within a trajectory, but adjacent windows may share raw samples because the stride is 50% of
the window length. Source windows may be reused across independently seeded simulation replicates.

All other implemented dynamics remain fixed: 50 rounds; event onset at round 25; attacks through
round 44; three drift-labelled participations; 60-degree rotations; attack scales `0.25, 0.50,
1.00`; `inverse_direction` for training and Test-ID; and `inverse_sign` for Test-IS.

## Randomness and pairing

The replication master seed is `20261022`. Run seeds are computed by the existing `derive_seed`
function as the first four bytes, interpreted as an unsigned big-endian integer, of
`SHA-256("{master_seed}:{namespace}:{replicate}:{scale}")`. The namespaces are
`v04_hapt_training`, `v04_hapt_validation`, and `v04_hapt_test`. Test-ID and Test-IS use the same
test seed for each `(scale, replicate)` pair. The machine replicate index is exactly the integer
returned by `range(10)`, namely `0,...,9`. Each YAML attack scale is loaded as a Python `float` and
then converted by `str`, so the exact payload scale tokens are `"0.25"`, `"0.5"`, and `"1.0"`.
Within a fixed-trace condition, CatBoost and logistic regression classify the identical ordered
records. Within a closed-loop condition, all policies share the seed, initial model, role
assignment, stream permutations, rotations, and attack parameters.

## Models, selection, and estimand

The compact three-axis CNN and local-training specification remain unchanged; its adaptive global
pooling permits the shorter input. All fitted CNN weights, normalizers, attribution scalers,
logistic models, CatBoost models, and thresholds are rebuilt from HAPT. Nothing fitted on WISDM is
transferred.

The inherited model/local-training configuration, attribution configuration, and v0.3 protocol are
bound to byte hashes in `configs/replication.yaml`. Both model families are fitted on the identical
HAPT training-feature matrix using the same training-fitted robust scaler. No class weights,
resampling, evaluation set, early stopping, or test-derived information are used. On shared
unfiltered validation traces with `inverse_direction`, selection maximizes mean N/D/A macro-F1.
Exact ties are resolved by lower poisoning acceptance, lower D-to-A rejection, candidate index,
`tau_attack`, and `tau_drift`, in that order. Validation outcomes may select only among the frozen
candidate and threshold grids.

The four v0.3 server-side attribution features, logistic L2 grid, CatBoost grid, threshold grid,
fixed-FedAvg-trace arm, and closed-loop policy arm remain unchanged. The single primary estimand
remains the scale-stratified run-paired CatBoost-minus-logistic difference in fixed-trace Test-IS
N/D/A attribution macro-F1, with ten replicates at each of three attack scales.

Throughout v0.4, Test-ID means in-distribution with respect to attack family only: it uses held-out
HAPT test subjects and does not denote IID data or an overall in-distribution evaluation.

For each of the two v0.4 drift clients, the penalized detection-latency score is the zero-based
position of the first D prediction among that client's three D-labelled participations;
non-detection receives score 4. The run value is the arithmetic mean of those two client scores,
so its denominator is exactly 2, not the v0.3 denominator of 4. Because v0.4 contains six rather
than twelve oracle-D records per run, the absolute latency and D-class endpoint levels are reported
as replication-specific values and are not treated as directly comparable to v0.3.

For scale `s in {0.25, 0.50, 1.00}` and machine replicate index `r = 0,...,9`, let
`d_(s,r) = F1_(CatBoost,s,r) - F1_(logistic,s,r)` on the shared fixed FedAvg trace. With `S = 3`,
the primary estimate is `hat Delta = (1/S) sum_s bar d_s`. Its standard error is
`SE(hat Delta) = sqrt[(1/S^2) sum_s s_s^2/n_s]`, where `s_s^2` is the sample variance of the ten
paired differences at scale `s`. The Welch--Satterthwaite degrees of freedom are
`nu = [sum_s (s_s^2/n_s)]^2 / sum_s [(s_s^2/n_s)^2/(n_s-1)]`. The two-sided 95% interval is
`hat Delta +/- t_(0.975,nu) SE(hat Delta)`. Prospective confirmation requires the lower confidence
bound to exceed zero. If every within-scale variance is zero, the interval collapses to the point
estimate and `degrees_of_freedom` is serialized as `null` with status
`infinite_zero_variance`.

Prospective confirmation requires a positive primary estimate whose two-sided 95% paired interval
excludes zero. An interval that includes zero is inconclusive; a non-positive estimate is a failed
replication. The HAPT effect is reported beside v0.3 and is never mechanically pooled with it.
All intervals condition on the fixed ten HAPT test subjects and characterize simulation variation,
not population uncertainty over people.

## Test-access discipline

Before the implementation commit is frozen, only synthetic unit tests and structural parser checks
may run; no HAPT activity model, attribution model, validation trace, or test trace may be produced.
From one clean implementation commit, a single reportable pipeline rebuilds preprocessing and
training artifacts, performs frozen validation selection, and executes Test-ID and Test-IS. After
the first real-data model or validation endpoint is produced, no manual change to preprocessing,
features, model families, candidate grids, thresholds, seeds, scales, metrics, estimands, or
reporting rules is permitted. Validation outcomes may influence only the automatic selection
defined above. If a correctness defect invalidates a run, the run must be recorded as invalid, all
downstream artifacts discarded, and the correction documented before any test endpoint is
accessed.

Every reportable v0.4 artifact and the final report manifest must record the protocol-producing
commit, implementation commit, and source-tree hash; SHA-256 hashes of
`REPLICATION_PROTOCOL.md`, `configs/replication.yaml`, `configs/replication_splits.yaml`,
`provenance/hapt_feasibility.json`, the raw HAPT archive, and the processed-data identity; and
dependency versions. The protocol-producing commit is the first commit containing the exact locked
protocol and configuration bytes. The reportable pipeline must refuse a dirty or uncommitted tree.
