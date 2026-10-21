# v0.4 prospective replication: second-dataset selection

Status: `ku_har_rejected_hapt_protocol_locked_before_implementation`
Decision date: 2026-10-22
Scope: dataset selection only; no v0.4 model, split, or test result has been inspected.

## Resolution on 2026-10-22

The official KU-HAR v5 archive was acquired and audited without training a model or calculating an
experimental endpoint. The outer archive SHA-256 is
`5ac3b2065845ce72fabcc9d71c280b10aacc5b037aa9033dcc3200636d25b387`; the trimmed time-domain
archive SHA-256 is `9fe5d0052f2f1d6711afac42ee4badd968116afa8ba4b8ba591f4fdd771c2ec2`.
Only 18 identifiers contain all six target source folders, and no identifier contains exactly five.
KU-HAR therefore fails the prespecified requirement of at least 48 participants covering all five
mapped classes and is rejected for v0.4. The strict audit is saved in
`provenance/ku_har_v5_feasibility.json`.

MobiAct v2 is the preferred scientific fallback but requires a signed external data-use agreement.
Because that agreement cannot be accepted on the researcher's behalf, the executable fallback is
UCI HAPT. Its mechanical audit found all 30 subjects eligible at the prespecified longest feasible
window of one second. The HAPT archive and audit are bound in `configs/replication.yaml`; the draft
prospective protocol is `REPLICATION_PROTOCOL.md`. No v0.4 model has been trained.

## Decision

KU-HAR version 5 was the candidate dataset for the prospective v0.4 replication,
subject to the raw-archive feasibility gates below. KU-HAR is the strongest available compromise:
it has smartphone time-domain acceleration, enough participants to preserve the current 16/16/16
client pools, a label mapping close to WISDM, open access, and an explicit CC BY 4.0 dataset
licence. The recommendation is not yet a locked experimental protocol because the published
landing page does not expose the exact participant-ID set or per-participant class coverage.

Exact references:

- Sikder, N. and Nahid, A.-A. (2021). “KU-HAR: An open dataset for heterogeneous human
  activity recognition.” *Pattern Recognition Letters*, 146, 46–54.
  [https://doi.org/10.1016/j.patrec.2021.02.024](https://doi.org/10.1016/j.patrec.2021.02.024)
- Nahid, A.-A., Sikder, N., and Rafi, I. (2021). *KU-HAR: An Open Dataset for Human Activity
  Recognition*, version 5, Mendeley Data.
  [https://doi.org/10.17632/45f952y38r.5](https://doi.org/10.17632/45f952y38r.5)
- The authors' processing code and dataset description are also public in the
  [official KU-HAR repository](https://github.com/Niloy333/KU-HAR).

## Candidate comparison

The table uses only the dataset authors' repositories, institutional dataset pages, and original
publisher pages. “Raw” means that time-domain three-axis samples remain available rather than only
hand-engineered features; it does not imply that the sensor vendor performed no on-device
processing.

| Dataset | Subjects and identifiers | Accelerometer, labels, sampling | Subject-disjoint split | Access and licence | Fit to the current pipeline and shift from WISDM |
|---|---|---|---|---|---|
| **KU-HAR v5** | 90 participants. The paper states that every participant received a unique ID and that the collection software stored participant ID, class ID, and sample number with each acquisition. The public landing page does not state the exact alias range; it must be recovered and verified from the archive, not guessed. | Smartphone tri-axial accelerometer and gyroscope; 18 labels. The release contains 1,945 separate timestamped acquisitions and an author-trimmed/interpolated 100-Hz time-domain variant. The target labels are `Stand`, `Sit`, `Walk`, `Run`, `Stair-up`, and `Stair-down`. Sources: [paper](https://doi.org/10.1016/j.patrec.2021.02.024), [dataset](https://doi.org/10.17632/45f952y38r.5), [author repository](https://github.com/Niloy333/KU-HAR). | **Potentially 16/16/16**, provided at least 48 participants pass the prespecified class-coverage and window-count audit. The paper reports only 53 stair-up and 57 stair-down acquisitions, so eligibility cannot be inferred from the headline count of 90. | Public download; Mendeley records **CC BY 4.0**. | Same three input axes and waist-mounted smartphone setting; five phone models add useful device heterogeneity. The CNN accepts variable time length because it ends in adaptive pooling, but the short approximately 7-s `Run` recordings make the WISDM 5-s-window/80:20 rule infeasible. A dataset-specific window duration must therefore be frozen before testing. **Medium shift**. |
| **AICOS-HAR v1** | 106 participants and 5,231 labeled acquisitions; participant/acquisition aliases are in the archive metadata but are not enumerated on the landing page. | Accelerometer, gyroscope, magnetometer, and barometer from 87 smartphones and 17 wearables; 101.4 h; walking, standing, sitting, running, lying, stairs, ramps, and lifts. No single rate or placement describes the whole collection. Sources: [Zenodo record](https://doi.org/10.5281/zenodo.19452049), [Scientific Data descriptor](https://doi.org/10.1038/s41597-026-08470-y). | **16/16/16 is numerically possible**. Every acquisition, device, and body position belonging to one person must remain in one split. | Zenodo marks the dataset open, but its record currently leaves the dataset licence field blank. The article's licence is not automatically a data licence. Reuse terms would need written resolution before protocol lock. | Scale is excellent, but device type, position, and sampling regime all change together. Selecting a smartphone/position subset after inspecting outcomes would be unacceptable. **High shift and unresolved licence risk**. |
| **MobiAct v2** | 66 subjects; the official page says every trial file header records the subject and activity codes, but it does not publish the complete alias list outside the archive. | Smartphone raw tri-axial acceleration and gyroscope plus orientation, recorded at Android `SENSOR_DELAY_FASTEST`; 12 ADLs and 4 falls. Relevant labels include walking, jogging, standing, sitting, stairs up, and stairs down. Source: [official HMU dataset page](https://bmi.hmu.gr/the-mobifall-and-mobiact-datasets-2/). | **16/16/16 is numerically possible**, but class coverage varies by participant and needs an archive audit. All trials from one subject must remain together. | Available only on request for non-commercial research/education after signing a database-use agreement. Primary publications: [dataset paper](https://doi.org/10.5220/0005792401430151) and [extended description](https://doi.org/10.1007/978-3-319-62704-5_7). | The activity ontology is close to WISDM, but the phone is in a freely chosen trouser pocket with random orientation and the sampling rate is not fixed. The access agreement weakens independent reproduction. **Medium-to-high shift**. |
| **UCI HAPT / SBHAR** | Exactly 30 subjects, user IDs **1–30** in the raw filenames and label table. | Waist-mounted smartphone raw tri-axial acceleration and gyroscope at 50 Hz; six basic activities (`walking`, `walking upstairs`, `walking downstairs`, `sitting`, `standing`, `lying`) plus six transitions. Source: [official UCI record](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions). | Only **10/10/10** if every subject is retained. The repository's original 70/30 split must not be reused for this three-way protocol; split raw `expXX_userYY` records by user before windowing. | Direct public download, **CC BY 4.0**, dataset DOI [10.24432/C54G7M](https://doi.org/10.24432/C54G7M). Associated paper: [10.1016/j.neucom.2015.07.085](https://doi.org/10.1016/j.neucom.2015.07.085). | Sensor placement and labels are very close, and the raw format is well documented. However, reducing from 16 to 10 clients forces changes to role counts, participation, and interval interpretation, so this would no longer isolate a dataset replication. **Low data shift but high federated-design shift**. |
| **MotionSense** | 24 subjects, exact codes **1–24**. | iPhone 6s in the front pocket; separate raw accelerometer `x,y,z` files and device-motion signals at 50 Hz; six activities: downstairs, upstairs, walking, jogging, sitting, standing. Source: [official author repository](https://github.com/mmalekzadeh/motion-sense). | Only **8/8/8**. All trials from one code must stay in one split. | Public author repository under the MIT licence. Primary citation: Malekzadeh et al., “Mobile Sensor Data Anonymization,” IoTDI 2019, [10.1145/3302505.3310068](https://doi.org/10.1145/3302505.3310068). | It has the closest label match to WISDM and long repeated trials, but eight clients per pool would require a major redesign of the current 4 attack / 4 drift / 8 normal client geometry. **Low data shift but very high federated-design shift**. |

## Mandatory feasibility audit before protocol lock

The audit may inspect only source structure, identifiers, labels, timestamps, device metadata, and
window counts. It must not train the CNN or either attribution model and must not inspect any v0.4
validation or test endpoint.

1. Obtain exactly KU-HAR version 5 and record the byte hashes of the downloaded archives.
2. Use the individual time-domain acquisition files. Do **not** use the 20,750-row
   `Time_domain_subsamples` matrix: its documented columns contain class, length, and serial number
   but no explicit participant ID, so a subject-disjoint split cannot be proven from that table.
3. Prove the filename parser by producing a manifest with
   `participant_id × activity × recording_id × device_model × duration × sample_count`. Reject
   duplicate aliases, ambiguous names, non-monotonic timestamps, non-finite axes, and conflicting
   participant mappings.
4. Evaluate the fixed WISDM-compatible label map, without looking at model performance:

   | KU-HAR source | v0.4 label | Qualification |
   |---|---|---|
   | `Stand` (0) | standing | direct |
   | `Sit` (1) | sitting | direct |
   | `Walk` (11) | walking | direct |
   | `Run` (14) | jogging | proxy; KU-HAR describes high-speed 20-m running, not WISDM jogging |
   | `Stair-up` (15), `Stair-down` (16) | stairs | prespecified merge before any split |

5. Define eligibility only from source integrity and resource sufficiency. An eligible participant
   must contain every mapped class and enough non-reused stream windows for the worst-case
   deterministic participation schedule, plus at least one evaluation window per class. Publish
   the required count and observed count for every participant.
6. Confirm that at least 48 participants are eligible. Only then freeze 16 training, 16 validation,
   and 16 test IDs using a documented deterministic rule. The exact IDs, RNG algorithm and seed,
   and any device-model stratification must appear in the locked protocol before training. All
   recordings from a participant belong to exactly one split.
7. Freeze a short-record-safe window rule before training. The existing 20-Hz, 100-sample window is
   five seconds long; applying an 80/20 chronological split to a typical seven-second KU-HAR run
   cannot yield an evaluation window. A defensible starting proposal is 20-Hz resampling with a
   one-second window, chronological splitting before windowing, and a stride selected solely from
   the no-reuse resource audit. This is a proposal, not a locked value.
8. Fit axis normalization on training-subject stream windows only. No validation/test sample may
   influence eligibility beyond the same mechanical minimum-count rule, normalization, model
   fitting, threshold selection, or parameter choice.

If fewer than 48 participants pass the audit, or if participant identities cannot be proven from
the release, KU-HAR fails the gate. The response must be a new documented dataset decision—not a
silent reduction of the client pools, label substitution, window reuse, or inspection-driven
exclusion.

## Minimum v0.4 protocol mapping after a successful audit

- Keep the compact three-axis CNN, five output classes, 16 clients per run, role counts, attack
  families, attack scales, rounds, paired seeds, attribution features, logistic candidates,
  CatBoost candidates, validation-only selection, thresholds, and reporting code unchanged unless
  the feasibility audit demonstrates a mechanical impossibility. Any necessary change must be
  locked and justified before a reportable run.
- Rebuild normalization, the clean initial model, attribution training matrix, validation traces,
  and test traces from KU-HAR only. Do not transfer fitted WISDM weights, scalers, or thresholds.
- Retain the v0.3 primary estimand: the run-paired CatBoost-minus-logistic difference in fixed-trace
  Test-IS N/D/A attribution macro-F1, with equal weight across the three fixed attack scales and ten
  replicates per scale.
- Define prospective confirmation as a positive primary estimate whose two-sided 95% paired
  interval excludes zero. A positive point estimate with an interval crossing zero is inconclusive;
  a non-positive estimate is a failed replication. The KU-HAR effect size must be reported beside,
  not pooled mechanically with, the WISDM effect because the sensor hardware and window duration
  differ.
- Preserve the same interpretation boundary: a CatBoost advantage supports a model-capacity
  limitation for the fixed attribution features. It does not by itself prove that the underlying
  boundary is nonlinear or that downstream attack defense improved.

## Original selection conclusion (superseded by the audit)

KU-HAR was preferred because it was the only mature, clearly licensed candidate in this comparison
that can plausibly preserve both a smartphone three-axis input and the existing 16/16/16 federated
geometry. The archive-level audit did not prove at least 48 coverage-qualified participants, so
this conditional selection is now superseded by the resolution above.
