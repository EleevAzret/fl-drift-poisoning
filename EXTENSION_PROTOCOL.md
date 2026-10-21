# Locked post-hoc protocol: CatBoost and attack-family-ID test

Status: `post_hoc_locked_before_extension_test`
Locked: 2026-10-21
Target artifact root: `artifacts/v0.3/`

This protocol is an exploratory extension of version 0.2.0. It was designed after the original
`inverse_sign` results had been inspected. Test subjects remain excluded from feature scaling,
model fitting, hyperparameter selection, and threshold selection, but neither extension test is
described as a prospectively untouched confirmatory test.

## Immutable inputs

`configs/extension.yaml` binds the extension to SHA-256 hashes of the published v0.2.0 training
matrix, logistic-regression candidates, selected logistic bundle, test result, and processed-data
manifest. No command in the extension writes to an existing v0.2.0 path. All reportable v0.3
artifacts must be produced from one clean Git commit and record the commit, source-tree hash,
configuration hashes, processed-data identity, dependency versions, and upstream hashes.

The v0.2.0 artifacts predate the current provenance fields and contain neither a Git commit nor a
processed-data identity. Therefore the extension treats their configured byte hashes as immutable
legacy inputs, binds all new artifacts to the current processed manifest, and reruns the frozen
v0.2.0 logistic Test-IS policy as a numerical regression control. Existing metrics must match to
absolute tolerance `1e-12`; the only permitted schema alias is
`detection_delay_participations` -> `penalized_detection_latency_score`.

## Models and fitting

Both model families use the identical frozen 15,000-row training matrix and training-fitted robust
scaler. The feature order is:

1. robust-scaled `log(1 + ||u||_2 / epsilon_n)`;
2. robust-scaled cosine disagreement with the current round coordinate median;
3. robust-scaled median temporal cosine disagreement;
4. the temporal-history availability indicator.

The logistic candidates retain the v0.2.0 L2 grid. CatBoost 1.2.10 uses unweighted numerical
features with `loss_function=MultiClass`, `iterations=300`, `learning_rate=0.05`,
`depth in {3,5}`, `l2_leaf_reg in {3,10}`, `random_seed=20261021`, `task_type=CPU`,
`thread_count=1`, `allow_writing_files=False`, `use_best_model=False`, no evaluation set, and no
early stopping. No class weights or resampling are used. The fitted probability columns must be
`[N,D,A] = [0,1,2]`. Every candidate records the requested parameters, CatBoost's effective
`get_all_params()` values, class order, training-matrix hash, and serialized-model hash.

## Shared fixed-trace selection and evaluation

Unfiltered FedAvg trajectories are generated once for validation and, after the protocol-producing
commit is frozen, once for each test condition. Both models classify the identical ordered feature
records and oracle labels. This is the primary arm for comparing decision-boundary capacity because
neither classifier can change the trajectory it receives.

For each model family, the candidate and `tau_attack, tau_drift` are selected only on the shared
validation traces with `inverse_direction`. The criterion is maximum mean N/D/A macro-F1, followed
by minimum poisoning acceptance, minimum D-to-A rejection, candidate index, `tau_attack`, and
`tau_drift`. Test outputs never participate in selection.

The common decision rule predicts A when `p_A >= tau_attack`; otherwise it predicts D when
`p_D >= tau_drift`; otherwise it predicts N.

## Closed-loop policy evaluation

The same selected bundles are also deployed separately as online filters. Within a condition,
logistic regression, CatBoost, FedAvg, and coordinate median share the attack scale, replicate,
seed, initial model, role assignment, participation schedule, stream order, and rotations.
Different filter decisions change later global states, updates, features, and attack vectors.
Consequently this arm compares complete filtering policies, not classifiers on identical records.

## Test conditions

- `test_inverse_direction`: frozen test subjects with the training attack family. This is
  attack-family-ID only; it does not mean the subjects are IID or in distribution.
- `test_inverse_sign`: the same subjects with the held-out attack family.

The regimes use the same run seeds. Their attack generators and scale geometry differ, so equal
numeric scale values are not matched strengths. Cross-regime comparisons are descriptive only.
Validation-to-Test-ID differences also include validation selection optimism and subject shift.

## Estimands and metrics

The single primary estimand is the run-paired CatBoost-minus-logistic difference in fixed-trace
Test-IS attribution macro-F1. For scale `s` and replicate `r`,
`Delta_(s,r) = F1_(CatBoost,s,r) - F1_(logistic,s,r)`.

Secondary endpoints are Test-ID differences, classwise F1, the row-normalized confusion matrix,
poisoning acceptance, D-to-A rejection, the penalized detection-latency score, empty-round
fraction, closed-loop post-drift activity macro-F1, and paired policy differences relative to
FedAvg and coordinate median.

For `c in {N,D,A}`, `F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c)`; zero is assigned when the
denominator is zero, and macro-F1 is the unweighted mean of the three classwise scores. A
row-normalized confusion entry is the number of oracle-class `i` updates predicted as `j`, divided
by the number of oracle-class `i` updates in that run. Poisoning acceptance is the fraction of
oracle-A updates not predicted A. D-to-A rejection is the fraction of oracle-D updates predicted A.
The empty-round fraction is the number of rounds admitting no update divided by 50.

For each drift client, the penalized detection-latency score is the zero-based position of the
first D prediction among its three D-labelled participations. Non-detection receives score 4; the
run value is the mean over four drift clients. It is not an ordinary mean detection delay.

Per-scale paired means and two-sided 95% Student-t intervals use ten run-level differences. The
overall paired estimate gives equal weight to the three prespecified scales. Its standard error is
computed from within-scale paired-difference variances and uses a Welch-Satterthwaite degrees-of-
freedom approximation. Secondary intervals are descriptive. All intervals characterize simulation
variation for the fixed subjects, not population uncertainty over people.

## Test-access discipline

Unit tests use synthetic data. Smoke runs use validation subjects and write only below
`artifacts/smoke/v0.3/`. A full extension run refuses a dirty or uncommitted tree. After the code,
configuration, tests, training artifact, and validation selection are frozen in one clean commit,
one command generates both reportable test conditions and both analysis arms. No feature, model,
threshold, metric, or reporting rule may be changed in response to those results.

## Execution order

```text
python scripts/train_catboost.py
python scripts/select_extension_parameters.py
python scripts/run_extension_tests.py
python scripts/generate_extension_report_tables.py
```

CatBoost is described using its original peer-reviewed publication: Prokhorenkova L., Gusev G.,
Vorobev A., Dorogush A.V., Gulin A. “CatBoost: unbiased boosting with categorical features.”
NeurIPS 2018. Official proceedings page:
https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html
