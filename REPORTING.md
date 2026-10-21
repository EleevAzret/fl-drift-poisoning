# Reporting plan for the limitations and transfer study

For the v0.3 CatBoost/Test-ID extension, use
`python scripts/generate_extension_report_tables.py`. The primary result is read from
`artifacts/v0.3/report/report_summary.json` and is the equal-scale-weighted paired CatBoost-minus-
logistic macro-F1 difference in the fixed-trace `test_inverse_sign` arm. Closed-loop tables must be
described as policy comparisons. Test-ID means attack-family-ID only, and cross-family scale
comparisons remain descriptive.

Run `python scripts/generate_report_tables.py` after the frozen validation and test artifacts are
available. The command atomically regenerates `artifacts/report/`; figures should be constructed
from those tables rather than from manually copied values.

## Recommended manuscript tables

### Table 2. Selected attribution parameters and within-family validation performance

Use the `scale=all` rows from `validation_selected_metrics.csv` and the selected parameters in
`report_summary.json`. Report lambda, both thresholds, N/D/A macro-F1, poisoning acceptance,
drift-to-attack rejection, the penalized detection-latency score, abstention, and the number of
runs. State that validation used `inverse_direction` and separate validation subjects. Do not
describe the score as an ordinary mean detection delay.

### Table 3. Held-out cross-family attribution by attack scale

Use the `attribution_filter`, `test_inverse_sign` rows in `test_metrics.csv`, separated by scales
0.25, 0.50, and 1.00. Report means and 95% Student-t intervals for attribution macro-F1,
poisoning acceptance, drift-to-attack rejection, and the penalized detection-latency score. Refer
to `inverse_sign` in prose as the colluding mean sign-perturbation used by the implementation. Do
not hide the high poisoning-acceptance values at the two lower scales.

### Table 4. Downstream post-drift activity performance

Use `test_metrics.csv` for the marginal post-drift activity macro-F1 of the attribution filter,
FedAvg, and coordinate median. Use `paired_activity_differences.csv` for comparisons. The paired
difference is the defensible comparison because all policies share seed, scale, role assignment,
participation schedule, and model initialization within a run.

## Recommended figures

### Figure 2. Closed-loop experimental and evaluation protocol

Show four stages: subject-disjoint split, unfiltered `inverse_direction` training, restarted
closed-loop validation and parameter selection, and one untouched `inverse_sign` test. Mark the
point after which parameters are frozen. Recommended manuscript size: approximately 150 x 55 mm.

### Figure 3. Attribution transfer from the known to the held-out attack setting

Create two aligned panels from `cross_family_transfer.csv`:

- panel (a): N/D/A macro-F1, where higher is better;
- panel (b): poisoning acceptance, where lower is better.

The horizontal axis shows the family-specific attack parameter (0.25, 0.50, 1.00). Draw separate
point-and-interval series for
validation with `inverse_direction` and test with `inverse_sign`; use 95% intervals, not bars.
State in the caption that validation and test also use disjoint subjects, so the difference is a
held-out cross-family-and-subject result rather than a causal family-only effect. Recommended
manuscript size: approximately 150 x 70 mm.

### Figure 4. Paired downstream effect of attribution filtering

Create a forest plot from `paired_activity_differences.csv`. The horizontal axis is the paired
difference in post-drift activity macro-F1, `filter minus baseline`, with a vertical reference at
zero. Show FedAvg and coordinate median overall and, if space permits, at each attack scale.
Negative values favour the baseline. Recommended manuscript size: approximately 130 x 65 mm.

## Optional diagnostic figure

`validation_grid.csv` can support a heatmap of validation macro-F1 across `tau_attack` and
`tau_drift` for the selected lambda. This is useful for supplementary material but is not required
in the 10--15-page core article.

## Interpretation rules

- Describe the model as a diagnostic attribution probe, not a robust defense.
- Present the validation-to-test degradation as limited held-out transfer.
- State that equal numerical scales have different family-specific definitions and are not
  geometry-matched attack strengths.
- Do not attribute the full degradation solely to attack-family change because subjects also
  change between validation and test.
- Do not infer a paired policy difference from overlap or non-overlap of marginal confidence
  intervals; use `paired_activity_differences.csv`.
- Report the negative result: filtering did not improve downstream performance over FedAvg or
  coordinate median under the frozen held-out protocol.
