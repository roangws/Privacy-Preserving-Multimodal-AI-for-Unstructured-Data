# Independent reconciliation of the compact study

## Scope

This is a post hoc reporting audit for B31, B34, B35, B40, B41 and B42. The hypothesis is that the four aggregate result files support the stated model counts, decision totals, paired micro-F1 differences, timing ratios and traffic claims. Distinguish fields recorded directly from quantities inferred from the training loop. Do not count synthetic controls, label rows or bootstrap samples as fits. Do not infer an original three-task performance or privacy claim.

Use the public small, large, replay and fresh CSVs, replay genre counts, protocols and archived summaries. Use Python 3.12 with the standard library only, independent of the existing report and audit functions. No arrays, model code execution, network, training or individual predictions. Limit each audit invocation to 30 seconds on one local CPU. Finish by 13:40 Pacific on 31 December 2026.

## Checks fixed before recalculation

1. Independently enumerate each grid. Require all planned fold, arm and initialization combinations exactly once, plausible binary confusion counts and exact matches, consistent positive label counts within an evaluation split and consistent support between the large study and its replay. For the replay sum all 23 genre columns and recompute macro-F1 separately. Never infer unavailable per-label results for other runs.
2. Compute micro-F1 as an exact rational from counts. Recompute paired gaps from unrounded values, average within folds then across folds, distinguish variation across folds from variation across seeds, and check the archived summaries to their displayed precision. Keep the reserved comparison and earlier rotations separate. Check fixed, uniform and matched clear comparisons against adaptive. Verify all available disagreement totals against necessary count constraints.
3. Sum recorded encrypted steps by fit. Separately derive any missing count from the declared 24-step schedule and the corresponding arm definitions. For the initial samples recompute the median of matched encrypted-to-clear duration ratios, the ratio of duration medians and the median per-fit average bytes per step in each direction. Do not extrapolate timings or traffic to other runs. Flag any discrepancy in the published wording.
4. Try deliberately incomplete, duplicated, impossible and mismatched records. Stop if a corrupted fixture passes, a saved quantity disagrees or a resource guard fails. Retain any discrepancies and distinguish verifier defects from reporting errors. Publish aggregate results and verification code only.
