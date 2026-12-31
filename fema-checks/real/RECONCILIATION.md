# Independent reconciliation of the compact study

## Scope

This is a post hoc reporting audit for B31, B34, B35, B40, B41 and B42. The hypothesis is that the four aggregate result files support the stated model counts, decision totals, paired micro-F1 differences, timing ratios and traffic claims. Distinguish fields recorded directly from quantities inferred from the training loop. Do not count synthetic controls, label rows or bootstrap samples as fits. Do not infer an original three-task performance or privacy claim.

Use the public small, large, replay and fresh CSVs, replay genre counts, protocols and archived summaries. Use Python 3.12 with the standard library only, independent of the existing report and audit functions. No arrays, model code execution, network, training or individual predictions. Limit each audit invocation to 30 seconds on one local CPU. Finish by 13:40 Pacific on 31 December 2026.

## Checks fixed before recalculation

1. Independently enumerate each grid. Require all planned fold, arm and initialization combinations exactly once, plausible binary confusion counts and exact matches, consistent positive label counts within an evaluation split and consistent support between the large study and its replay. For the replay sum all 23 genre columns and recompute macro-F1 separately. Never infer unavailable per-label results for other runs.
2. Compute micro-F1 as an exact rational from counts. Recompute paired gaps from unrounded values, average within folds then across folds, distinguish variation across folds from variation across seeds, and check the archived summaries to their displayed precision. Keep the reserved comparison and earlier rotations separate. Check fixed, uniform and matched clear comparisons against adaptive. Verify all available disagreement totals against necessary count constraints.
3. Sum recorded encrypted steps by fit. Separately derive any missing count from the declared 24-step schedule and the corresponding arm definitions. For the initial samples recompute the median of matched encrypted-to-clear duration ratios, the ratio of duration medians and the median per-fit average bytes per step in each direction. Do not extrapolate timings or traffic to other runs. Flag any discrepancy in the published wording.
4. Try deliberately incomplete, duplicated, impossible and mismatched records. Stop if a corrupted fixture passes, a saved quantity disagrees or a resource guard fails. Retain any discrepancies and distinguish verifier defects from reporting errors. Publish aggregate results and verification code only.

## Audit results

[Four-row reconciliation](reconciliation.csv) · [Independent Python code](reconcile.py)

The four grids contain 725 fit records, including 175 replays. Of these, 455 use encrypted addition. The total of 10,920 encrypted steps combines **9,120 steps in exported fit counters** with **1,800 inferred from the replay schedule**. No per-step event log is available for these real-feature studies. These totals describe computational work. They do not count independent observations or privacy releases.

| File | Fit rows | Encrypted fits | Steps from counters | Steps from schedule |
|---|---:|---:|---:|---:|
| [Small](small.csv) | 70 | 50 | 1,200 | 0 |
| [Large](large.csv) | 200 | 150 | 3,600 | 0 |
| [Replay](replay.csv) | 175 | 75 | 0 | 1,800 |
| [Reserved](fresh.csv) | 280 | 180 | 4,320 | 0 |

The [replay driver](attribution.py) retains the worst sum error per fit but omits the encrypted step field. Its uniform, fixed and adaptive arms span five seeds and five folds. The shared [training loop](study.py) runs 24 updates per completed fit. That gives 3 × 5 × 5 × 24 = 1,800 inferred steps. For the other three grids the loop writes the planned encrypted step count upon successful completion. These fields agree with the schedules. They are not independently timestamped measurements of each operation.

## Score reconstruction

All 725 micro-F1 values agreed with rational arithmetic on aggregate counts. The replay uses [4,025 genre records](genres.csv) to reconstruct both micro-F1 and macro-F1. For the other grids, the exact-match counts satisfied the necessary bounds on the number of wrong binary decisions. Their stored macro-F1 values cannot be independently reconstructed from the pooled counts alone. The saved adaptive-versus-clear disagreement counts were consistent with the confusion counts in all 55 pairs with that field. Counts alone cannot identify which decisions changed.

| Sample | Adaptive minus centralized | Adaptive minus uniform | Adaptive minus fixed | Paired SD for centralized contrast |
|---|---:|---:|---:|---:|
| Small | −3.303925 | +0.171043 | −0.274335 | 0.469053 across folds |
| Large | −4.825318 | +0.002124 | −0.186376 | 0.258974 across folds |
| Replay | −4.826177 | +0.001236 | −0.187235 | 0.258079 across folds |
| Reserved | −4.977415 | −0.005930 | −0.132311 | 0.669543 across seeds |

All gaps are micro-F1 points, calculated before rounding. The replay uses the same movies as the large study. The reserved comparison uses earlier samples for fitting and validation. The table must not be averaged as four independent studies.

## Time and traffic

The median of the 25 large-sample paired encrypted-to-clear adaptive fit time ratios was 5.8885. Dividing the two separate duration medians gives 5.8646. The corresponding small-sample results were 10.2187 and 10.1293 from 10 pairs. The reported paired ratios of 5.89 and 10.22 agree with the first calculation. Training time excludes feature preparation, key setup, validation and real network latency. Worker concurrency differed between the samples.

The large-sample median adaptive upload was 3,313,916 bytes across ten clients and the reply was 331,403 bytes for a single recipient, rounded to the nearest byte. These are medians of per-fit averages over 24 steps. The fit totals cannot establish individual message sizes or a peak. Blank fields in the reconciliation denote measurements unavailable for that grid. Counts from other grids were never substituted.

Run `python3 reconcile.py` from this folder with Python 3.12. It reads only aggregate CSVs, checks fit and genre grids, compares scores and contrasts with the published reports, rejects 14 altered inputs and reproduces the four-row summary. The audit verifies internal consistency. It cannot authenticate the past execution or validate the original full-scale system.
