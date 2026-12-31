# Planning a joint release with no private calibration stage

This is a prospective, synthetic accounting exercise for B27, B29, B34, B38 and B40. It uses no training records, fitted parameters or measured scores. Earlier disclosures cannot acquire a new guarantee. The goal is to check how a future comparison might include evaluation outputs without fitting a transformation on calibration data.

## Design fixed before calculation

Keep the ten-client model, two modality encoders, fusion head, 24 full-batch steps and per-example block clipping from PROTOCOL.md. Replace data-dependent preprocessing with independently specified projections and scaling. Freeze all decision thresholds, feature extractors, labels in the vocabulary and split assignments in advance, independently of protected inputs. No private calibration phase, score-driven stopping or selection. No evaluation loss is used to train the model. Assume fixed input slots with record-level replacement, one task at a time. Membership, eligibility filtering, person-level protection and changes to multiple slots are outside the design.

Consider one five-fold partition with four fitting folds per rotation. Train uniform and adaptive models once each in every rotation. Per fitting slot, count each of its client messages at every update in the eight fits that use it. Only one client can change conditional on prior noisy releases. Each protected fitting step uses the three noise scales in PROTOCOL.md, with a shared multiplier to be calculated. Use fresh independent ideal Gaussian draws throughout. Ignore any amplification from randomness of assignment. Account for models and any postprocessing of noisy outputs. The adaptive weights may depend only on previous noisy sums. The exercise uses synthetic weight schedules to check the formula across the admissible allocation range.

Each evaluation slot contributes to two releases of noisy sufficient statistics in its held-out rotation. For sound use the count of correct predictions, with fixed denominator and replacement sensitivity one. For movies use the vector of true positives, false positives and false negatives over 23 binary labels. Use a conservative Euclidean replacement bound of 23 times the square root of two. A single label contributes a zero vector or one of three unit vectors. Compute scores only after adding independent noise to the counts. Constrain noisy totals to feasible ranges and specify a zero-denominator rule in advance. Do not publish intermediate raw counts, individual scores, calibration summaries, exact membership diagnostics, nonprivate baselines, keys, noise, timing or other data-dependent outputs. Require a trusted evaluator for the noisy counts. The training operator is outside the protection model.

Target a total rho of 0.12 per replaced slot, allocating 0.10 to training and 0.02 to evaluation across both policies. Convert once at delta 0.000001 with the same analytical expression as PROTOCOL.md. Check whether carrying over the single-fit multiplier of ten would exceed the total. Compute the constant training multiplier and evaluation count scales needed for this design. Verify all five slot roles in both task examples against an independent accountant at five Rényi orders. Reject omitted releases, duplicated releases, cross-role swaps, altered scales, unsupported allocations, private preprocessing, shared noise and disallowed diagnostics in synthetic schedules. Abort if any positive or negative control fails. Use one CPU worker, at most 60 seconds per check, before 13:40 Pacific on December 31, 2026.

This arithmetic is conditional on the complete release inventory and ideal mechanism. There is no planned retraining, scoring or amendment to the completed studies. The two tasks are distinct hypothetical examples. A person appearing in both would require a separate treatment.

## Prospective arithmetic only

[Role-by-role calculations](release-plan.csv) · [Verification code](release_check.py) · [Gaussian accounting reference](https://arxiv.org/abs/1605.02065)

Each record would affect 8 fits of 24 steps and 2 noisy count releases. Conditional on preceding noisy messages, fixed slot assignments and all other records held fixed, one step has cost bounded by 1/(2m²) using the block scaling in PROTOCOL.md. At a given history the models computed so far are fixed for the purpose of analyzing the next release. For each possible replaced slot, ignore training of a model that excluded its fold and count only evaluations that contain the slot. All other dependence must pass through earlier protected outputs. Use the worst cost over slots.

- The training allocation of 0.10 gives m = sqrt(192/0.20), about 30.984. Simply using m = 10 gives a training upper bound of 0.96 in rho units. Including the two evaluation charges would give 0.98 under that accounting rule, exceeding the design target. This is a conservative bound, not an estimate of realized loss.
- Each evaluation costs 0.01 in rho units. The standard deviation must be at least the replacement bound divided by sqrt(0.02). The resulting scales are 230 per movie count coordinate and about 7.0711 for the sound correct count. Use the unrounded formulas. The effect on utility is unknown.
- The projected total under these assumptions is 0.12 in rho units, or an epsilon upper bound of 2.696 rounded upward at delta 0.000001. This is a budget calculation for a hypothetical protocol only. It does not cover any empirical table, existing data release, or prior analysis.

The implementation enumerates all five possible slot roles for each task and checks 26 invalid schedules. The independent Gaussian accountant agreed at all five orders for all ten cases. This validates the arithmetic for the declared inventory. It cannot verify that a future implementation has no unlisted output.

~~~sh
python3 fema-checks/rebuild/release_check.py
uv run --python 3.12 --with-requirements fema-checks/accounting/requirements.txt python3 fema-checks/rebuild/release_check.py --independent
~~~
