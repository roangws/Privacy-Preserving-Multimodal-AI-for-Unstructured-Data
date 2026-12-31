# New matched privacy and utility comparison

This prospective plan addresses B27, B29, B31, B33–35, B38, B40 and B41. Earlier performance and class-frequency summaries are already known. This is a new experiment on existing internal training cohorts. It cannot recover earlier runs or support a confirmatory test on unseen data. Use all conditions regardless of outcome.

## Hypotheses and outcomes

Expect a central utility advantage over private training and little difference between adaptive and uniform allocation under the same analytical upper bound. More noise may reduce utility. Expect weaker separation between fitting and evaluation losses after perturbation. Measure these questions separately. The primary comparison is adaptive versus uniform with multiplier 10. Also report the paired difference to centralized, sample spread over initializations for movies and over fold means for sound, and both signed directions. Include a second multiplier of 4 as a prespecified sensitivity analysis. No model selection on evaluation data.

Use the new compact architecture with two 48-input encoders, two tokens each, bidirectional attention and a linear head. Retain full-batch Adam, 24 steps at 0.02. No early stopping. Use the following nine arms in order.

1. Centralized with no clipping or noise.
2. Per-example block clipping without noise, ten clients.
3. Centralized perturbed gradients with equal shares and multiplier 10. One noise vector per update.
4. Ten clients with adaptive shares and multiplier 10, clear addition.
5. Ten clients with uniform shares and multiplier 10, encrypted addition.
6. Ten clients with fixed 60/40 shares and multiplier 10, encrypted addition.
7. Ten clients with adaptive shares and multiplier 10, encrypted addition.
8. Ten clients with uniform shares and multiplier 4, encrypted addition.
9. Ten clients with adaptive shares and multiplier 4, encrypted addition.

Use identical starting parameters and partitions within each comparison. Draw fresh independent Gaussian noise for every coordinate, client, step and fit using operating-system entropy. Do not retain noise or its seeds. The clear and encrypted fits use independent draws. Check each encrypted sum directly against the corresponding clear sum before updating. The between-fit difference alone cannot isolate encryption.

## Inputs, estimands and diagnostic

Use only the exact training selections in ../real/RESERVED.md and ../sound/PLAN.md. Freeze eligibility, grouping, labels in the calibration and evaluation sets, class vocabulary, order and assignments as external design information before the conditional privacy comparison. Never open an official test file. Fit the 48-dimensional centered and standardized projection on a disjoint calibration set using the original projection procedure with seed 91500 plus zero-based split index. Calibration and evaluation are outside the protected set. This changes preprocessing from the earlier comparisons.

- Movies use the first 11,000 movies for fitting, next 2,000 for calibration and last 2,519 for evaluation. Select the largest calibration micro-F1 maximizing threshold on 0.10 to 0.50 in steps of 0.05. Five paired initializations 92001 through 92005. Report evaluation micro-F1 and macro-F1 in points.
- Sound uses all five source rotations in the existing fold order. For evaluation fold f hold out (f+1) modulo five for calibration, using three remaining folds for fitting. Use three initializations 93001 through 93003 per fold. Report top-one accuracy and macro recall in percentage points. Average initializations and then weight folds equally.
- Shuffle the fitting slots using seed 91000 plus zero-based split. Divide into ten near-equal fixed clients. Average over records. Complete all fitting and calibration for each worker before evaluation. No second pass for improved scores.
- Score a loss-based membership diagnostic with each trained model on the same fitting and evaluation sets per split. Compute the probability that a random fitting record has lower classification loss than a random evaluation record, with half credit for ties. Use binary cross-entropy averaged across genres or categorical cross-entropy. Chance reference 50%. Publish only aggregate counts and AUC. This measures one observer with label access. It is sensitive to distribution shift and is neither a reconstruction test nor a guarantee. These diagnostic outputs use training data and lie outside the single-fit bound.

## Single-fit mechanism and analytical bound

Protect replacement of one fixed fitting slot, features and labels together. Hold all other slots, client assignments, encoders upstream of the supplied features, calibration and evaluation data fixed. This is conditional record-level privacy. Selection, repeated people and full clients are outside this definition.

At each step clip the per-example weight-and-bias gradient of each of the two encoders and the head separately to Euclidean norm C = 0.25. Each client sums these clipped vectors. Conditional on previous noisy outputs, replacing one row can affect only its assigned client and changes each block sum by at most 2C. In each block add independent zero-mean Gaussian noise with standard deviation 2C m sqrt(1.5/w) to each client sum, where w is the first share, its complement, or 0.5 for the head. Divide by the total fitting count and aggregate using the usual CKKS addition path or clear summation. The centralized perturbed control instead adds one such noise vector to the pooled sum. For adaptive arms start with equal shares. The next first share is 0.5 + 0.15 (a-b)/(a+b+1e-12), with a and b the norms of the two previously released noisy aggregate encoder blocks.

For the ideal Gaussian mechanism, the squared sensitivity after whitening is at most the sum over blocks of (2C/sigma)^2 = 1/m^2. There is no subsampling amplification. Only one client can change per step, so this covers even the tuple of perturbed client messages. The Gaussian mechanism and adaptive composition give rho = 24/(2m^2) under zero-concentrated differential privacy. At delta = 0.000001 use epsilon = rho + 2 sqrt(rho log(1/delta)). See [Bun and Steinke, 2016](https://arxiv.org/abs/1605.02065), Propositions 1.3 and 1.6, Lemmas 2.3 and 2.5. Check the three individual block scales against every actual step and verify the composition independently.

The bound applies to one idealized fit and its postprocessing, including threshold choice on fixed calibration data. It does not cover multiple releases together, private cohort formation, auxiliary traces or timing, the simulator with raw access, finite-precision sampling, unperturbed controls or the reported membership comparisons. Matched bounds do not imply identical realized privacy loss. This program is for numerical study, without a production security claim.

## Limits and verification

Use at most five concurrent single-threaded CPU workers and one public-context addition process each. Stop individual jobs after 240 seconds or at 13:40 Pacific, December 31, 2026, whichever is earlier. Require AC power, normal memory pressure, no thermal warning and at least 4 GiB free disk. Abort on split overlap, incomplete event history, nonfinite values, mismatched per-example gradient reference, inconsistent bounds or a maximum encrypted addition error of 0.00001 or more. Check loss ranks against enumerated pairs on tied artificial values. Retain failures with their causes. A corrected implementation may restart before scoring. No personal or item-level material, secret keys, noise values or parameter files may be published.
