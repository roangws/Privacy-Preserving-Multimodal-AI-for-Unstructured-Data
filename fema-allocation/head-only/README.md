# FEMA with only the final layer trained

The joint head classified **12 of 548 sources correctly (2.19%)** without calibration. The earlier adaptive model averaged 7.4 correct (1.35%) over 20 starts on the same training split. The difference was +0.84 percentage points. A predictor that always chose the most frequent calibration label got 9 right (1.64%).

This met the [planned descriptive criterion](PLAN.md), but one draw cannot establish an improvement. The earlier adaptive fits ranged from 3 to 17 correct. The new head predicted just four distinct classes for 202 represented in the test set. Its accuracy therefore gives little evidence of useful coverage.

## Observations from one encrypted update

| Readout | Correct out of 548 | Accuracy | Distinct predicted classes |
|---|---:|---:|---:|
| Joint audio and video, primary | 12 | 2.19% | 4 |
| Audio coordinates only | 11 | 2.01% | 4 |
| Video coordinates only | 9 | 1.64% | 6 |
| Fixed 32-coordinate projection | 4 | 0.73% | 40 |

These four readouts use a single noisy weight matrix. They share the same noise draw. The two single-stream scores are descriptive. They do not establish how much each stream contributes. The projection reduces the deployed readout size after the update. It does not reduce training cost.

[Aggregate counts](counts.json) · [All external references](comparisons.csv) · [Earlier evaluations on other splits and settings](../sound-ladder/results/history.csv)

The [previous 1.29% result](../FINDINGS.md) averaged five training rotations. The primary reference here uses only rotation 1. Equal allocation averaged 1.16% on that rotation. The previous noise-free encrypted score was 25.13% and a model with an additional calibration classifier reached 41.91% under ordinary training. Those comparisons change the training procedure and privacy assumptions. They are context only. The separate test subset was used previously.

## Scope of the comparison

We kept the earlier 4,229 fitting examples in the same ten clients, left the calibration and internal evaluation folds unused, and kept the supplied embeddings frozen. No labels or moments from the calibration fold entered training. Normalization is local to each row. The two 768-coordinate streams feed a single 223-output linear classifier. Relative to the previous compact model, this removes learned attention, increases the trainable parameter count from 10,495 to 342,528 and replaces 24 updates with one. The experiment tests training one layer. It cannot isolate the effects of those changes or support a claim about adaptive allocation.

For an input x and target y, the negative gradient at zero equals the outer product of the one-hot class vector minus the uniform probability vector with x. Clip each such matrix to Frobenius norm 0.25. Each client adds independent Gaussian noise of standard deviation 1.020620726 per coordinate to its sum before normalization and CKKS aggregation. The worker checks the decrypted sum against direct summation of perturbed messages to within 0.00001 in every coordinate.

With fixed training slots and replacement of one example, only one client changes. Sensitivity is at most 0.5. The ideal Gaussian calculation gives rho = 0.12 and epsilon at most 2.695160 at delta 0.000001, the same upper bound as the prior single fit. The four scores come from postprocessing with fixed test data. A fresh fit on overlapping records would add privacy cost. This bound excludes earlier runs, cohort construction, upstream feature extraction, test-record privacy, the operator with raw access and finite-precision implementation effects. It gives no cumulative guarantee for the repository.

## Verify locally

From the repository root, the first command checks the published arithmetic using only the standard library. The next two use separate Python 3.12 environments to check the analytical mechanism with an independent accountant and exercise the training path on synthetic data.

    python3 -B fema-allocation/head-only/replay.py
    uv run --python 3.12 --with dp-accounting==0.7.0 python3 -B fema-allocation/head-only/check_budget.py fema-allocation/head-only/counts.json
    uv run --python 3.12 --with-requirements fema-checks/real/requirements.txt python3 -B fema-allocation/head-only/run_head.py test

Replay checks the prior archives and the reported counts. It cannot independently reconstruct predictions. The synthetic test checks gradients against automatic differentiation, clipping, a record substitution, the Gaussian cost, encrypted addition and all four readouts.

For an independent study with its own budget, use [the existing input and holdout instructions](../README.md) through the selection check. With authorized caches, the following command creates a new study directory and spends a new training budget. It refuses to reuse an existing directory. Fresh noise will produce different results.

    python3 -B fema-allocation/head-only/run_head.py fit "$SOUND_CACHE" "$work/test.npz" "$work/head-fit"
