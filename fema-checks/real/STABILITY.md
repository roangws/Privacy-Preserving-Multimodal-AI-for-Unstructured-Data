# Sensitivity to fold, initialization and shared randomness

## Plan

This is a post hoc analysis of the compact MM-IMDb comparison for B31, B34, B35, B40 and B41. The published means, fold summary and noise seed overlap are already known. We expect the adaptive deficit relative to centralized training and the reserved two-input advantage to persist when any one fold or initialization is omitted. We expect smaller differences against uniform allocation to be less stable. Retain all results regardless of direction. The analysis cannot establish generalization, privacy equivalence or the historical claims.

Use [small](small.csv), [large](large.csv) and [reserved](fresh.csv) aggregate fit counts as of fcd6bdd. Check the seed schedule in [study.py](study.py) and [fresh.py](fresh.py) without importing either. Exclude the replay because it reuses the larger sample. No raw features, per-movie labels or predictions, official test data, new fitting, threshold choice, rescoring or model selection.

1. Recompute micro-F1 from TP, FP and FN for each fit. Pair adaptive with centralized, uniform and fixed 60/40 on the same fold and seed. Also pair it with fixed 40/60, plot only and poster only on the reserved sample. Check complete coverage, supports and agreement with the published means. Count positive, zero and negative differences and give the smallest and largest paired differences. Keep samples separate.
2. Give each fold equal weight after averaging its initializations. Omit one whole fold at a time, then separately one initialization across all folds at a time. For the single reserved split omit one seed at a time only. Report extremes of the resulting mean gaps. Also sum held-out counts over the five disjoint evaluation blocks within each initialization before calculating micro-F1, then average these paired differences across initializations. Never add counts across initializations. Preserve the original equal-fold result as primary.
3. Identify shared noise generator seeds using the zero-based fold formula in the code. Remove each overlapping fold and seed pair from the larger sample, retaining equal weighting of all five folds. Separately remove any affected initialization across all five folds to preserve a balanced grid. Count what would remain of the small sample but withhold a five-fold estimate if any fold is empty. The reserved comparison must have no seed collision with either rotating sample. These exclusions also change model initializations. They cannot isolate the causal effect of noise reuse or make shared preprocessing independent.
4. Require row-order invariance and arithmetic controls with known answers. Reject missing, duplicate or mismatched pairs, invalid counts and unsupported grid changes. Check that common initialization labels are omitted together across folds. Use exact fractions for signs and means. Report differences in micro-F1 points, with no significance tests, inferred confidence intervals or pooling across studies.

Use Python 3.12, standard library only, on one CPU for at most 30 seconds per execution. Stop by 13:40 Pacific on 31 December 2026, or sooner if storage drops below 4 GiB, thermal or memory warnings appear, AC is lost, the guard fails, or an invariant fails. Diagnose errors separately. Publish only reviewed code, aggregate summaries and limitations.

## Results

[All twelve contrasts](stability.csv) · [Verification code](stability.py)

Each number below is adaptive minus the named comparator in micro-F1 points. Each range is the smallest and largest mean after omitting one whole fold or one initialization. A seed omission removes that initialization across every fold. The reserved evaluation has one split. The ranges describe sensitivity to particular observations in the training schedule. They are not confidence intervals.

| Movies | Comparator | Full mean | Omit a fold | Omit a seed |
|---|---|---:|---:|---:|
| 3,000 | Centralized | −3.3039 | −3.4679 to −3.1786 | −3.8763 to −2.7315 |
| 3,000 | Uniform | +0.1710 | +0.0945 to +0.2249 | +0.0265 to +0.3156 |
| 3,000 | Fixed 60/40 | −0.2743 | −0.4112 to −0.1709 | −0.4566 to −0.0921 |
| 10,000 | Centralized | −4.8253 | −4.9118 to −4.7451 | −5.0833 to −4.7089 |
| 10,000 | Uniform | +0.0021 | −0.0009 to +0.0039 | −0.0007 to +0.0034 |
| 10,000 | Fixed 60/40 | −0.1864 | −0.2278 to −0.1311 | −0.2116 to −0.1453 |
| 2,519 reserved | Centralized | −4.9774 | — | −5.0507 to −4.9246 |
| 2,519 reserved | Uniform | −0.0059 | — | −0.0085 to +0.0015 |
| 2,519 reserved | Fixed 60/40 | −0.1323 | — | −0.1416 to −0.1215 |
| 2,519 reserved | Fixed 40/60 | +0.1543 | — | +0.1451 to +0.1712 |
| 2,519 reserved | Plot only | +1.8175 | — | +1.7511 to +1.8659 |
| 2,519 reserved | Poster only | +6.1884 | — | +6.1214 to +6.2679 |

The centralized comparison favored centralized training in every paired fit, including all 10 small, 25 large and 20 reserved comparisons. These pairs share movies or training data. They cannot be treated as independent experiments. Pooling evaluation counts over folds within each initialization gave gaps of −3.2970 and −4.8219 for the two rotating samples.

The adaptive advantage over uniform in the smaller sample remained positive in all single omissions. In the larger sample deleting one fold or one initialization could reverse its sign. The reserved comparison also changed sign under individual seed omissions. The 60/40 fixed allocation retained a higher mean than adaptive in every deletion analysis. Reversing the fixed allocation on the reserved set reversed that ordering. These checks provide no matched privacy budget or basis for choosing a deployment policy.

### Shared noise generator seeds

The schedule assigns a noise generator seed of 700000 + 100 × zero-based fold + initialization. Initializations 8911 and 8912 in small folds 2–5 share eight generator seeds with 9011 and 9012 in large folds 1–4, using one-based fold names. No such overlap involves the reserved comparison. This checks the schedule, without inspecting random draws.

| Larger sample | Fit pairs per contrast | Adaptive − centralized | Adaptive − uniform | Adaptive − fixed 60/40 |
|---|---:|---:|---:|---:|
| All | 25 | −4.8253 | +0.0021 | −0.1864 |
| Exclude eight affected pairs | 17 | −4.8471 | +0.0046 | −0.1900 |
| Exclude both affected initializations from all folds | 15 | −5.0231 | +0.0053 | −0.1894 |

The first exclusion retains three pairs in each of the first four folds and five in the last. Each fold still receives one fifth of the weight. Only two pairs in a single fold would survive the same exclusion in the smaller sample. No five-fold result is defined there. Blanks in the CSV indicate unavailable estimates. Changing the included initializations changes more than just the noise. The check cannot isolate the cost of reusing random streams.

Run `python3 fema-checks/real/stability.py` with Python 3.12 from the repository root to verify the CSV. The calculation uses only published aggregate counts, score summaries and the documented seed schedule. It checks reversed row order, five known arithmetic cases and eleven malformed grids. It never loads movies, embeddings or individual predictions.
