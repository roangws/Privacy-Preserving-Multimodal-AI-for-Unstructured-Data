# Similarity across evaluation boundaries

Of 2,519 reserved evaluation movies, **two** had a feature vector with cosine similarity of at least 0.99 to a fitting or validation movie. One poster matched a fitting poster and one plot matched a validation plot. The plot also passed 0.999. No pair reached even 0.95 in both modalities. These are candidates for source review. Feature similarity alone cannot show a shared film or leakage. All reported scores and splits remain unchanged.

[Fixed plan](SIMILARITY.md) · [Summary](similarity-summary.csv) · [All 528 rows](similarity.csv) · [Calculation](similarity.py) · [Offline checks](audit_similarity.py)

| Evaluation movies | References per movie | At least 0.95 | At least 0.99 | At least 0.999 |
|---|---:|---:|---:|---:|
| 3,000 across five rotations | 2,400 | 62 | 0 | 0 |
| 10,000 across five rotations | 8,000 | 508 | 0 | 0 |
| 2,519 reserved | 13,000 | 149 | 2 | 1 |

Each count is the number of evaluation movies with a match in either modality to at least one movie used for fitting or validation in that split. Each evaluation movie appears once per design. There are 32,747,000 possible pairs for the reserved evaluation screen. At 0.95 the 149 flagged movies accounted for 1,085 qualifying pairs, of which 1,083 involved the plot. Match rates depend on the cutoff and the number of available references. A vector match does not diagnose statistical dependence, and absence of a vector match cannot establish independence. The screen cannot detect leakage from upstream feature generation.

The full table distinguishes evaluation against fit, validation and their union (eval_prior), plus validation against fit. Matched_queries counts movies, matched_pairs counts ordered comparisons. Either includes the union of matches in plot or poster. Both requires the same pair to qualify in both. Counts across directions, cutoffs or rotations can overlap. The shared input loader checks the genre array for integrity. Neither genre values nor predictions enter the similarity calculation.

## Verification

The calculation checked exact and scaled copies, orthogonal vectors, different-reference matches and rejection of zero vectors. Scalar sums for 414 comparisons across 23 block pairs agreed with the matrix implementation to within 1.3e−15. The offline verifier checks partition sizes, pair totals, nested cutoffs, unions, per-query counts, the saved summary and seven deliberately corrupted inputs.

Run from this directory with Python 3.12. The first command needs only the standard library. To repeat the full calculation, use the [study environment](README.md) with the same local cache and numerical thread limits.

~~~sh
python3 audit_similarity.py
out=$(mktemp -d)
python3 similarity.py "$out/similarity.csv"
cmp "$out/similarity.csv" similarity.csv
~~~

## How much could the two flagged rows change the scores?

For **fixed predictions and thresholds**, omitting any two evaluation movies cannot erase the mean deficit relative to centralized training or the gains over either single-input model. The smaller differences among allocation policies remain unresolved by this check.

| Adaptive minus comparison, micro-F1 points | Original | Lower bound | Upper bound |
|---|---:|---:|---:|
| Centralized | −4.977 | −5.496 | −4.503 |
| Uniform | −0.006 | −0.503 | +0.492 |
| Fixed 60/40 | −0.132 | −0.629 | +0.365 |
| Plot only | +1.817 | +1.331 | +2.317 |
| Poster only | +6.188 | +5.715 | +6.717 |

[Analysis plan](BOUNDS.md) · [Every threshold and comparison](bounds.csv) · [Exact arithmetic and checks](bounds.py)

Two movies account for at most 46 binary decisions per fit. Removing a true positive can only lower or preserve F1. Removing an error can only raise or preserve it. For each arm and seed, subtract up to 46 true positives to obtain the lower limit and up to 46 errors to obtain the upper limit. Subtract opposite limits for each paired comparison and average across the 20 seeds. The limits are rounded outwards. The arithmetic permits combinations of errors that may never occur together, so crossing zero does not establish that a reversal is possible. These are deterministic bounds, not confidence intervals.

With the broader 0.95 screen, 149 evaluation movies were flagged. The corresponding worst-case limits leave all five directions unresolved. This check does not address the effect of retraining or changing validation decisions, and cannot rule out information leakage. No movie was actually removed. Run `python3 bounds.py` with Python 3.12 to repeat the aggregate calculation, including 2,541 exhaustive small-count controls.
