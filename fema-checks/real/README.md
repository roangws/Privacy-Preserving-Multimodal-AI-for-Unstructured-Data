# Can compact FEMA train on real movie features?

Yes, under this local simulation. Encrypted training finished on two disjoint samples. The adaptive policy lost predictive utility against centralized training on every fold of both samples. We found no consistent advantage over uniform noise. This comparison uses a newly implemented compact model and internal training-partition splits. Historical results and differential privacy remain unverified.

**[Fresh comparison on 2,519 reserved movies](RESERVED.md)** · [All 14 conditions](fresh-summary.csv). Both inputs beat either single-input control in all 20 seeds. Adaptive scored 48.97 micro-F1 versus 53.95 centralized. The loss persisted at a common decision threshold. Reducing noise helped, with no evidence of equivalent privacy.

[Split similarity screen](SCREEN.md) found two reserved movies with a plot or poster cosine similarity of at least 0.99 to a fitting or validation movie. Shared film identity remains unknown.

[Fixed plan](PROTOCOL.md) · [Stress tests](STRESS.md) · [Larger sample](REPLICATION.md) · [Code](study.py)

| Measure | [3,000 movies](small-summary.csv) | [10,000 additional movies](large-summary.csv) |
|---|---:|---:|
| Fit / validation / evaluation movies per fold | 1,800 / 600 / 600 | 6,000 / 2,000 / 2,000 |
| Initializations per fold | 2 | 5 |
| Model fits / encrypted rounds | 70 / 1,200 | 200 / 3,600 |
| Constant prediction micro-F1 | 39.10 | 39.35 |
| Centralized micro-F1 | 52.20 | 54.15 |
| Encrypted uniform micro-F1 | 48.72 | 49.33 |
| Encrypted fixed 60/40 micro-F1 | 49.17 | 49.52 |
| Encrypted adaptive micro-F1 | 48.89 | 49.33 |
| Adaptive minus centralized, points (fold SD) | −3.30 (0.47) | −4.83 (0.26) |
| Ratio of mean micro-F1 scores | 93.67% | 91.09% |
| Macro-F1, adaptive / centralized | 20.76 / 30.13 | 21.47 / 29.26 |
| Exact match, adaptive / centralized | 5.67% / 7.12% | 5.65% / 7.77% |
| Adaptive micro-F1 without plot / poster / either input | 40.61 / 45.70 / 38.65 | 41.12 / 45.35 / 38.89 |
| Adaptive minus uniform, points (fold wins) | +0.1710 (3/5) | +0.0021 (2/5) |
| Adaptive minus fixed, points (fold wins) | −0.2743 (1/5) | −0.1864 (0/5) |
| Uneven clients, sample-weighted minus equal, points | −0.63 | −0.91 |
| Max absolute error of encrypted sum | 4.32e−8 | 4.84e−8 |
| Max adaptive logit difference vs clear | 5.97e−4 | 4.81e−4 |
| Adaptive decisions changed vs clear | 0 / 138,000 | 1 / 1,150,000 |
| Median paired encrypted / clear fit time | 10.22× | 5.89× |
| Median encrypted / clear seconds per fit | 0.810 / 0.080 | 1.036 / 0.177 |

[What explains the gap?](REPLAY.md) A seven-condition replay placed the loss at the noise and threshold-selection step. Clipping never activated. Adaptive F1 was lower than centralized F1 for 22 of 23 genres. The replay reused the 10,000 movies.

[Who sees what](OBSERVERS.md) documents the local driver, addition process, public outputs and synthetic cross-client preprocessing checks.

[Threshold selection checks](SELECTION-RESULTS.md) exercise the original driver loops with synthetic logits, row tags and an independent score calculation.

[Independent reconciliation](RECONCILIATION.md) covers the 725 recorded fits, step counts, paired differences and traffic. [Four-grid summary](reconciliation.csv)

[Paired sensitivity](STABILITY.md) · [All twelve contrasts](stability.csv). The gap to centralized training persisted after excluding shared noise streams. Omitting a single initialization could reverse the adaptive versus uniform ordering on the larger and reserved samples.

[Synthetic timing control](TIMING.md) · [Four workloads](timing-summary.csv). At a fixed number of workers, increasing fitting rows reduced the encrypted-to-clear ratio. These synthetic pairs are excluded from the movie fit totals.

## Interpretation

Scores use a 0–100 scale. Micro-F1 counts decisions across genres together. Macro-F1 gives all 23 genres equal weight. Exact match requires the whole genre set to be correct. Retention is a ratio of mean micro-F1 scores. A 91% ratio therefore does not mean 91% accuracy. Gaps use unrounded values. We averaged seeds within fold and then the five folds equally. Fold SD is descriptive. Overlapping fit sets and repeated evaluation items across seeds preclude treating fits as independent observations.

- Masking either standardized input at evaluation reduced performance, especially when the plot was missing. This does not compare retrained unimodal models.
- With uneven clients, sample weighting reproduced the initial pooled clean gradient within 1e−10. It also changed the aggregate noise variance. In the larger sample sorting clients by labels changed adaptive micro-F1 by −0.00035 points. All clients contributed each round. General robustness to client shifts or dropout remains open.
- The independent NumPy check covered all 3,895 derivatives on four fitting cases per sample, with maximum discrepancy below 1.7e−11. A deliberately wrong attention axis changed logits. A missing contribution triggered rejection. No encrypted sum reached the 1e−5 error threshold. One final label decision changed in the larger study despite identical selected thresholds.
- Across adaptive fits, median traffic averaged over each fit’s 24 updates was about 3.314 MB uploaded by ten clients combined and 0.331 MB for one reply, in decimal units. Training time includes local transfers and excludes preprocessing, key setup, validation and network latency. One CPU worker ran the small study and five concurrent fold workers ran the larger study on an Apple M5 Pro with 64 GB. Compare timing within each sample only. The median of paired ratios can differ from the ratio of medians.
- Among the first 3,003 candidates we skipped three duplicate posters. Across 13,024 candidates we skipped two duplicate plots and 22 duplicate posters in total. Accepted samples share no exact ID, plot vector or poster vector. Near duplicates may remain. Eight pseudorandom noise streams recur across samples under the fixed seed formula. The samples should not be treated as independent replications of the entire pipeline.

## Inspect or repeat

[Small fit records](small.csv) · [Small selection and controls](small.json) · [Large fit records](large.csv) · [Large selection and controls](large.json)

Each CSV row is one fold, initialization and arm. TP, FP, FN and exact are counts. The three masked columns are micro-F1. Bytes are totals across 24 updates. Error columns are maximum absolute discrepancies, with pooled and unweighted gradient diagnostics measured at initialization for uneven_weighted only. Empty cells are inapplicable. Zero in an unused error field is a placeholder. Summary files show means, sample SDs and each fold. The JSON files include cumulative exclusion counts, constant-baseline results and first-fold controls. The offline report checks counts, recomputes micro-F1 and compares summary rows. Macro-F1 and masked scores are saved measurements.

Run from this folder using Python 3.12. The report needs only the standard library. Training requires the [pinned packages](requirements.txt) and a lawfully obtained local NumPy archive containing the four arrays described in the [input manifest](../../local-pilot/input-checks.json). The arrays comprise the first 18,160 source rows. After verifying integrity, the experiment uses only the first 15,552 training rows. The official test partition is excluded. Use a fresh output directory for every run. With one numerical thread per job, run each fold in a separate process as below or schedule up to five large folds concurrently. The original small run used one process for all folds. CKKS randomness, timing and system libraries can affect results.

~~~sh
python3 report.py
export FEMA_TRAIN_DEV=/path/to/mmimdb-train-dev.npz
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
python3 study.py small "$out" 1 2 3 4 5
for fold in 1 2 3 4 5
do
  python3 study.py large "$out" "$fold" || exit 1
done
python3 combine.py "$out" small "$out"
python3 combine.py "$out" large "$out"
~~~

The experiment uses frozen upstream features, pooled fitting-only preprocessing, simulated clients and reproducible noise. The harness has decryption access. No formal privacy budget, deployed security, raw encoder performance or performance on the other two tasks follows from these results.
