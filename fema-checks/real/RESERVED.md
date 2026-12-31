# Performance on 2,519 previously unused evaluation movies

This [planned comparison](FRESH.md) used every remaining eligible training movie. The initial 13,000 selected movies supplied 11,000 fitting and 2,000 validation examples. We excluded four repeated plot vectors and 29 repeated posters across all 15,552 candidates. The last 2,519 movies had no exact ID, plot vector or poster vector in common with earlier samples. The reservation applies only to these FEMA experiments. The official test set remains outside this study.

[Split similarity screen](SCREEN.md) found two reserved movies with a plot or poster cosine similarity of at least 0.99 to a fitting or validation movie. Shared film identity remains unknown.

[All 280 fits](fresh.csv) · [14 condition means](fresh-summary.csv) · [Selection counts](fresh.json) · [Implementation](fresh.py)

| Comparison | Mean micro-F1 | Interpretation on this sample |
|---|---:|---|
| Centralized / encrypted adaptive | 53.950 / 48.972 | Adaptive lost 4.977 points and retained 90.77% of centralized micro-F1. |
| Both at the centralized validation threshold | 53.950 / 48.149 | The loss increased to 5.801 points. Threshold choice alone does not explain it. |
| Adaptive / uniform | 48.972 / 48.978 | Uniform scored higher on 12 of 20 seeds. |
| Fixed 60/40 / reversed 40/60 | 49.104 / 48.818 | The plot-favoring split beat adaptive on 19 seeds, the reverse on two. |
| Half / standard / double noise scale | 51.720 / 48.972 / 44.694 | Lower noise helped on every seed. Different scales give different mechanisms. |
| Tight clipping alone / with adaptive noise | 56.736 / 33.374 | All 14,400 blocks in each arm were clipped. The standard bound never activated. |
| Both inputs / plot only / poster only | 48.972 / 47.155 / 42.784 | Both inputs beat either retrained single-input control in every paired seed. |

Macro-F1 was 21.98 for adaptive and 28.97 for centralized. Exact genre-set accuracy was 5.24% and 7.60%, respectively. The adaptive mean micro-F1 gap had a paired seed SD of 0.670 points. Every seed reused the same movies. These SDs describe initialization and perturbation variation on this split. They cannot quantify variation across new movies or tasks.

The encrypted adaptive and clear adaptive arms chose identical thresholds and differed on one of 1,158,740 binary decisions. All 4,320 encrypted sums stayed below the 1e−5 error threshold. No fitted model or individual prediction is distributed.

The clipping stress kept the absolute noise amplitude fixed while shrinking the gradient bound 50-fold. This changes the noise relative to the bounded signal. Neither the tight clean control nor the reduced-noise arm establishes improved utility under equivalent privacy. Public noise seeds, common feature preprocessing and a local decryption harness exclude a deployment claim. No configuration was selected using these evaluations.

## Reproduce and audit

Use the [original environment and local cache](README.md) from this directory. Five concurrent CPU workers each ran four seeds. The command below runs the same five blocks sequentially. A fresh encryption context can change close decisions.

~~~sh
out=$(mktemp -d)
for block in 1 2 3 4 5
do
  python3 fresh.py fresh "$out" "$block" || exit 1
done
python3 audit_fresh.py "$out" "$out/combined"
~~~

Run `python3 audit_fresh.py` to verify saved counts, micro-F1, threshold consistency, grid, sign counts and means offline. In the summary, common_micro uses the centralized validation threshold for the same seed. All gaps subtract the named reference from the row. Wins and losses compare each row with adaptive under its own validation-selected threshold. Clips count client blocks above the applied bound, with zero recorded when clipping was disabled. The maximum error is across all steps and seeds. Macro-F1 and common-threshold scores use saved measurements.
