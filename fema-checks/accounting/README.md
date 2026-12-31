# Synthetic Gaussian release accounting

The [fixed protocol](PROTOCOL.md) compares three public schedules with identical total squared sensitivity-to-noise ratios. The [recorded diagnostics](diagnostics.json) contain no training results. Each complete trace has 13 queries including one auxiliary release.

| Diagnostic | Result |
|---|---|
| Schedules × orders | 3 × 5 |
| Maximum absolute error across all prespecified comparisons | 4.45 × 10⁻¹⁶ or less |
| Truncated costs strictly below complete costs | 15 of 15 |
| Deliberately invalid traces rejected | 69 of 69 |

The three complete curves agreed at every tested order. At order 2 the auxiliary query increased the bound from 2.25 to 2.361111. The separate control deliberately calculates an incomplete cost. The trace validator rejects a missing release.

A comparison of allocation policies should include the shared block and auxiliary queries. The validator checks a trace against a known plan. It cannot discover absent records without an independent inventory, verify a declared source of decisions, or certify how a model actually handled clipping. The alternating schedule is predetermined. This calculation offers no evidence about private adaptation, prediction quality, deployed privacy or the original experiment.

## Reproduce

Run the following in this directory with Python 3.12. The first command checks the saved curves with the standard library. It verifies the reported rejection counts only. The second command executes the trace tests and accountant from scratch with the dependencies pinned in [requirements.txt](requirements.txt) installed in an isolated environment. Use a new output file.

~~~sh
python3 verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 check.py > fresh.json
python3 verify.py fresh.json
~~~

A nonzero exit indicates failure. The arithmetic check uses absolute tolerance 10⁻¹². Small numerical differences across platforms may change the maximum error.
