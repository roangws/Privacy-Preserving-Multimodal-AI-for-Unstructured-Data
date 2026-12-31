# Which labels determine the threshold?

Changing only the synthetic evaluation labels left all 725 paired threshold choices unchanged while the mean micro-F1 changed from 64 to 100. Changing only the validation labels moved all 725 choices. Where several thresholds maximized validation micro-F1, the code chose the largest. The score values below are artificial test fixtures.

[Fixed protocol](SELECTION.md) · [100 aggregate rows](selection.csv) · [Instrumented drivers](selection.py) · [Independent fraction calculations](audit_selection.py)

| Synthetic validation labels | Evaluation labels | Threshold with no offset | Threshold with +0.05 offset | Mean evaluation micro-F1 |
|---|---|---:|---:|---:|
| Low | High | 0.15 | 0.20 | 64.00 |
| Low | Low | 0.15 | 0.20 | 100.00 |
| High | Low | 0.40 | 0.45 | 64.00 |
| Plateau | High | 0.35 | 0.40 | 84.21 |
| Empty | High | 0.50 | 0.50 | 58.46 |

For each case, 70 selections came from the small-sample driver, 200 from the large-sample driver, 175 from the replay and 280 from the reserved comparison. The five cases exercise the same grid repeatedly. These checks add no new model fits, movies or performance estimates.

## What the test establishes

- The test called the current [fold loop](study.py), [replay loop](attribution.py) and [reserved loop](fresh.py) using artificial row tags and known logits. It retained the actual threshold and scoring code. It replaced projection, training, the derivative check and resampling with test fixtures. No movie data or encryption was required.
- In every tested fold or worker block, the validation score calls for all conditions finished before evaluation scoring. All 32,625 candidate micro-F1 scores and 3,625 exported threshold choices agreed with the independent calculation. Another 1,400 exported scores at the centralized threshold matched their references.
- The checker rejected 725 deliberately evaluation-based choices, 1,450 choices of the smallest tied threshold and 100 incomplete validation counts. These negative controls exercise the checker separately. No production code was altered.
- The plateau had three maximizing candidates. When the validation targets were empty, all nine candidates tied at zero. The tie rule selected 0.50. These are deterministic examples of the selection rule, with no claim that the largest threshold is generally preferable.

The test concerns score order within each call. It does not establish a global barrier across concurrent workers or verify the chronology of earlier experiments. Array loading and integrity checks can access inputs before scoring. The fixtures cannot rule out upstream data dependence, split leakage in a different implementation or changes to a protocol after looking at results.

## Inspect or rerun

The CSV groups results by driver, fold or worker block and case. Thresholds are integer thousandths, so 150 means 0.15. The two offset columns report the two alternating output patterns. Candidate counts cover the validation grid. Common scores count additional checks using each seed's centralized threshold. Mean micro-F1 is on the 0–100 scale.

From this directory, the first command recomputes expected choices and mean scores from exact integer ratios using Python 3.12 and checks the archived grid. The remaining commands rerun the instrumented paths with the [pinned environment](requirements.txt).

~~~sh
python3 audit_selection.py
out=$(mktemp -d)
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 selection.py "$out/selection.csv"
cmp "$out/selection.csv" selection.csv
~~~
