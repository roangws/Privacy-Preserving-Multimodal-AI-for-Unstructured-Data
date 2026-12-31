# Scoring and source groups

[Fixed protocol](PROTOCOL.md) · [Recorded diagnostics](diagnostics.json) · [Functions](checks.py) · [Fixtures](run.py)

The same four invented multilabel decisions produced three different scores. Each metric answers a different question.

| Metric | Count or calculation | Result |
|---|---|---:|
| Exact match | Entire label set correct on 2 of 4 items | 1/2 |
| Entry agreement | Correct binary decisions on 9 of 12 entries | 3/4 |
| Micro-F1 | 4 true positives, 1 false positive and 2 false negatives | 8/11 |

On a separate seven-item single-label fixture, top-one accuracy was 5/7. Mean recall was 1/2 when the three classes received equal weight. The scripts report undefined micro-F1 when its denominator is zero and undefined mean recall when a specified class is absent.

## Why row checks can miss a problem

Ten artificial sources contributed two rows each. A valid rotation assigned every row to a single test fold. Swapping two rows across every rotation preserved this property, but related rows now occupied different partitions. Checking only unique row identifiers missed the error. Checking the source map caught it in both input orders.

All 12 invalid scoring cases and 10 invalid assignment cases were rejected for the expected reason. The assignment cases include the reversed input order and do not represent independent trials.

These demonstrations establish behavior on synthetic fixtures only. Historical scoring definitions, actual source identities, preprocessing duplicates and the validity of any real data split remain unverified. Use a source map derived independently of the fold assignments and justify the grouping unit for the intended generalization question.

## Reproduce

Run in this directory with Python 3.12. No third-party packages are needed.

~~~sh
python3 run.py
python3 run.py --verify
~~~

The first command prints fresh diagnostics. The second repeats the checks and compares the output with the saved file. The fixtures test calculations against specified fractions, perfect predictions and joint row reversal.
