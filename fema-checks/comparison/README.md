# Comparing predictive utility

The primary question is how much predictive utility the full Federated Encrypted Multimodal Architecture (FEMA) retains against the same centralized, nonprivate model. The separate allocation comparison asks whether changing the noise allocation adds value within FEMA.

**This directory contains tests of the analysis software on invented inputs.** No original observations, predictions or experimental estimates are included. The synthetic values are chosen to make mistakes in averaging and pairing visible.

## Primary comparison

[primary.py](primary.py) matches each planned dataset, fold and initialization to two records, one per condition. Both must agree with the plan on the protocol, scoring implementation, split digests and evaluation count. The latest recorded decision in a fold must precede the earliest reported test access. The tool rejects a missing pair even when both arms are absent from the results.

Within each task the calculation averages initializations per fold, then weights the five folds equally. The signed gap is FEMA minus centralized in points. Retention is 100 times the FEMA mean divided by the centralized mean. A zero denominator yields an undefined ratio. Ratios can exceed 100% and are never clipped.

The arithmetic fixture uses centralized scores of 10 times the fold number. Two artificial FEMA scores add one and three points respectively. The expected means are 30 and 32, the gap is 2 points, and the ratio is 320/3 percent. Other controls include a zero denominator and unequal gaps across folds.

## Allocation comparison

[paired.py](paired.py) compares adaptive and uniform policies within one architecture. It checks a shared protocol and validation budget, split and client assignments, stated privacy parameters, encryption route and chronology. It reports the sample standard deviation across paired initializations separately from the spread of the five fold means. A single pair leaves the within-fold standard deviation undefined.

## Reproduce the checks

Run from this directory with Python 3.12 and the standard library.

~~~sh
python3 primary.py --test
python3 paired.py --test
~~~

The scripts only compare supplied metadata. Digests cannot prove that labels are correct, that the planned records are authentic or that related examples were separated. A separate [source grouping test](../evaluation/README.md) demonstrates this limitation. Matching privacy labels alone cannot establish equivalent guarantees. No model training or held-out dataset access is involved.
