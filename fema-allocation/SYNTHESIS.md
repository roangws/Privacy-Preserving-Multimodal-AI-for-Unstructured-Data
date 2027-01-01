# What explains the accuracy loss in FEMA?

The primary comparison remains [adaptive versus equal noise allocation](../fema-checks/rebuild/README.md) in compact FEMA. The [60-start study](../fema-stress/FINDINGS.md) found differences close to zero. The additional sound tests ask which operation costs accuracy and how much a frozen classifier can do without training.

## Hold the classifier fixed

On [548 source-disjoint VGGSound test examples](selection.json), the adaptive model scored 1.288% and equal allocation scored 1.254%. The difference from unrounded means was +0.035 percentage points (95% interval −0.173 to +0.242). [Correcting the allocation statistic](FINDINGS.md) moved the weights more but scored 1.228%. The prespecified corrected-minus-equal difference was −0.026 points (−0.244 to +0.192). A constant predictor classified 9 sources correctly (1.642%).

[Training controls](sound-controls.csv) · [Paired differences](sound-noise/results/contrasts.csv) · [Protocol](sound-noise/PLAN.md)

| Change in sequence | Accuracy after change | Gain in percentage points (95% interval) |
|---|---:|---:|
| Remove noise, retain clipping and encrypted addition | 25.394% | 24.106 (23.723 to 24.488) |
| Switch to direct addition | 25.398% | 0.004 (−0.004 to 0.011) |
| Remove clipping | 28.746% | 3.349 (3.030 to 3.667) |

Each interval compares 20 paired starts after averaging five rotations per start on fixed inputs. The controls without noise have no training privacy guarantee. They locate the largest observed accuracy cost at this noise scale. They cannot estimate privacy protection from accuracy.

## Change the classifier

The [one-step head](head-only/README.md) got 12 of 548 correct. On disjoint fitting slots the [second head](distributed/README.md) got 10. A vote obtained alongside that second update weighted frozen audio and video scores. This changes prediction weights. FEMA's original rule changes gradient noise.

[Classifiers and counts](frozen-scores.csv) · [All six paired comparisons](fusion/paired.csv) · [Timing and communication](fusion/README.md)

The learned mixture (215 correct) improved on equal scores (202) but trailed video alone (239). A public joint representation (253) corrected 25 video errors and introduced 11. Its two-sided exact p-value went from 0.0288 to 0.0865 after Holm adjustment for three comparisons with video. The joint representation requires both inputs together. It used no encrypted addition. There is no demonstrated advantage over video alone after adjustment.

All later diagnostics reused these examples. Repeated scoring, possible upstream overlap and selection among approaches limit inference. The stronger [calibration-based baseline](sound-ladder/README.md) used unprotected labels and belongs outside the calibration-free comparison.

## Limits of the accounting

The [ledger](distributed/accounting.csv) distinguishes the last two disjoint updates from historical experiments. For a change to one fixed fitting slot, those two updates together cost at most ρ = 0.12 under the [stated assumptions](distributed/PLAN.md). The three later fusion rules needed no additional training query. The historical upper subtotal of 16,047.955 per sound rotation includes interrupted attempts charged in full. This is a conditional sum of ρ costs for specified messages. Earlier unprotected controls, role changes, evaluation and calibration prevent a study-wide bound.

## Verification

Run the following from the repository root with Python 3.12. The first command checks the two tables and linked aggregate records with the standard library. The second also verifies the 3,360 allocation fits and the distributed noise calculation with NumPy. No command retrains a model or downloads data.

    python3 -B fema-allocation/synthesis.py
    python3 -B fema-allocation/synthesis.py --full

The optional --export flag writes missing table files and leaves existing files intact. The [reproduction guide](../REPRODUCE.md) covers the earlier comparisons. See the individual study folders for input preparation and assumptions.
