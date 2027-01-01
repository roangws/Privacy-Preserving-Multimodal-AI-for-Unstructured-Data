# What changes when parts of FEMA are isolated?

Across ten new starting points per task, training with real gradients improved scores over the noise-only placebo. The adaptive rule still fell below the fixed calibration-frequency prediction on both tasks. Reversing the rule produced similar mean scores. These exploratory checks use the same evaluation records as earlier comparisons. Results do not establish equivalence, deployment suitability or privacy for the complete study.

## Paired findings

Values are left minus right in movie micro-F1 points or sound accuracy percentage points. Intervals describe variation between paired starts after averaging over the five sound rotations. They are unadjusted 95% t intervals. The [complete table](results/contrasts.csv) includes losses and all planned comparisons.

| Contrast | Movies | Sound |
|---|---:|---:|
| Adaptive − equal | −0.51 (−1.49 to +0.47) | +0.13 (−0.15 to +0.42) |
| Adaptive − noise alone | +17.77 (+16.75 to +18.78) | +2.55 (+2.23 to +2.86) |
| Adaptive − calibration frequency | −2.04 (−2.98 to −1.09) | −0.35 (−0.63 to −0.06) |
| Adaptive − reversed | +0.04 (−0.99 to +1.08) | +0.09 (−0.16 to +0.34) |
| Early − late allocation of the training budget | +0.85 (+0.27 to +1.43) | +1.41 (+1.18 to +1.64) |
| Early − constant schedule | −0.75 (−1.70 to +0.19) | +0.26 (−0.02 to +0.55) |
| Late − constant schedule | −1.60 (−2.60 to −0.60) | −1.14 (−1.42 to −0.87) |
| Quarter coordinates − full | −6.64 (−7.96 to −5.32) | −0.26 (−0.62 to +0.09) |
| Update head − initializer | +0.09 (−0.09 to +0.27) | +0.01 (−0.04 to +0.06) |
| Update encoders − initializer | +0.04 (−0.14 to +0.22) | −0.01 (−0.07 to +0.04) |
| Update all layers − initializer | +0.19 (+0.13 to +0.26) | +0.05 (−0.01 to +0.10) |
| Adaptive intact − same-label swap | −0.11 (−0.46 to +0.23) | +0.15 (+0.01 to +0.29) |

Spending more of the budget early outperformed spending it late. Compared with a constant schedule, spending more late reduced movie micro-F1 by 1.60 points and sound accuracy by 1.14 percentage points. Both intervals for early versus constant spending included zero.

Sending one quarter of the coordinates did not cut transmitted bytes by 75%. Both movie vectors fit in one ciphertext per client, so both conditions used 87.49 MB per fit. Sound vectors required three ciphertexts at full width and one at reduced width. Mean traffic dropped from 262.46 to 87.48 MB, including replies. The movie score fell substantially. No sampling credit was applied for masking.

The initializer was trained on unprotected calibration examples. None of the small incremental changes can be interpreted as making that training private. The [eligibility check](eligibility.py) found that 360 of 2,519 evaluation movies had a unique combination of genre labels. We excluded those movies from both sides of the within-label comparison. The remaining 2,159 movies and all 7,049 sound sources had at least one partner with exactly the same target in the same evaluation group. Each swap moves the poster or video while keeping the plot or audio in place. This control requires evaluation labels. Sound accuracy changed slightly, while the paired loss differences on both tasks included zero in their intervals. This test alone cannot establish semantic alignment.

The saved aggregates cover 60 seed and split combinations, 660 conditions and 10,800 encrypted updates. Maximum absolute sum discrepancy was below 5.30 × 10⁻⁸. See the [design](PLAN.md) for the individual training assumptions and the [replay instructions](README.md) for checks.
