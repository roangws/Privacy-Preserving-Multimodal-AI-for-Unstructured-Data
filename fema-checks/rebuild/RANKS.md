# How stable is the membership ranking?

Post hoc verification for B29, B34, B38 and B40. The primary averages and follow-up utility scores are known. Freeze the comparisons below before computing their paired ranges. Use only the aggregate fit records in fits.csv and start-fits.csv at d5e2208. No new fitting, data access or selection. Retain every direction.

The main hypothesis is that the primary encrypted adaptive condition has lower loss-based membership AUC than unperturbed centralized training across the five paired units, particularly for sound. Check whether changing the noise allocation has a similarly stable direction. For each task, compare adaptive to centralized and uniform at each noise level, then compare adaptive at the stricter versus weaker limit. In the follow-up, compare the calibration-only model to chance and each of its four updated variants to the unchanged calibration model. The calibration model uses neither fitting nor evaluation slots, so its rank statistic diagnoses differences between those samples. It cannot estimate membership of the calibration records themselves.

Recompute ranking AUC from the number of twice-credited pair wins and utility from counts using exact fractions. Rank scores include half a win for a tie. Average three sound initializations per fold, then weight five fold means equally. Use five movie initializations as separate units. Report the mean, sample spread, signed count and leave-one-unit-out mean range for each contrast, with utility as a paired reference where defined. Compare to the existing tables and check that no duplicate or missing partner is accepted. Test the loss-ranking implementation separately against enumerated pairs on artificial inputs. Stop on any mismatch.

Use one CPU process and a 30-second cap per check. Finish before 13:40 Pacific on December 31, 2026. These checks do not establish inference resistance, calibration privacy, or independent sampling uncertainty. The original loss vectors were never retained.

## Results

[All paired differences and omission ranges](rank-pairs.csv) · [Recalculation](rank_pairs.py)

Encrypted adaptive training under the stricter bound had lower membership AUC than centralized training in every movie seed and sound fold mean. The sound difference was larger, as was the loss in predictive performance. The much smaller differences between allocation policies changed sign when one unit was omitted.

| Task | Stricter adaptive minus comparator | AUC change in points | Paired SD | Positive / negative | Mean range after omitting one unit |
|---|---|---:|---:|---:|---:|
| Movies | Centralized | −0.668 | 0.221 | 0 / 5 | −0.704 to −0.571 |
| Sound | Centralized | −8.987 | 0.874 | 0 / 5 | −9.310 to −8.698 |
| Movies | Uniform at the same bound | −0.016 | 0.122 | 2 / 3 | −0.058 to +0.023 |
| Sound | Uniform at the same bound | −0.045 | 0.330 | 3 / 2 | −0.116 to +0.048 |

In the follow-up, the calibration-only model ranked the as-yet unused fitting slots against evaluation slots at 50.228% on movies and 49.972% on sound. Each group was excluded from initial training. Four adaptive updates increased this ranking statistic by 0.016 and 0.013 points. Four unperturbed centralized updates increased it by 0.058 and 0.389 points. Small departures from chance can exist without exposure to either set. The calibration-only model is a reference within the follow-up. Do not subtract its results from the primary study, which started from random weights.

The omission ranges measure sensitivity to a single seed or fold. They do not quantify uncertainty over independent samples. Offering only the aggregate pair counts means that the code can check the arithmetic but cannot recover individual losses. In the CSV, differences are left minus right. Unit columns contain paired differences for the five movie seeds or the five sound fold means in ascending order. Utility is reported as movie micro-F1 or sound top-one accuracy in points.

Run python3 fema-checks/rebuild/rank_pairs.py from the repository root. The optional --direct check uses the pinned training environment and the original scoring function. It verified all 1,521 ordered pairs of nonempty lists of length up to three over the values zero, one and two. No feature cache was read.
