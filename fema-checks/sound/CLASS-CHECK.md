# Does class frequency change the sound comparison?

This exploratory analysis follows the published 135 fits at 0e1c21c. We have already seen the overall scores. We fix the following analysis before inspecting the subgroup results. It concerns score interpretation, variation, noise allocation and the contribution of each input (B31, B34, B40 and B41).

We expect the small adaptive versus uniform difference to be less stable than the gaps to centralized and single-input controls. Equal weighting of classes may reveal lower recall for infrequent events. Use only the frozen class totals and correct counts in support.csv, checked against fits.csv, selection.json and summary.csv. Never rescore examples, retrain, select policies or change the evaluation set.

1. Combine out-of-fold counts to determine class frequency from the 7,049 unique sources, counting each once. Group classes into 10–19, 20–39 and at least 40 sources, doubling the predefined eligibility threshold. Include all classes as a control. Compute top-one accuracy and class-average recall within each group using equal weights for the three seeds and five folds. Compare encrypted adaptive to centralized, uniform, fixed, audio only and video only. Count classes with positive, zero and negative mean paired recall changes, using an exact fraction for every contrast.
2. For each contrast, remove one true class at a time from the scoring denominator and numerator while leaving the classifier and its full set of output labels unchanged. Calculate the extreme paired differences over all 223 such omissions using both metrics. These are deterministic sensitivity ranges, not confidence intervals. Check all-class scores against the published table and check support conservation. Stop if any source, fold or class totals disagree.
3. Retain all directions, including reversals or ties. Class frequencies refer to the selected shard. Neither frequencies nor this analysis can identify performance on excluded videos or the 86 excluded categories. Repeated predictions use the same videos. There is no new independent sample or privacy claim.

Use one CPU process, the standard library and a 30-second limit per run. Stop before 13:40 Pacific, December 31, 2026. No model or media access is required.

## Findings

[All 24 rows](class-check.csv) · [Recompute with the standard library](class_check.py)

The average deficit of 1.72 points masks a reversal. The encrypted adaptive model trailed centralized training on classes with 10–19 sources and led on those with at least 40. Uniform allocation gave very similar scores in those groups. We cannot attribute the pattern to adaptation or to frequency itself. The underlying classes may differ in difficulty, upstream representation or label quality.

| Sources per class | Classes | Videos | Adaptive top-1 (%) | Centralized top-1 (%) | Difference (points) | Adaptive recall (%) | Centralized recall (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10–19 | 67 | 902 | 8.51 | 22.39 | −13.89 | 7.19 | 21.47 |
| 20–39 | 108 | 2,982 | 44.87 | 47.81 | −2.94 | 42.77 | 46.50 |
| 40 or more | 48 | 3,165 | 68.78 | 65.88 | +2.90 | 66.87 | 63.91 |

Differences use unrounded values. Recall is the unweighted class mean within a group. As an additional post hoc check after seeing the group means, we counted the signs of the 15 paired accuracy differences. All 15 favored centralized training in the smallest group and all 15 favored adaptive in the largest. Training sets overlap and initializations share evaluation examples, so the counts do not represent independent replications.

Across the 223 classes, adaptive mean recall exceeded centralized in 81, tied in nine and trailed in 133. Against uniform it tied in 219 classes and trailed in four. The two-input model trailed the video-only model in 13 classes and the audio-only model in two, despite favorable overall results. Equal mean recall can mask different predictions.

Omitting any single class preserved the direction of all five overall comparisons on both metrics. The accuracy gap to centralized ranged from −1.86 to −1.64 points and the recall gap ranged from −5.53 to −5.27. Contrary to our expectation of weaker directional stability, the small accuracy deficit to uniform also persisted, ranging from −0.0196 to −0.0142 points. These ranges describe the fixed predictions only.

Run python3 fema-checks/sound/class_check.py from the repository root. The all-class rows include omission ranges. For each row, all paired differences, wins and losses are from the perspective of encrypted adaptive training relative to the named arm. The adaptive row is a self-comparison. Class counts refer to mean recall, while fit counts refer to top-one accuracy within the group. The CSV uses percentage points for differences. A separate SQL aggregation from per-fit counts reproduced all 36 subgroup scores to within 0.00000001 points.
