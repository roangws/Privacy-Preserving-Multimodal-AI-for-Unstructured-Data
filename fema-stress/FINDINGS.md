# FEMA stress checks, six complete blocks

## Primary result

Across 60 paired starts per task, the adaptive rule scored 37.80 versus 37.84 for equal allocation on movie micro-F1, and 2.90% versus 2.91% on sound accuracy. Neither planned interval establishes an advantage. This does not establish equivalence. The data, projections and evaluation records were reused. The differences below average five sound rotations within each initialization.

| Cumulative starts per task | Adaptive minus equal on movies (points, 95% t interval) | Adaptive minus equal on sound (percentage points, 95% t interval) |
|---|---:|---:|
| 40 | −0.02 (−0.35 to +0.32) | −0.04 (−0.20 to +0.13) |
| 50 | −0.04 (−0.34 to +0.26) | −0.02 (−0.17 to +0.14) |
| 60 | −0.04 (−0.31 to +0.22) | −0.01 (−0.14 to +0.13) |

Adaptive allocation won 29 of 60 comparisons on movies and 30 of 60 on sound. The 60-start bootstrap intervals include zero. For sound the mean difference changes sign when some rotations are left out. We retained the original comparisons and used the full planned sample regardless of interim outcomes.

## How much did four updates add?

The unprotected initializer scored 52.22 movie micro-F1 and 43.33% sound accuracy. From that same starting model, either rule added about 0.14 movie points and 0.05 sound percentage points. The intervals for the direct adaptive versus equal comparison include zero on both tasks.

| First condition minus second | Movie micro-F1 points [95% interval] | Sound percentage points [95% interval] | Movie thresholds lower / same / higher |
|---|---:|---:|---:|
| Four adaptive updates vs. calibration alone | +0.137 [+0.068, +0.206] | +0.053 [+0.028, +0.078] | 7/44/9 |
| Four equal updates vs. calibration alone | +0.136 [+0.071, +0.200] | +0.054 [+0.025, +0.083] | 10/44/6 |
| Four adaptive vs. four equal updates | +0.001 [-0.073, +0.075] | -0.001 [-0.033, +0.031] | 7/42/11 |
| Adaptive vs. equal from scratch | -0.044 [-0.305, +0.217] | -0.007 [-0.141, +0.128] | 12/28/20 |
| Smoothed vs. equal from scratch | -0.320 [-0.595, -0.045] | +0.097 [-0.048, +0.242] | 14/31/15 |

Each contrast includes all 60 paired initializations. The five sound rotations are averaged within each initialization. The paired t intervals describe variation in training on the same examples and are unadjusted for multiple comparisons. Smoothing reduced movie micro-F1 on average. It did not show a clear benefit on sound.

The calibration model used 24 unprotected steps on 1,500 movie labels or one sound calibration fold. The four encrypted steps used a new optimizer and the same conditional cost for one fit as the 24-step comparison from scratch. This calculation excludes the calibration records. See the [initial protocol](../fema-checks/rebuild/START.md) and [additional checks](README.md).

We checked movie thresholds retrospectively. Each model used a threshold chosen separately from 0.10 to 0.50 in steps of 0.05, with ties resolved toward the higher threshold. After calibration, all three models used the same 500 held-out calibration labels for threshold choice. From scratch, they used all 2,000. The last column compares the first condition's threshold with the second's. For example, the adaptive and equal thresholds differed in 18 of 60 four-step comparisons. In the separate five-start study, each rule changed the threshold in two of five runs relative to the initializer. We retained all pairs. The movie scores include threshold selection, so these results do not isolate the effect of weight changes at a common cutoff. Sound uses the highest-scoring class.

Run `python3 -B fema-stress/calibration.py` from the repository root to verify this table against the [stored contrasts](results/summary.csv) and aggregate counts. The records do not contain individual scores needed to repeat threshold selection or evaluate a different cutoff.

## How far did allocation move?

The adaptive rule could assign 35% to 65% of the two encoders’ combined weight to the first encoder (plot or audio). It stayed close to 50%. Across the 35 two-input fits in the original multiplier-10 comparison, neither encoder’s noise standard deviation departed from its equal-allocation value by more than 0.63%. This is a comparison of scales. The fits drew independent noise.

| Study and task | Updates after the first | First encoder weight (%) | Mean absolute distance from 50% (percentage points) | Largest relative change in either encoder SD (%) |
|---|---:|---:|---:|---:|
| Initial movie | 115 | 49.59–50.51 | 0.153 | 0.509 |
| Initial sound | 345 | 49.44–50.59 | 0.149 | 0.595 |
| Initial acted emotion | 345 | 49.39–50.60 | 0.165 | 0.620 |
| Additional movie | 1,380 | 49.34–50.73 | 0.168 | 0.736 |
| Additional sound | 6,900 | 49.28–50.74 | 0.155 | 0.750 |

Each fit started at equal shares. The table covers updates 2–24 of the adaptive arm, with five movie initializations and three per rotation for sound and acted emotion in the initial comparison. Additional runs used 60 starts per task and five rotations for sound. These are dependent steps within existing fits. The small changes limit conclusions about rules that would reallocate substantially more weight. The fixed 60/40 control changes the larger noise standard deviation by 11.80% relative to equal allocation.

Run `python3 -B fema-stress/shares.py` from the repository root. This retrospective audit checks the weights against all three recorded scales and the single-fit accounting. It prints the equal, fixed, smoothed and four-step calibration follow-ups separately where available. It excludes the unprotected calibration stage, native split learning, client sorting and omission, and other exploratory conditions. The step ledgers contain the applied weights and scales. They cannot independently reproduce the preceding gradient vectors or the actual noise draws.

## What did simulated omissions change?

The ten groups had unequal sizes. We sorted by sound class or first positive genre index, placing movies without a positive label last. We zeroed the clipped sums of groups 0 and 5 in step one, groups 1 and 6 in step two, and so on, repeating after five steps. Each group contributed its fitting signal in 19 or 20 of 24 steps. All ten still sent independent noise. These are scheduled omissions in a simulation. We did not measure network failures.

| Fitting records | Contributing records in the first five steps, repeated cyclically |
| ---: | --- |
| 11,000 movies | 9,600 / 9,200 / 8,800 / 8,400 / 8,000 |
| 4,229 sound clips | 3,692 / 3,537 / 3,382 / 3,230 / 3,075 |
| 4,230 sound clips | 3,692 / 3,538 / 3,384 / 3,230 / 3,076 |

We divided the noisy sum by the contributing record count, which ranged from 72.7% to 87.3% of the full count. For equal allocation, the standard deviation of each noise coordinate in the averaged update was therefore 1.15 to 1.38 times its value with full participation. Omissions changed both the label mix and the noise level. We cannot attribute a score difference to either effect alone.

Run `python3 fema-stress/participation.py` from the repository root to reconstruct the schedule from recorded group sizes, check noise scales and verify six paired estimates in the summary. Counts follow from the simulation code. The event logs contain the number of messages, not the number of contributing records. The label-based reassignment precludes applying the fixed-slot privacy bound to these runs.

## What changed under stress

- **Allocation.** Smoothing reduced movie micro-F1 by 0.32 points relative to equal allocation (−0.60 to −0.05) and changed sound accuracy by +0.10 points (−0.05 to +0.24). These are descriptive intervals among many contrasts.
- **Observer.** A single pooled noise draw improved on ten independent draws by 6.21 movie points and 10.63 sound points. This comparison requires an operator trusted to see unperturbed inputs. The difference cannot be attributed to the adaptive rule.
- **Initialization.** The unprotected calibration model scored 52.22 and 43.33. Four adaptive updates added only 0.14 and 0.05 points, respectively. The initial model accounts for most of the resulting score.
- **Inputs.** Shifting plots or posters separately reduced adaptive micro-F1 by 2.34 or 1.69 points. Even with intact inputs, the feature-free genre list beat adaptive FEMA on all 60 starts (39.44 versus 37.80). The corresponding sound baseline scored 3.29%, above adaptive FEMA on 50 of 60 rotation-averaged starts. Dependence on inputs alone does not imply useful performance.
- **Clients.** With label sorting, adaptive minus equal was −0.21 and −0.03 points. With rotating noise-only slots it was +0.12 and −0.04 points. All four intervals contain zero. When everyone contributes, sorting alone leaves the summed clipped signal unchanged at fixed weights. Apparent differences under full participation can reflect fresh noise. Reassignment by label is outside the fixed-slot guarantee.
- **Checks.** We verified 360 split and initialization combinations, 3,960 model conditions and 63,360 encrypted sums. The largest absolute discrepancy was below 5.71 × 10⁻⁸. The lower-loss AUC difference was +0.005 movie and −0.043 sound percentage points. Neither this diagnostic nor numerical agreement establishes confidentiality.

Per fixed split, the six eligible noisy training transcripts per start contribute a nominal 6 × 60 × 0.12 = 43.2 in rho under the stated observer and fixed-role assumptions. This excludes data-dependent grouping, unprotected calibration, scoring, diagnostics and other experiments. There is no combined privacy guarantee for the release.

[Full contrasts](results/summary.csv) · [Influence checks](results/influence.csv) · [Protocol](README.md) · [Verification](REPLAY.md)

## Interim observations retained for audit

## Block 1 of 6

The first ten paired initializations per task covered 60 seed and split combinations, 660 model conditions and 10,560 encrypted updates. All encrypted sums agreed with direct addition within 5.71 × 10⁻⁸. This checks numerical agreement only.

Adaptive minus equal allocation was +0.75 movie micro-F1 points (95% t interval −0.11 to +1.61) and −0.26 sound accuracy points (−0.69 to +0.17). The movie percentile bootstrap interval was narrower and excluded zero. The two interval methods disagree on that point, and the preselected t interval remains the primary summary. These are interim comparisons on reused data.

The pooled movie comparison gained 6.27 points over independent equal-share noise under a different trust assumption. Calibration alone scored 52.35 on movies. Four additional adaptive updates added 0.10 points on average. No conclusion about overall superiority follows from this block. All remaining blocks follow the original plan without parameter changes.

[All contrasts](results/summary.csv) · [Influence and input checks](results/influence.csv) · [Verification](REPLAY.md)

## Cumulative checks through blocks 2 and 3

Each line uses all completed initializations up to that point. The same five sound rotations contribute a single average per initialization. Intervals are the planned 95% paired t intervals, conditional on the existing evaluation records. They have no sequential stopping interpretation.

| Initializations per task | Movie micro-F1 difference (points) | Sound accuracy difference (percentage points) |
|---|---:|---:|
| 20 | +0.38 (−0.14 to +0.90) | −0.06 (−0.34 to +0.22) |
| 30 | +0.13 (−0.27 to +0.52) | −0.05 (−0.26 to +0.16) |

After 30 initializations, adaptive allocation outscored equal allocation 14 times on movies and 12 times on sound. Both bootstrap intervals now include zero. The first ten movie runs overstated the average gain seen so far. Smoothing, label sorting and rotating omissions yielded no clear advantage for either allocation rule. Data-dependent sorting lies outside the fixed-slot accounting argument.

The feature-free rule beat the adaptive model in all 30 movie comparisons. Shifting the first or second movie input reduced the model's mean score by 2.49 or 1.67 points, respectively. Predictions can depend on both inputs and still fall short of a fixed genre list. For sound, both shifts had estimated effects below 0.07 points and both intervals included zero.

Replacing ten independent draws with one pooled draw improved the mean over equal allocation by 6.20 points on movies and 10.65 on sound, with a change in who must be trusted. Four adaptive updates above the calibration model added just 0.16 and 0.05 points, respectively. These gains are incremental. Calibration uses unprotected examples.

The first three blocks cover 180 paired units, 1,980 model conditions and 31,680 encrypted steps. The largest absolute discrepancy remained below 5.71 × 10⁻⁸. Lower-loss ranking AUC changed by less than 0.01 percentage points on each task between adaptive and equal allocation. This single diagnostic does not establish protection against other observers.
