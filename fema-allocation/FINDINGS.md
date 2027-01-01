# Does stronger adaptation improve prediction?

**Subtracting expected noise energy made the allocation move more, but the prespecified sound test showed no reliable accuracy gain.** The corrected rule averaged 1.228% accuracy and equal allocation averaged 1.254%. The difference was −0.026 percentage points (95% interval −0.244 to +0.192). The lower endpoint did not exceed zero as required by the [plan](PLAN.md). The interval allows small gains and losses.

## Held-out sound test

We evaluated 548 distinct sources from the official VGGSound test split. The [selection](selection.json) started with 742 clips from 720 sources. We excluded 172 sources with labels outside the 223 training classes. The remaining sources represented 202 classes. Predictions still used 223 outputs. Exact vectors and source IDs were disjoint from the retained training pool. Prior use in feature pretraining is unknown.

| Rule at multiplier 10 | Mean accuracy | Corrected minus this rule, percentage points (95% interval) | Corrected wins / ties / losses |
|---|---:|---:|---:|
| Equal | 1.254% | −0.026 (−0.244 to +0.192) | 9 / 1 / 10 |
| Original adaptive | 1.288% | −0.060 (−0.244 to +0.124) | 9 / 2 / 9 |
| Corrected | 1.228% | Reference | — |
| Most frequent class | 1.642% | −0.414 (−0.539 to −0.289) | 0 / 0 / 20 |

The constant rule selected the most frequent calibration class. The fitting sets gave the same class in every rotation. It classified 9 of 548 sources correctly. All three trained rules had lower mean accuracy. We scored the same 548 examples for each model. We averaged five rotations within each of 20 paired initializations and used a two-sided t interval over the 20 differences. These intervals describe training variability on the selected sample. They do not quantify uncertainty across new source populations.

## What changed inside FEMA?

At multiplier 10, the original first-encoder share deviated from 50% by an average of 0.159 percentage points on movies and 0.151 on sound. The correction increased these distances to **3.351 and 8.713 points** across steps 2–24. It subtracts expected noise energy from the allocation statistic only. The updates retain all the added noise. Clipping negative energy estimates to zero can amplify random fluctuations.

All comparisons below are exploratory. They reuse the earlier internal records. Movie scores are micro-F1 points on a 0–100 scale and sound scores are accuracy percentage points. Differences are paired, left minus right. Intervals are unadjusted for multiple comparisons.

### Noise level

| Multiplier | Corrected minus equal, movies (95% interval) | Corrected minus equal, sound (95% interval) |
|---:|---:|---:|
| 4 | −0.238 (−0.563 to +0.087) | −0.145 (−0.449 to +0.159) |
| 6 | +0.242 (−0.126 to +0.609) | +0.008 (−0.272 to +0.288) |
| 8 | +0.229 (−0.207 to +0.666) | +0.112 (−0.168 to +0.392) |
| 10 | +0.367 (−0.207 to +0.940) | +0.060 (−0.293 to +0.412) |

Neither adaptive rule showed a clear advantage over equal allocation at any of the four matched noise levels with intact inputs. At 10, the corrected rule trailed a constant genre list by 1.526 movie points and the frequent class by 0.294 sound points. The corrected models produced different predictions across examples in every intact fit at 10.

### Missing training inputs

The model saw intact inputs during evaluation. The share columns show how masking changed the corrected rule's mean allocation to the first encoder relative to intact training. Score columns compare corrected and equal under the same mask.

| Mask applied at multiplier 10 | Plot share change | Movie score difference | Audio share change | Sound score difference |
|---|---:|---:|---:|---:|
| First input, half the rows | +1.508 | +0.443 | −0.767 | −0.087 |
| First input, all rows | +3.286 | −0.055 | −0.444 | +0.097 |
| Second input, half the rows | −1.869 | −0.186 | +0.090 | +0.323 |
| Second input, all rows | −4.203 | −0.077 | −0.575 | −0.007 |

The movie rule gave **more** weight to the input that was missing. Masking all plots increased the plot share, and masking all posters increased the poster share. This limits the interpretation of gradient magnitude as a measure of input quality.

Two exploratory improvements warrant caution. With half the plots missing, the +0.443 interval was +0.064 to +0.823. Applying the equal model's cutoff to both models reduced the difference to +0.130 (−0.265 to +0.526). With half the videos missing, the sound difference was +0.323 (+0.058 to +0.587). With all videos missing, the corrected model fell 0.284 points below the original adaptive rule (−0.492 to −0.077). The partial-mask gains did not persist under full masking.

### Random, stronger and fixed rules

At multiplier 10, corrected minus random was +0.081 on movies and −0.009 on sound. Tripling the original gain increased average share movement to 0.523 and 0.491 points. Its score differences from equal were +0.060 and +0.096. A fixed 60/40 split gave +0.242 and +0.123, and the reverse split gave +0.187 and +0.050. All these paired intervals included zero. Random shares moved 15 points by design, so that control tests a particular random schedule.

### Comparison with prior runs

| Original adaptive minus equal, internal records at 10 | Movies | Sound |
|---|---:|---:|
| [Earlier 60 starts](../fema-stress/FINDINGS.md) | −0.044 | −0.007 |
| [Earlier ten starts](../fema-secondary/FINDINGS.md) | −0.507 | +0.130 |
| Current 20 starts | +0.264 | +0.164 |

All six [intervals](results/previous.csv) included zero. The signs changed across series. We kept the three series separate. Only the new sound subset above supplies a separate test sample. We made no fresh movie holdout claim.

## Verification and scope

The 120 jobs covered 3,360 fits and 80,640 encrypted sums. During fitting, the code checked per-example block clipping at 0.25 and compared every decrypted sum with direct summation. Maximum absolute discrepancy was below 5.67 × 10⁻⁸. The [replay](README.md) checks the aggregate records and recomputes [347 comparisons](results/contrasts.csv) from the [compressed records](results/records.jsonl.gz). It cannot recover the original gradients.

At multiplier 10, a single 24-step fit has idealized training cost ρ = 0.12 and ε ≤ 2.696 at δ = 10⁻⁶ for one fixed fitting slot. Adding the [conditional training costs](results/accounting.csv) for this series gives ρ = 121.85 for a movie fitting slot and 365.55 for a sound source's three fitting rotations. These figures exclude other experiments, calibration, evaluation, and the local operator. They do not cover the combined release. Numerical agreement of encrypted sums does not establish confidentiality.
