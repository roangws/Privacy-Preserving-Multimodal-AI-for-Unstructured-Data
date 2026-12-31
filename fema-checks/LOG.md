# FEMA verification log

The first table covers synthetic tests or consistency checks. Times are Pacific on 31 December 2026. The first three component studies use commit times. The integration entry uses the completion time. The comparison times mark local analysis stages subsequently added to Git. The [commit history](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commits/main/fema-checks/) preserves changes to code and records.

| Time | Check | Recorded outcome | Evidence |
|---|---|---|---|
| 09:19 | Encrypted addition | 72 sums within tolerance. All 12 paired uploads increased at each of two packing boundaries. | [Plan 051b40e](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/051b40edbb8643a69aa61e5ea3f16f766009c1f2) · [Results 9ec2e1a](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/9ec2e1a7890571e25eb353febe35fc4a68ef003f) · [Rows](data/aggregation.csv) |
| 09:39 | Gaussian accounting | 15 comparisons with hand calculations. All 69 invalid traces rejected. An omitted query reduced the cost at every tested order. | [Plan f8a789d](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/f8a789db2b22f92fb78d783efc766ffb718a535d) · [Results b7704ae](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/b7704ae63db98fe81db97b90c07c14b1a7e31c5e) · [Rows](data/accounting.csv) |
| 09:48 | Allocation comparison | 44 invalid inputs rejected. Checked fold pairing and selection timing, including across initializations. | [Checks](comparison/paired.py) |
| 09:59 | Scores and source groups | 12 invalid scoring inputs and 10 invalid assignment cases rejected. Unique row IDs alone missed a source split. | [Plan eac85d2](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/eac85d243914ec642da438d7267288f62eed59b7) · [Results e29fb9f](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/e29fb9fdd693d0f293e94d6d3279ca8921de6f48) · [Rows](data/scores.csv) |
| 10:09 | Full system versus centralized | 20 invalid inputs rejected. Checked the ratio of task means, signed gap, missing pairs, fold spread and zero denominators. | [Checks](comparison/primary.py) · [Test inventory](data/checks.csv) |
| 10:12 | Repository audit | Four CSV views checked against saved diagnostics and software tests. File checksums cover all published FEMA checks and the main overview. | [Verification code](audit.py) · [Checksums](SHA256SUMS) |
| 10:31 | Multi-round integration | 144 synthetic rounds within tolerance. No decision disagreements. A deliberately unweighted control diverged when client sizes differed. | [Plan e119056](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/commit/e11905601d02f59818da6d2222c238b9f13501da) · [Rounds](integration/rounds.csv) · [Report](integration/README.md) |

The accounting verifier initially used a version-specific Python option. Explicit length and finite-number checks replaced it before the recorded software package was committed. A repeat produced identical accounting diagnostics.

**Limit.** The checks validate software behavior and the internal consistency of the supplied diagnostics. The full three-task training records remain unavailable. No original performance, privacy or runtime claim can be validated from the files here.

## 10:35 Pacific · Real-feature study planned

[Fixed protocol](real/PROTOCOL.md). The cached plot features, poster features, labels and identifier arrays matched their prior integrity hashes. This new feasibility study is restricted to a subset of the training partition. Its measurements will be kept separate from the synthetic software tests and any historical claims.

## 10:36 Pacific · Stress controls specified

The [additional protocol](real/STRESS.md) adds missing inputs, unequal client sizes, an independent numerical derivative check and local traffic and timing comparisons. These were specified before loading the evaluation folds. The primary comparison is unchanged.

## 10:37 Pacific · Larger replication specified

The [disjoint replication plan](real/REPLICATION.md) fixes up to 10,000 additional training movies, five new initializations and a client distribution stress before any model outcomes were inspected.

## Real-feature results · 31 December 2026

- **3,000 movies.** [70 fits](real/small.csv) and 1,200 encrypted rounds. Adaptive micro-F1 was 48.895 versus 52.199 centralized. The adaptive gap versus uniform was +0.171 points and versus fixed was −0.274. No adaptive decisions changed with encryption. [Fold results](real/small-summary.csv)
- **10,000 additional movies.** [200 fits](real/large.csv) and 3,600 encrypted rounds. Adaptive scored 49.329 versus 54.154 centralized. Adaptive minus uniform was +0.002 points and adaptive minus fixed was −0.186. The latter was negative on all five folds. One adaptive label decision changed with encryption. [Fold results](real/large-summary.csv)
- **Stress results.** Missing plot features had the greater impact in both samples. Sample weighting with uneven clients reduced micro-F1 versus equal weighting. All derivative controls passed and all sums were below tolerance. [Measurements, timing, shared noise streams and limits](real/README.md)

These new estimates address a compact implementation on internal training splits only. No formal privacy or historical performance claim is established.

## Exploratory attribution plan

After observing the two samples, we specified [seven matched arms, per-genre checks and 5,000 paired movie resamples](real/ATTRIBUTION.md). The original results remain frozen.

## Seven-condition replay · 31 December 2026

[Exploratory results](real/REPLAY.md) after plan cd2e3e4. Across 175 fits the gap appeared at the noise and validation-threshold step (−4.82583 points). No gradient block crossed the clip bound. Encryption changed mean micro-F1 by −0.00035 points. Adaptive trailed centralized on 22 genre columns and tied at zero on one. Five of 125 previously measured micro-F1 scores changed slightly on replay. Aggregate checks include 4,025 per-genre rows and 5,000 paired resamples. [Contrasts and conditional percentiles](real/contrasts.csv)

## Fresh-movie protocol · 31 December 2026

[Fixed follow-up](real/FRESH.md) reserves all remaining eligible training movies for one evaluation. Fourteen conditions and 20 new seeds address threshold shifts, clipping, noise, allocation direction and single-input training. No official test access.

## Reserved movies · 31 December 2026

[Results following 4782d07](real/RESERVED.md). All five workers finished, with 280 fits and 4,320 encrypted rounds. On 2,519 additional evaluation movies the adaptive deficit was 4.977 micro-F1 points, increasing to 5.801 with the centralized threshold. Both inputs beat either single-input model across all 20 seeds. Uniform edged out adaptive by 0.006 points. Fixed 60/40 beat adaptive in 19 pairs. Halving noise gained 2.748 points, without equal privacy evidence. Tight clipping activated on every block and lowered the noisy score to 33.374. One adaptive decision changed with encryption. [All comparisons](real/fresh-summary.csv)

## Cross-partition similarity plan · 31 December 2026

[Fixed similarity screen](real/SIMILARITY.md) checks for potential dependence after exact filtering. The primary diagnostic counts reserved evaluation movies with a cosine similarity of at least 0.99 in either modality to any fitting or validation movie. No rescoring or reselection.

## Similarity across splits · 31 December 2026

[Screen following fac146e](real/SCREEN.md). Across 32,747,000 reserved-to-prior pairs, two reserved movies passed 0.99 in either modality. One poster matched a fitting example and one plot matched a validation example. At 0.95 the count was 149. No pair reached 0.95 in both modalities. The other two designs had no cross-block matches at 0.99. This cannot establish shared identity or quantify leakage. No rows or scores changed. [All counts](real/similarity.csv)

The [next aggregate-only sensitivity plan](real/BOUNDS.md) asks which contrast directions are robust to excluding flagged evaluation movies with fixed predictions.

## Sensitivity to evaluation exclusions · 31 December 2026

[Aggregate bounds following 9265321](real/bounds.csv). Holding models and thresholds fixed, dropping up to two evaluation movies leaves adaptive 4.50 to 5.50 micro-F1 points behind centralized training and ahead of each single-input model. The limits cannot settle the uniform and fixed comparisons. At the 0.95 screening cutoff all five directions are unresolved. No refitting or removal. [Method and limitations](real/SCREEN.md)

## Pooled preprocessing plan · 31 December 2026

[Fixed synthetic test](real/PROJECTION.md) separates the effect of changing validation or evaluation features from the effect of replacing one fitting example on the projected inputs of other clients. All 11 split layouts and both input widths are included. No movie data or labels are used.

## Fitting-only and cross-client preprocessing · 31 December 2026

[Results following a268263](real/OBSERVERS.md). In all 22 synthetic cases, validation and evaluation perturbations left fitting coordinates unchanged. Replacing one fitting row and refitting the pooled transform changed the projected geometry sampled from all nine other clients in each case. Freezing that transform eliminated those changes. The observer inventory distinguishes the program holding all inputs from the addition process and the public aggregate outputs. No privacy budget follows. [Measurements](real/projection.csv)

## Selection chronology plan · 31 December 2026

[Fixed synthetic cases](real/SELECTION.md) check validation-only threshold selection, both kinds of ties, evaluation score changes and the order of scoring in each fold or worker block. No new evaluation on real movies.

## Validation labels and scoring order · 31 December 2026

[Results following 4abf8c2](real/SELECTION-RESULTS.md). All 3,625 synthetic choices and 32,625 candidate scores agreed with exact fraction calculations. Changing only evaluation labels left 725 paired selections unchanged. Changing validation labels moved all 725. Both tie cases selected the largest maximizing candidate. Within each fold or worker block, all validation calls preceded scoring. The test does not verify historical runs or ordering across workers. [Diagnostics](real/selection.csv)

A second guarded run reproduced the 100 aggregate rows byte for byte.

## Independent reporting audit plan · 31 December 2026

[Reconciliation plan](real/RECONCILIATION.md). Rebuild the four fit grids from public aggregate counts and distinguish recorded encrypted steps from schedule-derived totals. Recalculate paired gaps, timing and traffic using separate code.

## Fit and cost reconciliation · 31 December 2026

[Audit following c461141](real/RECONCILIATION.md). Recomputed micro-F1 from aggregate counts for all 725 fit records. All paired contrasts checked against the summaries agreed at published precision. The 10,920 encrypted steps include 9,120 reported in fit counters and 1,800 inferred from 75 completed encrypted replay fits. The 5.89 large-sample timing ratio is a median of paired ratios. Traffic is a median of per-fit averages. All 14 altered inputs were rejected. [Four-grid totals](real/reconciliation.csv)

## Paired stability analysis plan · 31 December 2026

[Fixed analysis plan](real/STABILITY.md). Use the three published compact fit grids to measure the influence of deleting folds or initializations, changing score aggregation and excluding shared noise streams. The existing results are known. This is a post hoc sensitivity check with no new data or training.

## Paired sensitivity results · 31 December 2026

[Analysis following 848a92d](real/STABILITY.md) · [Twelve contrasts](real/stability.csv). Adaptive trailed centralized training in every paired comparison. On 10,000 movies the mean deficit was 4.83 points, 4.85 after removing the eight pairs sharing noise generator seeds with the smaller sample and 5.02 after removing both affected initializations across all folds. The tiny adaptive versus uniform difference changed sign under individual omissions on both larger and reserved comparisons. On reserved movies the two-input gains persisted under every single-seed omission. The analysis reused fixed aggregate counts. Deletion ranges cannot establish confidence limits, causal noise effects, equal privacy or independent replication.

## Fixed-work training time plan · 31 December 2026

[Counterbalanced timing plan](real/TIMING.md). Cross two synthetic fitting sizes with one or five concurrent fitting workers using the same training code, inputs and starting models for matched encrypted and clear comparisons. This tests the local measurement procedure only.

## Fixed-work time results · 31 December 2026

[Results following b1ea6a2](real/TIMING.md) · [Four conditions](real/timing-summary.csv). All 80 measured synthetic pairs completed. For 1,800 versus 6,000 fitting rows, median ratios were 10.50× versus 5.78× with one worker and 11.13× versus 5.55× with five. The ratio fell with fitting size in every matched comparison. Additional elapsed time was roughly 0.83–1.05 seconds per 24 steps across cell medians. These synthetic measurements include local transfers and checks, exclude setup and provide no network or historical estimate.

## VGGSound training-feature plan · 31 December 2026

[Fixed protocol](sound/PLAN.md). Before fitting, specify a source-disjoint five-fold comparison of nine conditions on paired VGGSound audio and video embeddings. The public shard and class frequencies were inspected. No official evaluation rows enter fitting or scoring. The new task is reported separately.

## Compact VGGSound evidence · 31 December 2026

[Results following 694b7be](sound/README.md) · [Summary](sound/summary.csv). The five source-disjoint training rotations included 7,049 videos from 223 classes and 135 fits. Adaptive encrypted top-1 accuracy was 50.95% versus 52.67% centralized and 50.97% uniform. Both inputs beat either single-input control in all 15 pairs. Clear and encrypted adaptive predictions agreed across 21,147 repeated decisions. The public feature shard is a selected subset. No original accuracy or privacy claim is validated.

A [separate artificial-session plan](sound/README.md#iemocap-engineering-check-plan) covers input alignment and session separation without accessing licensed participant data.

## Artificial emotion-task input checks · 31 December 2026

[Checks following 0e1c21c](sound/README.md#artificial-session-results). Five artificial session rotations kept invented speakers apart. Twelve malformed inputs and a separate nonfinite fixture were rejected. Nine training paths completed on one artificial split. No licensed IEMOCAP inputs or emotion performance estimates were used.

## Sound class frequency and sensitivity · 31 December 2026

[Post hoc analysis](sound/CLASS-CHECK.md) · [Full contrasts](sound/class-check.csv). Using the 135 existing fits, encrypted adaptive accuracy trailed centralized by 13.89 points in 67 classes with 10–19 sources each and led by 2.90 in 48 classes with at least 40. The directions held in every paired fit in these two groups. Uniform showed a similar pattern. Omitting one class at a time did not reverse any overall contrast on either metric. All 36 subgroup scores matched an independent SQL calculation. This analysis does not establish causation, performance on excluded classes or new independent evidence.

## New per-record comparison · 31 December 2026

[Plan 77a8062 and results](rebuild/README.md). Completed 180 fits. The stricter matched single-fit bound gave 37.76 micro-F1 on movies and 3.24% accuracy on sound for encrypted adaptive training, below 53.61 and 51.41% centralized. Loss-based membership AUC moved toward 50% on both tasks. The independent accountant checked 10,080 Gaussian blocks. Results concern fixed fitting slots and ideal arithmetic, without protection for the whole experiment or its operator. The [exploratory follow-up](rebuild/START.md) will compare private updates with a separate calibration model.

## Separating initialization from private updates · 31 December 2026

[Follow-up to 0688266](rebuild/START.md). Across 100 comparisons with calibration-only controls, encrypted adaptive updates added 0.350 movie points and 0.009 sound points. Movie gains held across five seeds. Only two of five sound fold means improved. Calibration inputs and labels are outside the single-fit bound. The accountant matched all 720 additional block events. This is exploratory evidence on reused internal examples.

## Paired membership ranking audit · 31 December 2026

[All 38 contrasts](rebuild/RANKS.md) reuse 280 existing records. At the stricter bound, adaptive training lowered the membership ranking AUC relative to unperturbed centralized training in all five paired units on both tasks. The adaptive versus uniform direction could reverse after a single omission. Calibration-only ranking was 50.228% on movies and 49.972% on sound even before either set entered training. All 1,521 artificial tie and ordering checks passed. This is a post hoc sensitivity check of one observer, without evidence of general resistance to inference.

## Fixed calibration and record replacement · 31 December 2026

[New synthetic test](rebuild/PROJECTION.md). Sixty single-record substitutions left the other nine clients unchanged in the new fixed-calibration procedure. A calibration substitution affected all ten clients in each of six layouts. The largest measured block change for fitting substitutions was 0.41009 against the unchanged analytical bound of 0.5. Each sound source serves as calibration data in one rotation, so the per-fit bound cannot cover all rotations together. These artificial checks exercise code and supply no new task score.

## Communication in the matched experiments · 31 December 2026

[Payload audit](rebuild/PAYLOAD.md) reconciled all 280 records. In the 24-step encrypted adaptive comparison at the stricter bound, median combined uploads and one aggregate reply totaled 87.48 MB per movie fit and 262.46 MB per sound fit. Four-step fits used 14.58 and 43.74 MB. The fit counters cover 2,560 encrypted updates. These are serialized payloads in a local simulation. The schedule comparison gives no network latency, matched runtime or speedup estimate.

## Prospective release inventory · 31 December 2026

[Design arithmetic only](rebuild/RELEASE.md). A possible future comparison without private calibration would require accounting for eight fits and two noisy evaluation releases per slot. Keeping the original single-fit noise multiplier would give a composed rho upper bound of 0.98 under that design. A training multiplier of approximately 30.984 plus the specified count noise meets the hypothetical 0.12 target. All 50 independent arithmetic comparisons and 26 rejection checks passed. No new performance estimate or joint guarantee for the completed studies follows from this calculation.

## CREMA-D scripted emotion · 31 December 2026

[Code and study design](crema/README.md) · [All scores](crema/out/summary.csv) · [Per-fit records](crema/out/fits.csv)

The local input check retained 7,360 clips from 91 actors, with separate actors for training, calibration and testing in every rotation. Across 105 fits the encrypted adaptive condition trailed uniform allocation by 0.398 macro-F1 points (paired SD 0.898, two wins in five rotations). Accuracy favored adaptive allocation by 0.513 percentage points. Combining modalities raised macro-F1 by 0.889 points over audio alone and 7.628 over video alone. Centralized training led adaptive training in all five rotations.

Both CSV files were rebuilt from the saved counts and local split records and matched byte for byte. The independent accountant checked 5,400 Gaussian block events. The maximum coordinate error in 1,440 encrypted sums was below 4.67 × 10⁻⁸. The conditional bound covers one noisy fit and a single training clip. This study does not reproduce IEMOCAP or provide a joint privacy bound.
