# Privacy-preserving multimodal AI for unstructured data

**FEMA** is the Federated Encrypted Multimodal Architecture. Its central question is how much predictive utility a model retains when participants train locally, add noise to gradients and aggregate encrypted updates. The evaluation also needs to establish what each observer can learn and how much computation and communication the protections add.

[Verification log](fema-checks/LOG.md) · [Data and column definitions](fema-checks/data/README.md) · [All component checks](fema-checks/README.md)

## Why did sound accuracy fall?

[Matched training controls and frozen classifiers](fema-allocation/SYNTHESIS.md) · [Training table](fema-allocation/sound-controls.csv) · [Frozen scores](fema-allocation/frozen-scores.csv)

On 548 VGGSound test sources, removing training noise raised accuracy by 24.106 percentage points. Switching from encrypted to direct addition without noise changed accuracy by 0.004 points. Adaptive allocation showed no reliable gain over equal allocation. A separate frozen joint classifier reached 46.17% versus 43.61% for video alone (adjusted p = 0.0865). This comparison does not establish a benefit from FEMA training.

## How does FEMA compare with a recent multimodal split-learning system?

[Cross-framework comparison](fema-comparison/README.md) · [100 allocation follow-up fits and timing checks](fema-followup/README.md)

The new comparison adds 80 fits and 100 diagnostic repeats on movie and sound data. We implemented the full single-task split procedure and separately compared networks under the same idealized training bound. A feature-free rule scored 39.44 movie micro-F1. All ten repeats of the shared alternative assigned one genre set to every movie within each fit. The compact model varied its predictions but did not beat the constant rule on average. These results limit what a higher aggregate score can establish. The original split protocol has no verified matching budget.

## How much utility remains at a matched privacy bound?

[New 180-fit comparison](fema-checks/rebuild/README.md) · [Aggregate results](fema-checks/rebuild/summary.csv) · [Privacy calculation](fema-checks/rebuild/PROTOCOL.md)

At a per-fit upper bound of 2.696 for epsilon with delta 0.000001, encrypted adaptive training scored 37.76 movie micro-F1 and 3.24% sound accuracy. Both fell below the matched centralized controls. The bound applies to one idealized fit with fixed calibration data. It excludes the operator, study-wide release and membership diagnostics. Earlier feasibility results below use a different mechanism.

[Calibration-only controls](fema-checks/rebuild/START.md) showed that most performance came from initial training on separate, unprotected examples. Four encrypted adaptive updates added 0.35 movie points and 0.01 sound points on average. Only two of five sound fold means improved.

## Evidence for the article

The repository supports compact implementations for MM-IMDb, VGGSound and CREMA-D and their controls. The [training code](fema-checks/real/study.py), [dependencies](fema-checks/real/requirements.txt) and [fixed design](fema-checks/real/PROTOCOL.md) define the movie study. The tables below can be checked offline from aggregate counts. No redistribution of movies or participant records is implied.

| Question | Code or protocol | Evidence |
|---|---|---|
| How much utility was retained? | [Fit audit](fema-checks/real/reconcile.py) | [Three samples and the replay](fema-checks/real/reconciliation.csv) |
| Does using both inputs help? | [Reserved comparison](fema-checks/real/FRESH.md) | [All conditions](fema-checks/real/fresh-summary.csv) |
| Does adaptive allocation help consistently? | [Omission checks](fema-checks/real/STABILITY.md) | [Twelve comparisons](fema-checks/real/stability.csv) |
| What does the simulator reveal? | [Observer inventory](fema-checks/real/OBSERVERS.md) | [Synthetic projection checks](fema-checks/real/projection.csv) |
| How does workload affect local timing? | [Synthetic timing design](fema-checks/real/TIMING.md) | [Four conditions](fema-checks/real/timing-summary.csv) |

The original three-task training records, per-run privacy accounts and underlying participant data are outside this evidence base. The simulator does not establish protection in deployment.

## Scripted emotion from audio and video

[CREMA-D study and reproduction instructions](fema-checks/crema/README.md) · [Summary](fema-checks/crema/out/summary.csv) · [105 fits](fema-checks/crema/out/fits.csv)

Across 7,360 clips from 91 actors, encrypted adaptive training scored 26.67 macro-F1 versus 27.07 for uniform allocation. Adaptive training led in two of five held-out groups. Accuracy favored adaptive training by 0.51 percentage points. This new experiment uses scripted labels and a different dataset from IEMOCAP.

## Sound events from audio and video

[New VGGSound study](fema-checks/sound/README.md) · [Protocol](fema-checks/sound/PLAN.md) · [Scores and fold gaps](fema-checks/sound/summary.csv) · [135 fit records](fema-checks/sound/fits.csv)

On 7,049 training sources in 223 classes, encrypted adaptive top-1 accuracy reached 50.95% versus 52.67% centralized, 25.77% audio alone and 35.52% video alone. This uses a selected training shard and a single-label metric. Do not pool it with movie micro-F1. Neither experiment establishes a privacy guarantee.

[Accuracy by class frequency](fema-checks/sound/CLASS-CHECK.md) shows a reversal within this sample. Relative to centralized training, encrypted adaptive accuracy was 13.89 points lower for classes with 10–19 videos and 2.90 points higher for classes with at least 40. Uniform allocation showed a similar pattern. This exploratory comparison reuses the same predictions.

## Movie genres from plots and posters

[Independent check of 725 fit records](fema-checks/real/RECONCILIATION.md) · [Scores, step counts, timing and traffic](fema-checks/real/reconciliation.csv). The estimated 10,920 encrypted steps comprise 9,120 reported in fit counters and 1,800 inferred from the replay schedule.

**[Fresh comparison on 2,519 reserved movies](fema-checks/real/RESERVED.md)** · [All 14 conditions](fema-checks/real/fresh-summary.csv). Both inputs beat either single-input control in all 20 seeds. Adaptive scored 48.97 micro-F1 versus 53.95 centralized. The loss persisted at a common decision threshold. Reducing noise helped, with no evidence of equivalent privacy.

[Split similarity screen](fema-checks/real/SCREEN.md) found two reserved movies with a plot or poster cosine similarity of at least 0.99 to a fitting or validation movie. Shared film identity remains unknown. With predictions fixed, excluding any two evaluation movies preserves the mean deficit to centralized training and the gains over single-input controls.

**Real-data check.** On 10,000 MM-IMDb training movies, compact encrypted adaptive FEMA scored 49.33 micro-F1 versus 54.15 centralized, 49.33 uniform and 49.52 fixed allocation. Adaptive training retained 91.09% of centralized micro-F1 and trailed fixed allocation in all five folds. One label decision changed in 1,150,000 comparisons with matched clear aggregation.

[Read both samples and limitations](fema-checks/real/README.md) · [3,000-movie data](fema-checks/real/small-summary.csv) · [10,000-movie data](fema-checks/real/large-summary.csv)

These are new internal checks on frozen features with simulated clients and reproducible noise. They establish no privacy guarantee. **Original full-model results remain unverified.** No original fold predictions, training logs or per-run privacy guarantees are available here.

| Check | What was verified | Inspect the data |
|---|---|---|
| Threshold selection | Across 725 paired synthetic checks, only the validation label change moved the chosen thresholds. All ties favored the larger threshold. | [Scoring order and controls](fema-checks/real/SELECTION-RESULTS.md) · [Data](fema-checks/real/selection.csv) |
| Pooled preprocessing | In 22 synthetic cases, changing validation or evaluation inputs left fitting coordinates unchanged. Replacing one fitting row affected all nine other clients after refitting. | [Observer roles and limits](fema-checks/real/OBSERVERS.md) · [Data](fema-checks/real/projection.csv) |
| Multi-round integration | 144 synthetic rounds across 24 paired trajectories. No decision differences between encrypted and clear updates. | [Round data](fema-checks/integration/rounds.csv) · [Controls and limits](fema-checks/integration/README.md) |
| Full FEMA versus centralized | Pairing, test chronology, percentage-point gap and retention. All 20 invalid cases were rejected. | [Test log](fema-checks/data/checks.csv) · [Calculation](fema-checks/comparison/README.md) |
| Adaptive versus uniform allocation | Pairing, matching of declared conditions and separate fold and initialization variability. All 44 invalid cases were rejected. | [Test code](fema-checks/comparison/paired.py) |
| Scoring and source groups | A row-only check missed a split source. Group-aware checks caught it. | [Scores](fema-checks/data/scores.csv) · [Control results](fema-checks/evaluation/diagnostics.json) |
| Release accounting | Three public schedules agreed with hand calculations at five orders. Omitting a release reduced every bound. | [15 comparisons](fema-checks/data/accounting.csv) · [Protocol](fema-checks/accounting/PROTOCOL.md) |
| Encrypted aggregation | All 72 sums met the specified tolerance. Crossing a packing boundary increased upload size. | [72 measurements](fema-checks/data/aggregation.csv) · [Summary](fema-checks/RESULTS.md) |

[What explains the gap?](fema-checks/real/REPLAY.md) A seven-condition replay placed the loss at the noise and threshold-selection step. Clipping never activated. Adaptive F1 was lower than centralized F1 for 22 of 23 genres. The replay reused the 10,000 movies.

## Evidence needed to reproduce the original evaluation

FEMA combines modality-specific encoders, cross-modal attention, adaptive noise and encrypted aggregation. Compare each task against a matched centralized model using identical evaluation units and a fixed scoring rule. Assess privacy and resource cost separately.

| Task | Inputs and outcome | Records needed |
|---|---|---|
| MM-IMDb | Plot and poster, multilabel genre prediction | Film groups, labels, thresholds and paired scores |
| VGGSound | Audio and video, sound-event classification | Available clips, source groups and scoring rules |
| IEMOCAP | Multimodal emotion recognition | Modality selection, emotion mapping and speaker or session splits |

## Verify locally

From the repository root with Python 3.12, run the following standard-library command. It checks the saved measurements, reruns the synthetic scoring and comparison fixtures, and verifies the CSVs and file digests without downloading data or training a model.

~~~sh
python3 fema-checks/audit.py
~~~

The [component protocols](fema-checks/README.md) explain how to repeat the numerical experiments with their pinned dependencies. The [separate pilot archive](local-pilot/README.md) has a different model and scope. Its scores are excluded from FEMA.

## Code reuse

Original FEMA research software is available under the [MIT license](LICENSE). See [scope and exclusions](CODE-LICENSING.md) for third-party materials and datasets.
