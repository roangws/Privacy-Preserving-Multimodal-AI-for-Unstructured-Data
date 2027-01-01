# Conditional training costs across the FEMA experiments

This post hoc audit combines the **training messages only** for each fixed split. It is a sensitivity calculation under an ideal Gaussian model. The empirical study and its public artifacts have no corresponding overall privacy guarantee. The cost unit here is rho in zero-concentrated differential privacy. It differs from epsilon.

## Which observer and neighboring data?

Replace both modalities and the target of one record in one fixed fitting slot. Fix cohort selection, membership of every split, preprocessing outside the fit, calibration, vocabulary, client slots, evaluation examples, model choice and schedule. A replacement can change one client's update at a step conditional on earlier perturbed outputs. The calculation allows an observer to receive all included perturbed client updates and, for pooled training, only the perturbed pooled update. The party making the pooled draw must be trusted with the unperturbed sum. A local operator with raw input access has greater visibility than this observer.

For a block clipped per record at radius C with pre-normalization Gaussian coordinate scale s, the replacement sensitivity is at most 2C. Add 2(C/s)² across active blocks and steps. For a single joint clipping radius, count that vector once. The common normalization cancels in the ratio. Ten simultaneous client messages do not multiply this cost by ten because the neighboring pair differs at one fixed slot. No subsampling or masking amplification is taken. The rule selecting a share is allowed to depend on earlier perturbed messages. These assumptions do not certify a finite-precision implementation.

## Accounting by split

| Included training messages | Movie split | One sound rotation | One emotion rotation |
|---|---:|---:|---:|
| Base, allocation extension, matched network and warm updates | 18.708333… | 11.225 | 1.800 |
| Additional diagnostic fits under shared training | 3.600 | 1.080 | — |
| Sixty-start sensitivity checks with fixed slots | 43.200 | 43.200 | — |
| Ten-start mechanism checks | 10.800 | 10.800 | — |
| **Combined nominal rho** | **76.308333…** | **66.305** | **1.800** |
| Of which trusted pooled terms | 8.400 | 7.920 | 0 |

For movies and sound, the first row has five fits at 0.12 and two at 0.75 in the main comparison, two at 1/3 and two at 0.1875 plus a static split at 0.12, one matched comparison at 0.12 and three four-step warm updates at 0.12 each. The sum is 449/120 per initialization, repeated five times for movies and three times per sound rotation. Emotion has five noisy conditions at 0.12 across three starts. The diagnostic comparison has three eligible fits per start. The two later extensions include six and nine eligible fits per start respectively. The displayed totals use unrounded contributions. Pooled terms are already included in the combined row.

A sound source or emotion clip takes a fitting role in three rotations, then also appears in unprotected calibration and evaluation roles. Multiplying the fixed-role number by three would miss the dependence of fitted projections, initializers and diagnostics on those other roles. No actor-level guarantee follows from holding actors apart within a rotation.

The calculation excludes initial feasibility work, unprotected controls, the separate split-learning protocol, label-dependent client reassignment, data-dependent model selection, operator access, timing, direct loss scores and released diagnostic counts. The zero-gradient placebo consumes no fitting records for its updates. Its calibration and subsequent evaluation still use data. We do not infer a release-wide privacy bound from this partial accounting.

## Recompute

From the repository root, or from base/ inside the reproducibility archive, run

    python3 -B fema-secondary/composition.py
    python3 -B fema-secondary/test_composition.py

The first command reconstructs the [split totals](composition.csv) from the stored event scales and clip radii, checks all expected runs and step numbers, and compares them with the schedule. It normalizes rotation numbering to start at one. It counts each experimental fit once, including where its output supplies more than one table. The second checks rejection of duplicate or missing steps, incorrect costs and out-of-plan arms. The tests rely on the original experimental assumptions and cannot establish them from stored counts.
