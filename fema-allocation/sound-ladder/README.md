# Stronger starting models for the FEMA sound comparison

[Plan fixed before fitting](PLAN.md) · [Accuracy](results/accuracy.csv) · [Paired differences](results/contrasts.csv) · [Previous sound results](results/history.csv)

## First stage, before adding noise

All 400 planned baseline fits finished. On the reused 548-source test, retaining more feature dimensions and changing the scaling raised centralized accuracy from 28.75% to 31.43%. Adding the fixed classifier raised it further to 42.52%. The classifier alone already achieved 39.34%. Its labels came from a separate, unprotected calibration fold. This distinction matters when measuring what training adds.

| Method | Internal accuracy | Separate test accuracy |
|---|---:|---:|
| Earlier model, ordinary training | 51.50% | 28.75% |
| Earlier model, clipping and encrypted sums | 48.46% | 25.39% |
| More features, ordinary training | 54.93% | 31.43% |
| More features, clipping and encrypted sums | 51.92% | 27.81% |
| Calibration classifier alone | 63.65% | 39.34% |
| More features plus classifier, ordinary training | 66.87% | 42.52% |
| More features plus classifier, clipping and encrypted sums | 65.51% | 40.32% |

With clipping and encryption, the model with the fixed classifier gained 0.97 percentage points over the classifier alone (95% interval 0.68 to 1.27). These runs use zero noise and provide no differential privacy guarantee. No conclusion about adaptive allocation follows from these scores. The separate test is reused for diagnosis. Intervals describe variation over starts on these data. Scores average five rotations within each of twenty starts.

## Reading the comparisons

The name wide denotes the 96-component version, plus adds the fixed classifier, ridge is the classifier alone and zero denotes the clipped encrypted baseline. Central uses ordinary gradients. At each positive multiplier equal and adaptive refer to the original allocation rules. Prediction counts measure the number of different output classes used.

The history table separates fitting, internal and external scores. It includes earlier feasibility, rebuilt, calibration, split-learning, extension, stress, secondary, allocation and noise-control series. Some rows are repeated references. Perturbed inputs, different mechanisms and different starts are kept separate. Only the archived matched controls enter paired differences. Movie micro-F1, emotion tasks and unverifiable historical claims cannot serve as estimates of sound accuracy.

## Reproduction

From the repository root, verify this stage using Python 3.12 and the aggregate archives.

    python3 -B fema-allocation/sound-ladder/replay.py --through zero

To retrain, follow the [setup and holdout screen](../README.md) through the selection check. Keep the same environment and private work directory. The following commands include the subsequent noise levels. Run on authorized inputs only.

    folder=fema-allocation/sound-ladder
    for m in zero 0.25 1 2 4 6 8 10
    do
        for fold in 1 2 3 4 5
        do
            python3 -B "$folder/train_ladder.py" "$SOUND_CACHE" "$work/test.npz" "$work/ladder" "$m" "$fold" $(seq 106001 106020)
        done
    done
    python3 -B "$folder/replay.py" "$work/output" --export-from "$work/ladder"
    python3 -B "$folder/replay.py" "$work/output"

The verifier checks the complete grid through the chosen level, counts, dimensions, share transitions, scales, conditional cost and sum discrepancies. Event columns are first share, three noise scales, two perturbed encoder energies and maximum absolute sum discrepancy. The two energy entries are masked to zero in the zero-noise case. Each score is a pair of correct and distinct counts. Replay verifies summaries from the aggregate records. Retraining uses independent noise draws. Resume only identical configurations, and export into a new directory.
