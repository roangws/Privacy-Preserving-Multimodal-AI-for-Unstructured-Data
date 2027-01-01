# What limits FEMA on the VGGSound subset?

Removing Gaussian noise raised mean top-one accuracy from **1.288% to 25.394%** on the same 548 test sources. We kept the two encoders, 223 outputs, clipping, ten clients and encrypted sums. The gain was 24.106 percentage points (paired 95% interval 23.723 to 24.488), positive for all 20 starts after averaging five rotations per start. The model without noise has no differential privacy guarantee. With zero noise the allocation rule has no effect.

The [plan](PLAN.md) preceded these 600 fits and followed the [earlier evaluation](../FINDINGS.md). The original adaptive and equal scores below come from that archive. Each new fit used the same preprocessing, training rows, initialization and 24 full-batch Adam steps as its archived counterpart. The test sources are disjoint from training but reused for diagnosis. The intervals measure variability over starts and noise draws on these fixed inputs. They do not quantify uncertainty over new sources.

| Training condition | Fitting accuracy | Internal accuracy | Separate test accuracy |
|---|---:|---:|---:|
| Adaptive, encrypted, multiplier 10 (archived) | — | 3.101% | 1.288% |
| Equal, encrypted, multiplier 10 (archived) | — | 2.937% | 1.254% |
| Most frequent calibration class (archived) | — | 3.291% | 1.642% |
| Clipped, encrypted, no noise | 60.535% | 48.459% | 25.394% |
| Clipped, direct sum, no noise | 60.535% | 48.459% | 25.398% |
| Ordinary training, no clipping or noise | 66.943% | 51.502% | 28.746% |
| Adaptive, direct sum, multiplier 10 | 3.231% | 3.096% | 1.210% |
| Adaptive, direct sum, multiplier 4 | 11.945% | 11.229% | 3.801% |
| Pooled, one equal-share draw, multiplier 10 | 14.079% | 13.244% | 4.529% |

## Why the model struggles

Each of ten clients independently adds Gaussian noise before summation. At fixed per-client scale the standard deviation in the sum grows by a factor of √10 relative to one draw. The multiplier-10 direct runs averaged only 3.23% even on their fitting rows. The estimated RMS noise norm was 32.46 times the clipped signal norm (mean of the 100 within-fit medians). Mean cosine similarity between the noisy update and the clipped signal was 0.031, close to perpendicular. At multiplier 4 the ratio fell to 12.95 and cosine rose to 0.077. These measurements use the direct controls and fresh draws. They do not reconstruct the original draws.

Removing encryption in the matched noise-free comparison changed test accuracy by +0.004 percentage points (95% interval −0.004 to +0.011). Removing clipping as well added 3.349 points. The noisy direct and encrypted fits use independent draws, so their difference alone cannot isolate encryption. Reducing the multiplier weakens privacy. Drawing once after pooling requires a trusted aggregation step. The diagnostics use unperturbed information and establish no combined privacy bound or advantage for adaptive allocation.

## Why the separate test is harder

In an exploratory follow-up, we repeated all 100 clipped direct fits without noise and matched every internal and external correct count. Examples with fewer than ten fitting rows for their class made up 8.58% of internal evaluations and 22.19% of the separate test, averaged over folds. Every external class had internal examples in each rotation.

Weighting internal accuracy for each class by its frequency in the separate test reduced the internal score from 48.46% to 36.71%. That accounts descriptively for about half of the gap to 25.40%. The remaining 11.31 points are unexplained. Class-specific estimates use few examples and the calculation depends on which set supplies the class accuracies. See [fold results](class_mix.csv). No model was selected or changed using this analysis.

## Verification

From the repository root, run `python3 fema-allocation/sound-noise/replay.py` to validate the [aggregate records](results/records.jsonl.gz), check the prior archive digest and recompute [accuracies](results/accuracy.csv), [paired differences](results/contrasts.csv) and [diagnostics](results/diagnostics.csv). The replay checks counts and arithmetic. Verifying training and regenerating the exploratory table require the authorized feature inputs.

To train again, follow the [local setup](../README.md) through the selection check with Python 3.12. Keep the same environment and private work directory. Run the following from the repository root.

    folder=fema-allocation/sound-noise
    for fold in 1 2 3 4 5
    do
        python3 -B "$folder/compare.py" "$SOUND_CACHE" "$work/test.npz" "$work/jobs-zero" "$fold" $(seq 106001 106020)
    done
    python3 -B "$folder/replay.py" "$work/zero-results" --export-from "$work/jobs-zero"
    python3 -B "$folder/class_mix.py" "$SOUND_CACHE" "$work/test.npz" --reference "$work/zero-results" > "$work/class_mix.csv"

Only resume identical configurations. Export to a new directory. Fresh noisy results will vary. The replay script reads the archived encrypted baselines. The training script stores only counts and summary diagnostics. No recordings, features, gradients, keys or per-example predictions are included.
