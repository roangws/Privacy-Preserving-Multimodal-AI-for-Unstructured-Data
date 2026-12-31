# Synthetic check of threshold selection and scoring order

## Question and expectation

B31, B34 and B35. Does the compact implementation choose the threshold on validation labels alone, break ties toward the larger threshold and finish the grid before evaluation scoring? Changing only evaluation labels should change evaluation scores without changing any selected threshold. Changing only validation labels should move the selected threshold on deliberately separable examples. This test covers selection logic in the current source. It cannot establish the chronology of historical runs.

## Fixed inputs and instrumentation

Use artificial row numbers, 23 binary labels and model outputs separated from threshold boundaries. Use the full small and large five-fold layouts, all five replay folds and all five reserved-study seed blocks with their original row counts, seeds and conditions. Replace feature projection with a row tracer, model fitting with deterministic logits and unrelated derivative and resampling computations with placeholders. Keep the actual study, replay and reserved driver loops, threshold selection, score function and export logic. Run one worker at a time. Each fold or worker block is a separate selection scope. Do not claim ordering across parallel workers.

Set synthetic column probabilities to 0.075, 0.125, 0.175, 0.225, 0.375, 0.425, 0.475 and 0.525, repeating in order to fill 23 columns. Alternate an offset of zero or 0.05 by fit position for validation and evaluation outputs. Set labels using the original probabilities. Low means positive from 0.15 up, high from 0.40 up, plateau from 0.25 up and empty means no positives. The five validation / evaluation cases are low / high, low / low, high / low, plateau / high and empty / high. Keep fitting labels fixed. Use an independent exact fraction calculation on integer probabilities to check each candidate and tie, each exported primary micro-F1 and the reserved common threshold scores.

Verify row membership for projection and fitting, validation inputs, nine candidate score calls per fit in ascending steps of 0.05 from 0.10 to 0.50, then evaluation scoring and exported thresholds. Check that the low / high and low / low selections agree and their evaluation scores differ. Low / low and high / low must give distinct thresholds. Deliberately select on evaluation instead of validation for low / high, choose the smallest tied candidate for plateau and empty, and simulate scoring before the last validation call. Require every such control to be rejected.

## Boundaries

Use the pinned real-study environment with only synthetic fixtures, no cache reads, no model training, no encryption, no real scoring and no changes to existing estimates. One CPU thread, normal AC, thermal, disk and memory guards. Stop on any mismatch, nonfinite input or unexpected row set. Preserve any failure. Worker timeout 235 seconds, external cap 240 seconds, finish by 13:40 Pacific on 31 December 2026. Publish aggregate diagnostics and code only.
