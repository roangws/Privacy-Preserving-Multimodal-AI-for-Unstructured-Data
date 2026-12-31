# Fresh-movie comparison fixed before the remaining evaluations

## Scope and hypotheses

Following the [exploratory replay](REPLAY.md), check whether the encrypted adaptive deficit persists on previously unused evaluation movies (B31, B34, B35, B40), whether the deficit remains at a common decision threshold and how trained single-input controls compare (B41). Expect the largest drop to coincide with perturbation, a smaller gap with reduced artificial noise and little advantage from adaptive allocation over uniform. Test the direction of the fixed split in both directions. Stress active clipping deliberately because it never activated in the earlier comparison. These are new internal comparisons of a compact implementation. Do not choose a preferred policy based on these evaluations.

## Sample and fixed design

Use the original four verified arrays and the same permutation and exact duplicate filter as [the first plan](PROTOCOL.md). Continue through all 15,552 training rows. The first 11,000 retained movies become fitting rows and the next 2,000 validation rows. Both sets have been used in prior work on this compact model. Use **every remaining eligible movie** for the new evaluation, requiring at least 2,000 and no overlap of IDs or exact feature vectors. This reservation applies to the current FEMA experiments only. Never access the official test set. Near duplicates and common upstream feature generation remain possible.

Fit PCA on fitting rows only with seed 54811. Use the same network, ten equal clients, 24 steps, Adam, clipping bound 0.25, base perturbation scale 0.002, CKKS context parameters, score rules and validation grid as before unless explicitly varied below. Use 20 new initializations 21001–21020 and draw seeds 700000 + initialization, paired within initialization. Use the same fixed plan for every worker. Freeze all fitted models and validation thresholds in each worker before reading evaluation labels for scoring. No inspection of performance until all workers finish. Preserve every result, including null or adverse comparisons.

| Name | Change from the earlier design |
|---|---|
| centralized | Clean pooled model |
| split | Clear average, no noise or clipping |
| clipped | Clear average, clipping alone |
| adaptive_clear | Adaptive perturbation, clear aggregation |
| adaptive | Primary encrypted adaptive model |
| uniform | Encrypted equal allocation |
| fixed | Encrypted 60/40 plot/poster allocation |
| reverse | Encrypted 40/60 plot/poster allocation |
| half | Encrypted adaptive, base scale 0.001 for all three blocks |
| double | Encrypted adaptive, base scale 0.004 for all three blocks |
| tight_clean | Clear clipping alone, per-block bound 0.005 |
| tight | Encrypted adaptive, per-block bound 0.005 with unchanged noise |
| plot_only | Encrypted adaptive, standardized poster features zeroed during fitting, validation and evaluation |
| poster_only | Encrypted adaptive, standardized plot features zeroed throughout |

Single-input models retain the same parameters and biases. They test reliance on one source within this architecture. Changing clipping or perturbation changes the mechanism. No equal-privacy interpretation, privacy calibration or empirical attack claim is available.

## Outputs and stopping

Primary comparison is the mean signed difference in validation-threshold micro-F1, adaptive minus centralized. Record all arms' micro-F1, macro-F1, exact match, confusion counts, clipping counts, worst encrypted sum error and threshold. Also score every arm at the paired centralized threshold, and record validation-threshold micro-F1 differences from centralized and adaptive. Compare clear and encrypted decisions. Report means, sample SD across initializations, paired sign counts and retention as a ratio of means. Repeated seeds use the same movies and are not independent evaluation samples.

Run five local CPU workers with four consecutive seeds each, one numerical thread and one CKKS addition process each. Apply AC, thermal, memory and disk guards. Stop on malformed inputs, nonfinite results, worker failure or 235 seconds per worker with a 240-second external cap, by 13:40 Pacific on 31 December. If a worker times out, retry only that block with smaller batches under the same fixed design and disclose this. Flag addition errors at or above 1e−5. Publish only aggregate measurements and code.
