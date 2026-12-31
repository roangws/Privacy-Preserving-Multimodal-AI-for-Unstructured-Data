# Exploratory test of a calibration model

After observing substantial utility loss with ten independent noise sources, test whether a separate calibration model retains useful performance under the stricter one-fit bound. This is an exploratory follow-up on the same examples, without a new holdout. No hyperparameter search or selection. Use B29, B34, B35 and B40. Preserve the 180 earlier fits.

Keep the exact projections, inputs, folds, optimizer family, initializations, scoring and accounting from PROTOCOL.md. Use 24 centralized Adam steps at 0.02 to initialize from calibration labels only. On movies reserve the last 500 calibration records for threshold selection and train the initializer on the other 1,500. On sound use the entire calibration fold. These data are assumed fixed and outside the privacy claim. Compare this initializer alone, four nonprivate centralized updates, four pooled uniform noisy updates and four encrypted client updates with either uniform or adaptive shares. Use a fresh Adam optimizer at 0.002 for the four steps. Choose m = 10 times sqrt(4/24) so rho remains 0.12 for each perturbed fit. Use independent noise. The per-record bound covers fitting slots only. Never assume calibration data can be made public.

The primary comparison is each perturbed score minus the corresponding calibration-only score, within each task. Check whether gains hold across all five paired units. Also report the nonprivate change. Retain null or negative results. A large score inherited from the initial model cannot be credited to private fitting. Keep the same 20 paired starting points, five arms each. Use the same integrity checks and guard limits as the previous experiment, including five workers maximum, 240 seconds per worker and a 13:40 Pacific stop on December 31, 2026. Use the same 0.00001 encrypted sum tolerance. No extra data or model downloads.

## Observations after the plan in 0688266

[Scores and paired gains](start-summary.csv) · [100 records](start-fits.csv) · [240 steps](start-events.csv)

| Setting after calibration | Movie micro-F1 | Change | Sound accuracy (%) | Change |
|---|---:|---:|---:|---:|
| No updates | 51.86 | — | 43.26 | — |
| Centralized, no perturbation | 52.81 | +0.94 | 44.23 | +0.97 |
| Pooled, uniform noise | 52.36 | +0.49 | 43.35 | +0.09 |
| Encrypted clients, uniform | 52.15 | +0.28 | 43.24 | −0.02 |
| Encrypted clients, adaptive | 52.21 | +0.35 | 43.27 | +0.01 |

Changes use unrounded scores. Encrypted adaptive updates added 0.350 points on movies, with a paired standard deviation of 0.247 across the five seeds. All five changes were positive. On sound the mean change was 0.009 points, with a standard deviation of 0.124 across fold means. Two fold means increased and three decreased. Most performance was present before private updates. The calibration model uses unprotected labels from a disjoint subset. The experiment provides no support for extrapolating to a setting without that resource. The utility of noisy updates on sound remains uncertain.

The per-fit analytical bound is the same as for the primary 24-step comparison. The arm names ending in 10 denote that reference budget. The actual multiplier for these four updates was 4.08248. The initial row records zero additional steps. Its loss ranks compare fitting slots unseen by the initializer to evaluation slots and should not be read as a membership test on calibration data. The test protocol, adjacency and release limitations in PROTOCOL.md still apply. Reusing earlier examples, changing threshold sample size, using a different learning rate and changing the number of updates preclude inferring the effect of initialization alone from the difference across experiments.

To repeat, follow README.md with a new private output directory, add --warm to both training commands and use audit_start.py --assemble instead of audit_rebuild.py --assemble. The default archive verification uses audit_start.py and rdp_check.py without arguments. To check a new pair of studies together, put the three assembled start files alongside the primary fit and event files in a separate directory and pass its path to rdp_check.py. Independent accounting matched the recorded schedules for all 60 noisy fits and 720 block events.
