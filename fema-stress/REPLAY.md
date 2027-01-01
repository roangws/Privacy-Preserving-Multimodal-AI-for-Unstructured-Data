# Reproducing the stress checks

Use Python 3.12 from the repository root. Each released block includes ten movie initializations and ten sound initializations in five rotations. Use the number of published blocks for N. The aggregate verifier uses only the Python standard library.

    python3 fema-stress/verify.py fema-stress/results --blocks N

The verifier checks all planned keys, split and client counts, the threshold grid, outcome counts, lower-loss pair counts, per-step cost and shares, encrypted sum tolerances and aggregate contrasts. The compressed JSON Lines files contain one row per task, rotation and initialization. Each row gives all eleven conditions and the constant reference. Each event records step, number of messages, share allocated to the first encoder, the three pre-normalization noise scales and the nominal step cost. The event field in skew and omission rows is a check on the noise implementation only. Data-dependent reassignment prevents treating those numbers as privacy guarantees. A warm model inherits the unprotected initializer. The timer covers training of each condition, excluding evaluation and the one-time work to prepare its inputs. The calibration-only condition records the cost of initialization. Parallel runs share resources, so timings are descriptive.

For a fresh run, obtain the [movie training/development cache](../fema-checks/real/) and the [sound feature cache](../fema-checks/sound/) under their original terms. Set FEMA_TRAIN_DEV to the movie cache file and SOUND_CACHE to the sound NPZ path. Use the existing fema-checks/real/requirements.txt. Start with an empty scratch directory outside the repository. Run these commands once for each block B from 1 through 6, substituting the integer for B or assigning the shell variable. Never mix files from different attempts under the same key.

    python3 fema-stress/run_stress.py movie 1 "$B" "$SCRATCH/jobs/$B"
    for F in 1 2 3 4 5
    do
        python3 fema-stress/run_stress.py sound "$F" "$B" "$SCRATCH/jobs/$B" --cache "$SOUND_CACHE"
    done

For the first N consecutive complete blocks, export and check the aggregate records with

    python3 fema-stress/verify.py "$SCRATCH/results" --blocks "$N" --from-runs "$SCRATCH/jobs"
    python3 fema-stress/verify.py "$SCRATCH/results" --blocks "$N"

These commands reproduce the design and recompute scores from the saved counts. Fresh noise draws and encryption vary. Initializations pair models, without pairing noise draws. The two-sided intervals use Student t critical values with N times ten minus one degrees of freedom. A positive difference favors the left condition for utility. For AUC it means a higher fraction of correctly ranked pairs. Intermediate blocks are progress records and never determine when to stop or which arms to include.

## Additional sensitivity checks

After the protocol was fixed, while the first block was underway, we added descriptive influence checks. Execute python3 fema-stress/influence.py fema-stress/results --blocks N on a copy of the released results to rebuild influence.csv. Drop one initialization at a time, and for sound also drop one rotation at a time. A separate percentile bootstrap draws 20,000 paired samples of initialization means with replacement (Python random seed 1001843). All rotations travel together within each sampled initialization. These checks assess dependence on particular runs and partitions of the same records. They cannot establish generalization. The constant-prediction fraction counts fits giving a single distinct prediction on intact evaluation inputs. Positive intact-minus-perturbed scores indicate that changing the input reduced the observed score.
