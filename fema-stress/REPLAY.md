# Reproducing the stress checks

Use Python 3.12 from the repository root. Each released block includes ten movie initializations and ten sound initializations in five rotations. The six released blocks can be verified with the Python standard library. The command checks the summary header and all paired rows.

    python3 -B fema-stress/verify.py fema-stress/results --blocks 6

The verifier checks all planned keys, split and client counts, the threshold grid, outcome counts, lower-loss pair counts, per-step cost and shares, encrypted sum tolerances and aggregate contrasts. The compressed JSON Lines files contain one row per task, rotation and initialization. Each row gives all eleven conditions and the constant reference. Each event records step, number of messages, share allocated to the first encoder, the three pre-normalization noise scales and the nominal step cost. The event field in skew and omission rows is a check on the noise implementation only. Data-dependent reassignment prevents treating those numbers as privacy guarantees. A warm model inherits the unprotected initializer. The timer covers training of each condition, excluding evaluation and the one-time work to prepare its inputs. The calibration-only condition records the cost of initialization. Parallel runs share resources, so timings are descriptive.

## Fresh training

Prepare the [movie and sound inputs](../REPRODUCE.md) under their original terms, set FEMA_TRAIN_DEV and SOUND_CACHE to their private cache paths, and install the [training dependencies](../fema-checks/real/requirements.txt). The following shell commands run all six blocks sequentially and write outputs to a fresh temporary directory. Use a separate scratch directory for the ten-start mechanism study.

    set -eu
    umask 077
    test -f "$FEMA_TRAIN_DEV"
    test -f "$SOUND_CACHE"
    export FEMA_TRAIN_DEV
    SCRATCH=$(mktemp -d)
    echo "$SCRATCH"
    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for B in 1 2 3 4 5 6
    do
        python3 -B fema-stress/run_stress.py movie 1 "$B" "$SCRATCH/jobs/$B"
        for F in 1 2 3 4 5
        do
            python3 -B fema-stress/run_stress.py sound "$F" "$B" "$SCRATCH/jobs/$B" --cache "$SOUND_CACHE"
        done
    done
    python3 -B fema-stress/verify.py "$SCRATCH/results" --blocks 6 --from-runs "$SCRATCH/jobs"
    python3 -B fema-stress/verify.py "$SCRATCH/results" --blocks 6

These commands reproduce the design and recompute scores from the saved counts. Fresh noise draws and encryption vary. Initializations pair models, without pairing noise draws. The two-sided intervals use Student t critical values with 59 degrees of freedom for the full six blocks. A positive difference favors the left condition for utility. For AUC it means a higher fraction of correctly ranked pairs. Intermediate blocks are progress records and never determine when to stop or which arms to include.

## Additional sensitivity checks

After the protocol was fixed, while the first block was underway, we added descriptive influence checks. To rebuild influence.csv without writing to the released results, run `python3 -B verify_fema.py` from the repository root. It regenerates the file in a temporary directory and compares it with the release. Drop one initialization at a time, and for sound also drop one rotation at a time. A separate percentile bootstrap draws 20,000 paired samples of initialization means with replacement (Python random seed 1001843). All rotations travel together within each sampled initialization. These checks assess dependence on particular runs and partitions of the same records. They cannot establish generalization. The constant-prediction fraction counts fits giving a single distinct prediction on intact evaluation inputs. Positive intact-minus-perturbed scores indicate that changing the input reduced the observed score.
