# FEMA allocation follow-up

The [frozen plan](PLAN.md) defines six comparisons for the existing compact model. The original and equal rules use the same settings as the [previous 60 starts](../fema-stress/FINDINGS.md). The extra 20 starts per task use independent draws. The official VGGSound test subset is evaluated only for the three preselected intact models at multiplier 10 and the label-frequency reference. The movie evaluation uses existing examples.

## Selection

From 742 test clips in the pinned VGGSound feature shard, the official split yielded 720 source groups. Of these, 172 belonged to classes outside the 223 trained outputs. The [screen](selection.json) retained one clip each from 548 sources spanning 202 classes. We did not restrict predictions to these 202. Training and test sources are disjoint. The screen checks exact feature duplicates, not near-duplicates or feature extractor pretraining. This subset cannot establish generalization to the entire VGGSound release.

## Run locally

Run from the repository root with Python 3.12 and [these dependencies](../fema-checks/real/requirements.txt). Set FEMA_TRAIN_DEV and SOUND_CACHE to the private training caches built by the [reproduction guide](../REPRODUCE.md). Set INPUT to the folder with the matching samples.json and vggsound.csv. Use authorized inputs only. See the [source, attribution and terms](../fema-checks/sound/PLAN.md). No source data are redistributed.

    set -eu
    umask 077
    export FEMA_TRAIN_DEV
    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    work=$(mktemp -d)
    echo "$work"
    python3 -B fema-allocation/test_design.py
    python3 -B fema-allocation/test_replay.py
    python3 -B fema-allocation/holdout.py "$INPUT/samples.json" "$INPUT/vggsound.csv" "$SOUND_CACHE" "$work/test.npz" > "$work/selection.json"
    diff -u fema-allocation/selection.json "$work/selection.json"
    python3 -B fema-allocation/run_grid.py movie 1 "$work/jobs" $(seq 105001 105020)
    for fold in 1 2 3 4 5
    do
        python3 -B fema-allocation/run_grid.py sound "$fold" "$work/jobs" $(seq 106001 106020) --cache "$SOUND_CACHE" --external "$work/test.npz"
    done
    python3 -B fema-allocation/replay.py "$work/results" --export-from "$work/jobs"
    python3 -B fema-allocation/replay.py "$work/results"

The training script skips complete filenames on restart. Reuse only a private job directory from an identical configuration. The default time limit per invocation is three hours. Each job stores aggregate counts and diagnostic summaries. Each fit uses new independent perturbations, so retraining will give different values. The tests use deterministic fixtures to check the arithmetic and rejection paths. Fixture outputs are never experimental results.

## Read the output

The verifier requires all 120 unique task, rotation and initialization combinations. It checks 28 conditions per combination and 24 rounds per condition. It reconstructs weight transitions from perturbed gradient energies, checks the conditional budget and sum discrepancy, recomputes scores from counts and regenerates every table. The verifier cannot establish the source of predictions from counts alone. The coin sequence for the random control is public, seeded by ten times the initialization seed plus the one-based rotation. It never seeds training noise.

Each compressed JSON line contains the dimensions of the three partitions, aggregate predictions and condition records. Event columns give the first encoder share, three client noise scales, conditional rho, two squared norms of the perturbed aggregate encoder updates and the maximum absolute discrepancy in that encrypted sum. Elapsed seconds cover training and local checks. Concurrent jobs share hardware.

In contrasts.csv, the difference is left minus right. The external row comparing 10-clean-corrected to 10-clean-equal is primary. For sound, average five rotations within each start. There are 20 paired starts, not 100 independent samples. The same 548 evaluation sources are reused by each sound model. Internal and external scores come from different samples. Other views use the equal model's movie cutoff (common), first encoder share in percent, distance from 50% in percentage points (movement), or the number of distinct predicted outputs (distinct). Share averages exclude the first step. The masks a and b affect the first and second training inputs respectively. previous.csv comparisons are descriptive. The accounting table adds conditional training costs for fitting slots only. It excludes calibration, scoring, repeated identities and other experiments. No bound covers the combined release.
