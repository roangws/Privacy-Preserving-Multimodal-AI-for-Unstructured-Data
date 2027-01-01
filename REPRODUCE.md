# Reproducing the FEMA comparisons

The main comparison asks whether adaptive allocation improves prediction over equal allocation at the same single-fit privacy bound. Use the [matched comparison](fema-checks/rebuild/README.md) for this question. The [earlier movie](fema-checks/real/README.md) and [sound](fema-checks/sound/README.md) experiments used different procedures. Their higher scores cannot measure the cost of privacy on their own.

## Additional sound comparisons

For the [training controls and frozen classifiers](fema-allocation/SYNTHESIS.md), run these checks separately from the earlier verifier. Both work offline with Python 3.12. The second requires NumPy and also checks the allocation records and the distributed covariance.

    python3 -B fema-allocation/synthesis.py
    python3 -B fema-allocation/synthesis.py --full

The [allocation protocol](fema-allocation/PLAN.md) defines the new test subset. The [noise controls](fema-allocation/sound-noise/README.md), [stopped sweep](fema-allocation/sound-ladder/README.md), [one-step head](fema-allocation/head-only/README.md), [distributed update](fema-allocation/distributed/README.md) and [frozen-score comparisons](fema-allocation/fusion/README.md) document what changed in each follow-up. The same test sources recur throughout.

## Check the released evidence

Start here for the complete set of checks. The root README and its component audit cover the earlier experiments. The separate pilot scores are excluded. The movie converter checks array shapes and digests against the input manifest in the pilot folder.

From the repository root, use Python 3.12 with assertions enabled and the files as distributed. No third-party packages, data downloads or training are needed.

    python3 -B verify_fema.py

The last line should read `PASS FEMA aggregate replay and conditional training ledger`. A failed check exits with an error. The script uses a temporary directory for regenerated estimates and leaves the released files in place. It includes the original component audit in the root README. That audit checks its own file list. The additional comparisons have separate verifiers.

| What to inspect | Records and interpretation |
|---|---|
| Matched training, initialization and emotion | [180 matched fits](fema-checks/rebuild/fits.csv), [calibration controls](fema-checks/rebuild/START.md), [105 CREMA-D fits](fema-checks/crema/README.md) |
| Alternative architecture and constant predictions | [80 comparisons and 100 diagnostic repeats](fema-comparison/README.md) |
| Four bounds, statistical uncertainty and costs | [Allocation results](fema-followup/README.md), [paired intervals](fema-followup/stats/README.md), [local timing](fema-followup/timing/README.md) |
| Sixty additional paired starts each for movies and sound | [Plan](fema-stress/README.md), [differences and intervals](fema-stress/results/summary.csv), [findings](fema-stress/FINDINGS.md) |
| Ten further starts each for movies and sound | [Exploratory design](fema-secondary/PLAN.md), [all contrasts](fema-secondary/results/contrasts.csv), [findings](fema-secondary/FINDINGS.md) |
| Scope of the privacy calculation | [Training ledger and observer assumptions](fema-secondary/COMPOSITION.md) |

### Read the paired results

The [60-start summary](fema-stress/results/summary.csv) contains 80 comparisons for each of two tasks. Each row reports the number of starts, the two means, **left minus right**, the conditional 95% interval and counts of positive differences, ties and negative differences. The sound estimates average the five rotations within each start. The verifier checks the column order and all 160 rows against the recorded counts.

For the allocation question, select rows with `left=adaptive` and `right=equal`. The movie difference was −0.04 micro-F1 points and the sound difference was −0.01 percentage points. Both intervals included zero. The comparisons reuse the same evaluation records and establish neither superiority nor equivalence.

Other rows answer different questions. For example, `adaptive` minus `adaptive.zero_a` measures the intact score minus the score with the first input removed at evaluation. For `adaptive.auc` minus `equal.auc`, a positive value means that the loss-based observer ranked fitting examples above evaluation examples more often. This measures ranking by a specific observer and cannot establish privacy.

The [sensitivity findings](fema-stress/FINDINGS.md) also report the [realized shares](fema-stress/shares.py), [effect of calibration](fema-stress/calibration.py) and [simulated omissions](fema-stress/participation.py). The additional tests were exploratory and the intervals are unadjusted.

The script checks counts, summaries, copied inputs, recorded numerical errors, timing ratios, paired estimates and conditional training costs. Recomputed statistical and influence tables allow absolute and relative roundoff of 1e-12. The checks cannot establish which examples were used to fit a model or independently recover individual predictions. The training calculation assumes replacement of one fixed fitting record and a specified observer. It excludes unprotected calibration and does not cover the full release.

## Prepare data for a new run

Use Python 3.12 and an empty private directory outside the checkout. Obtain each input under the provider's terms. The commands below assume a POSIX shell, NumPy 2.6.0 and h5py 3.16.0. Replace the example input directory with the absolute path to your local files. The generated caches contain record-level data. Keep them private.

### Movie features

Use the [MM-IMDb project](https://github.com/johnarevalo/gmu-mmimdb) release of multimodal_imdb.hdf5. The [local converter](prepare_movie.py) checks the training and development boundaries and all four array digests in the [input manifest](local-pilot/input-checks.json). It reads only the first 18,160 rows of the identifiers, genres, plot vectors and poster vectors. The later selection starts from the 15,552 training rows. The development rows allow verification against the archived digests. No official test rows are selected.

    set -eu
    umask 077
    INPUT="/absolute/path/to/authorized/inputs"
    work=$(mktemp -d)
    export FEMA_TRAIN_DEV="$work/movie.npz"
    python3 -B prepare_movie.py "$INPUT/multimodal_imdb.hdf5" "$FEMA_TRAIN_DEV"
    python3 -B prepare_movie.py --check "$FEMA_TRAIN_DEV"

With an existing cache, set FEMA_TRAIN_DEV to its path and run only the last command. The converter was tested by round-tripping the retained arrays through a local HDF5 fixture with the expected split fields. This did not independently verify a fresh download.

### Sound features

Use samples.json and vggsound.csv from the two revisions listed in the [sound protocol](fema-checks/sound/PLAN.md). The preparation script checks the file digests before selecting records. Continue from the repository root in the same shell.

    export SOUND_CACHE="$work/sound.npz"
    export CACHE="$SOUND_CACHE"
    python3 -B fema-checks/sound/prepare.py "$INPUT/samples.json" "$INPUT/vggsound.csv" "$SOUND_CACHE" > "$work/selection.json"
    diff -u fema-checks/sound/selection.json "$work/selection.json"
    python3 -B fema-secondary/eligibility.py "$FEMA_TRAIN_DEV" "$SOUND_CACHE"

The last command checks 3,414 counts and 60 swap denominators. Two independently prepared sound caches should agree on all six arrays. File timestamps need not match.

### Acted emotion

Follow the [CREMA-D workflow](fema-checks/crema/README.md) in a separate private directory. It uses a specific Git LFS revision and FFmpeg 7.1 on macOS. Run check_rotations.py after extracting features so it checks exclusions, cached targets and actor separation. Running it before that step checks only metadata. This is a separate scripted emotion experiment. No empirical IEMOCAP result is included.

### What was checked locally

Rebuilding the sound cache from both source files reproduced every stored array for 7,049 sources. Rebuilding the CREMA-D inventory reproduced the manifest. All 14,864 retained source files matched their recorded digests before the duration exclusions. The cached labels matched the 90 emotion counts by class, rotation and role. These checks did not repeat media decoding or model fitting.

## Repeat training separately

Install the [training dependencies](fema-checks/real/requirements.txt). The independent rdp_check.py additionally needs the [accounting dependencies](fema-checks/accounting/requirements.txt). The [split comparison](fema-comparison/README.md) uses its own [requirements](fema-comparison/requirements.txt). Use a fresh output directory for each experiment. Follow the [base experiment](fema-checks/rebuild/README.md), [sensitivity](fema-stress/REPLAY.md) and [mechanism](fema-secondary/README.md) instructions. Fresh training draws new noise and can produce different scores. The [figure instructions](fema-followup/README.md) list the extra plotting dependencies.
