# CREMA-D experiment with unseen actors

[Summary](out/summary.csv) · [All 105 fits](out/fits.csv) · [Training](fit.py) · [Aggregate verification](verify_summary.py) · [Shared training method](../rebuild/run.py)

**Adaptive allocation led in two of five held-out groups.** Its mean macro-F1 was 0.40 points below uniform allocation, while accuracy was 0.51 percentage points higher. Macro-F1 was the primary measure because each class gets equal weight. The standard deviation of the five paired differences was 0.90 points. Training groups overlap between rotations.

| Condition | Macro-F1 (0–100) | Accuracy (%) |
|---|---:|---:|
| Centralized without noise | 44.77 | 45.26 |
| Clipped clients without noise | 42.61 | 43.43 |
| Adaptive, clear addition | 27.33 | 29.31 |
| Uniform, encrypted | 27.07 | 28.47 |
| Adaptive, encrypted | 26.67 | 28.98 |
| Adaptive, encrypted, audio only | 25.78 | 29.84 |
| Adaptive, encrypted, video only | 19.04 | 21.21 |

This is a new experiment on scripted performances. It evaluates six intended labels. It cannot recover the earlier IEMOCAP runs, measure how people actually felt or establish performance on spontaneous conversation.

## Inputs and comparison

[Cao et al.](https://doi.org/10.1109/TAFFC.2014.2336244) released [CREMA-D at this revision](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/) and [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). Obtain recordings directly from the source under its terms. This repository excludes recordings, actor identifiers, feature caches, individual predictions, weights, secret keys and noise draws.

Of 7,442 matching audio and video pairs, four had provider flags, six belonged to three duplicate-audio groups with conflicting labels and 72 failed duration checks. The 7,360 remaining pairs cover 91 actors. We summarized 64 audio frequency bands and grayscale video changes in 48 spatial cells. Video decoding discarded the soundtrack.

We shuffled actors with seed 94120 and assigned them to five groups. In each rotation one group was held out for testing, the next supplied calibration data for projections and the other three supplied training data. The seven conditions shared initial weights within each rotation and seed (94121–94123). Each fit used 24 full-batch updates, with ten simulated clients in distributed conditions. We averaged seeds within each rotation and then weighted rotations equally. The clear and encrypted conditions drew independent noise, so their score difference cannot isolate the effect of encryption.

## What can be checked

Each of the five JSON files in [out](out) holds 21 fits. Confusion matrices use true labels for rows and predictions for columns in the order anger, disgust, fear, happiness, neutral and sadness. The six class columns in both CSVs report recall in percent. The summary reports encrypted adaptive minus each condition in macro-F1 points. Columns diff1 through diff5 correspond to folds 0 through 4. Upload and reply totals count serialized bytes. Across 1,440 encrypted updates the largest absolute coordinate error against direct addition was below 4.67 × 10⁻⁸.

For the 75 noisy fits, each event lists the step, client count, allocation share, three Gaussian standard deviations and step cost in rho. The [accounting assumptions](../rebuild/PROTOCOL.md) give rho = 0.12 and ε ≤ 2.696 at δ = 0.000001 for **one idealized fit**, replacing one training clip with calibration and assignments fixed. This excludes whole actors, calibration, the operator, finite precision, the 30 unperturbed fits and the combined release.

Run this check from the repository root with Python 3.12. It uses only the standard library. It reconstructs the scores and paired differences, checks counts and noise scales, and compares the CSVs with all 105 matrices. Verifying source membership and actor separation requires the local inputs.

~~~sh
(cd fema-checks/crema && python3 verify_summary.py)
~~~

## Reproduce locally

The first block runs all seven conditions on a synthetic fixture. Use macOS, Python 3.12 and uv. Start at the repository root. Keep the working directory outside the checkout.

~~~sh
set -eu
umask 077
root="$PWD"
c="$root/fema-checks/crema"
work=$(mktemp -d)
cd "$work"
run_crema_local() { uv run --python 3.12 --with-requirements "$root/fema-checks/real/requirements.txt" python3 -u "$@"; }
run_crema_local "$c/fit.py" 0 --fixture
~~~

For a full replay, continue in the same shell with authorized inputs, Git LFS and FFmpeg 7.1. The scripts check macOS thermal status and require more than 15 GiB free throughout preparation. The download budget below is 6,000 seconds. Feature extraction has one hour and each fit worker has 25 minutes. The original workers ran concurrently. This example runs folds sequentially. Fresh noise and encryption can change scores and payload sizes.

~~~sh
git clone --no-checkout https://github.com/CheyneyComputerScience/CREMA-D.git source
GIT_LFS_SKIP_SMUDGE=1 git -C source checkout --detach --no-recurse-submodules 1658cd342dff90010aa843eaeebd53610a08b1dc
run_crema_local "$c/inventory.py"
run_crema_local "$c/fetch.py" 0 7432 6000
run_crema_local "$c/features.py" 7432 > prepare.log
run_crema_local "$c/check_rotations.py"
mkdir out
for f in 0 1 2 3 4; do run_crema_local "$c/fit.py" "$f"; done
uv run --python 3.12 --with-requirements "$root/fema-checks/accounting/requirements.txt" python3 "$c/audit.py"
python3 "$c/verify_summary.py"
~~~
