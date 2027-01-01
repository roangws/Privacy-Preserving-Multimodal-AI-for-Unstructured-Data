# Secondary FEMA checks

[Design and limits](PLAN.md) · [Training](mechanisms.py) · [Aggregate verification](check.py)

Use Python 3.12 from the repository root. To reconstruct the paired estimates from released counts and to test the validator, run

    python3 -B fema-secondary/check.py fema-secondary/results
    python3 -B fema-secondary/test_checks.py fema-secondary/results/records.jsonl.gz

No original media, third-party packages or network access are needed for these checks. They verify arithmetic and the aggregate record structure. They cannot reconstruct models, prove which inputs were used, or establish a privacy guarantee.

## Optional check with the original feature caches

With the two authorized caches described below and NumPy 2.6.0, verify the evaluation groups without retraining. From the repository root run

    python3 -B fema-secondary/eligibility.py "$FEMA_TRAIN_DEV" "$SOUND_CACHE"

This rebuilds the six splits and checks all 3,414 movie and sound label counts against [the class totals](../fema-comparison/labels.csv). It then checks the 60 recorded denominators for within-label swaps. The check cannot reconstruct individual predictions or establish which model generated them.

## Retraining

Use fema-checks/real/requirements.txt and the same caches as the [sensitivity study](../fema-stress/REPLAY.md). Set FEMA_TRAIN_DEV and SOUND_CACHE to the authorized input files and SCRATCH to an empty working directory. Keep each run in its own directory. Run

    python3 fema-secondary/mechanisms.py movie 1 "$SCRATCH/jobs"
    for F in 1 2 3 4 5
    do
        python3 fema-secondary/mechanisms.py sound "$F" "$SCRATCH/jobs" --cache "$SOUND_CACHE"
    done
    python3 fema-secondary/check.py "$SCRATCH/results" --from-runs "$SCRATCH/jobs"

## Reading the outputs

One compressed JSON line covers one initialization on one split. The eleven conditions include seven 24-step runs (one using noise alone), the separate calibration initializer and three four-step updates of that initializer. Event arrays contain the one-based step, encoder share, nominal step cost used to size the noise, active scales, transmitted block widths, upload bytes, reply bytes and maximum absolute sum discrepancy. The encoder share field is a placeholder of 0.5 for models with frozen layers. Active scales and widths identify the blocks actually sent. The zero-signal placebo has no fitting-record dependence in its training updates. Its nominal step field describes noise magnitude. Timing covers fitting each condition, with calibration training recorded only under initial.

The contrast file gives left minus right on a common set of starts. Bare arm names denote full-cohort utility. The suffixes paired and swap use the same eligible subset, with either correctly matched observations or a cyclic within-label substitution. Positive paired-minus-swap utility or swap-minus-paired loss favors the original pairing. The bytes comparison counts all ten uploads and one reply over a fit. The coordinates comparison counts one client's pre-encryption vector widths summed over steps. Rotation sensitivity uses each possible omission in turn. Interval limits are descriptive, conditional on these evaluation examples and uncorrected for multiple comparisons.

## Composition across studies

[Conditional training costs](COMPOSITION.md) documents the fixed-slot assumptions, separate pooled observer and exclusions. The accompanying composition.py replays event scales from all included studies. This is a post hoc audit and does not change the primary comparison.
