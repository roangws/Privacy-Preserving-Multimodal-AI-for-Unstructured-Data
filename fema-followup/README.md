# FEMA follow-up comparisons

The 31 December 2026 analysis extends the compact [base study](../fema-checks/rebuild/README.md) at commit 6abde91. It uses the same MM-IMDb and VGGSound cohorts. It adds 100 encrypted fits with 2,400 updates. No new cohort was used. None of these experiments recovers a historical run.

| Multiplier | Single-fit epsilon bound | Movie equal | Movie adaptive | Sound equal | Sound adaptive |
|---|---:|---:|---:|---:|---:|
| 10 | 2.696 | 38.29 | 37.76 | 3.05 | 3.24 |
| 8 | 3.407 | 38.33 | 38.86 | 4.75 | 4.75 |
| 6 | 4.626 | 39.88 | 39.44 | 7.04 | 7.36 |
| 4 | 7.188 | 42.60 | 42.43 | 11.01 | 11.07 |

Movie scores are micro-F1 and sound scores are top-one accuracy, both on a 0–100 scale. The 10 and 4 endpoints come from the base study. At 10, a new static component split scored 37.30 and 3.02. It adapts one allocation principle from [Luque et al.](https://arxiv.org/abs/2609.11762v1) to the compact model. This is not a replication of the external framework. The analytical bounds use delta 0.000001 and protect one replaced fitting slot in one idealized run with fixed calibration. They do not cover the collection of runs or other released diagnostics.

[Plan](extension/PLAN.md) · [All additional fits](extension/additional.csv) · [Update ledger](extension/ledger.csv) · [Curve](extension/curve.csv) · [Label counts](extension/labels.csv)

All three paired adaptive versus uniform utility intervals at multiplier 10 include zero. Holm-adjusted sign tests give p = 1 on all three tasks. The small number of initializations precludes an equivalence conclusion. [Statistics and limits](stats/README.md)

The separate synthetic timing experiment found median encrypted-to-clear fit ratios of 3.48, 8.42 and 7.63 for movie, sound and emotion layouts. [Measurements and background load](timing/README.md)

## Reproduction

From this folder use Python 3.12. The first three commands require only the standard library. Run statistics in a disposable copy to avoid replacing derived files. To plot all seven charts use NumPy, Matplotlib and Pillow.

    (cd extension && python3 verify.py)
    (cd timing && python3 audit.py measured | diff -u summary.csv -)
    (cd stats && python3 stats.py)
    python3 figures.py

The records directory contains copies of the base aggregate inputs. For training, prepare the two private caches as in the base study. Set FEMA_TRAIN_DEV and CACHE to the absolute movie and sound cache paths, respectively. Use the pinned dependencies in ../fema-checks/real/requirements.txt. Use fresh temporary output folders and keep private inputs out of Git.

    export FEMA_REPO="$(cd .. && pwd)"
    work=$(mktemp -d)
    mkdir "$work/extension" "$work/runs"
    cp -R records "$work/"
    cp extension/*.py "$work/extension/"
    cd "$work/extension"
    python3 counts.py "$CACHE"
    for task in movie sound
    do
        for j in 1 2 3 4 5
        do
            python3 extend.py "$task" "$j" "$work/runs" --cache "$CACHE" || exit 1
        done
    done
    python3 verify.py --runs "$work/runs"

Fresh noise changes scores. These commands retain the base endpoints for comparison. See the base study for regenerating endpoints.
