# Reproducing the FEMA comparisons

The main comparison asks whether adaptive allocation improves prediction over equal allocation at the same single-fit privacy bound. Use the [matched comparison](fema-checks/rebuild/README.md) for this question. The [earlier movie](fema-checks/real/README.md) and [sound](fema-checks/sound/README.md) experiments used different procedures. Their higher scores cannot measure the cost of privacy on their own.

## Check the released evidence

From the repository root, use Python 3.12 with assertions enabled and the files as distributed. No third-party packages, data downloads or training are needed.

    python3 -B verify_fema.py

The last line should read `PASS FEMA aggregate replay and conditional training ledger`. A failed check exits with an error. The script uses a temporary directory for regenerated estimates and leaves the released files in place. It includes the original component audit in the root README. That audit checks its own file list. The additional comparisons have separate verifiers.

| What to inspect | Records and interpretation |
|---|---|
| Matched training, initialization and emotion | [180 matched fits](fema-checks/rebuild/fits.csv), [calibration controls](fema-checks/rebuild/START.md), [105 CREMA-D fits](fema-checks/crema/README.md) |
| Alternative architecture and constant predictions | [80 comparisons and 100 diagnostic repeats](fema-comparison/README.md) |
| Four bounds, statistical uncertainty and costs | [Allocation results](fema-followup/README.md), [paired intervals](fema-followup/stats/README.md), [local timing](fema-followup/timing/README.md) |
| Sixty paired starts per task | [Plan](fema-stress/README.md), [differences and intervals](fema-stress/results/summary.csv), [findings](fema-stress/FINDINGS.md) |
| Ten further starts per task | [Exploratory design](fema-secondary/PLAN.md), [all contrasts](fema-secondary/results/contrasts.csv), [findings](fema-secondary/FINDINGS.md) |
| Scope of the privacy calculation | [Training ledger and observer assumptions](fema-secondary/COMPOSITION.md) |

In the 60-start analysis the columns after the two arm names give the number of starts, both means, adaptive minus equal, the two conditional 95% interval limits, wins, ties and losses. The differences were −0.04 movie micro-F1 points and −0.01 percentage points for sound accuracy. Both intervals included zero. The five sound rotations were averaged within each start. The same evaluation records were reused. The results establish neither superiority nor equivalence.

The script checks counts, summaries, copied inputs, recorded numerical errors, timing ratios, paired estimates and conditional training costs. Recomputed statistical and influence tables allow absolute and relative roundoff of 1e-12. The checks cannot establish which examples were used to fit a model or independently recover individual predictions. The training calculation assumes replacement of one fixed fitting record and a specified observer. It excludes unprotected calibration and does not cover the full release.

## Repeat training separately

Obtain the original features or recordings under their providers' terms. Follow the [base experiment](fema-checks/rebuild/README.md), [sensitivity](fema-stress/REPLAY.md) and [mechanism](fema-secondary/README.md) instructions. Keep source records and new outputs in separate private directories. Fresh training draws new noise and can produce different scores. The [figure instructions](fema-followup/README.md) list the extra plotting dependencies. CREMA-D is a separate scripted emotion experiment. No empirical IEMOCAP result is included.
