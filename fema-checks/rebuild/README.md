# Training under a matched record-level bound

[Design fixed in 77a8062](PROTOCOL.md) · [Implementation](run.py) · [All 180 fits](fits.csv) · [3,360 steps](events.csv) · [Paired differences](summary.csv)

**Utility fell sharply.** With ten independently perturbed client messages per step and the stricter bound, encrypted adaptive training reached 37.76 movie micro-F1 and 3.24% sound accuracy. Uniform allocation scored 38.29 and 3.05%, respectively. A single perturbed pooled sum scored 44.38 and 13.26%. Pooled noise requires different trust in the aggregator. At a given uniform share the variance of the sum of ten independent noise vectors is ten times the variance of one. Treat this as a limitation of the mechanism studied here.

| Condition | Per-fit epsilon upper bound | Movie micro-F1 | Sound accuracy (%) | Movie loss AUC (%) | Sound loss AUC (%) |
|---|---:|---:|---:|---:|---:|
| Centralized | — | 53.61 | 51.41 | 51.09 | 60.07 |
| Clipping only | — | 53.77 | 48.29 | 50.77 | 58.09 |
| Pooled, uniform | 2.696 | 44.38 | 13.26 | 50.61 | 51.95 |
| Client, adaptive, clear | 2.696 | 38.23 | 3.09 | 50.44 | 51.07 |
| Client, uniform, encrypted | 2.696 | 38.29 | 3.05 | 50.44 | 51.13 |
| Client, fixed, encrypted | 2.696 | 37.62 | 2.95 | 50.47 | 51.12 |
| Client, adaptive, encrypted | 2.696 | 37.76 | 3.24 | 50.42 | 51.09 |
| Client, uniform, encrypted | 7.188 | 42.60 | 11.01 | 50.51 | 51.78 |
| Client, adaptive, encrypted | 7.188 | 42.43 | 11.07 | 50.54 | 51.61 |

Bounds are rounded upward at delta 0.000001. Dashes denote no bound. The primary adaptive minus uniform comparison was −0.53 movie points (paired SD 0.56 across five seeds) and +0.19 sound points (paired SD 0.54 across five fold means). The corresponding differences at the weaker bound were −0.16 and +0.06. We found no consistent adaptive benefit. AUC measures whether a fitting row has lower loss than an evaluation row. A value near 50% does not establish resistance to other forms of inference. The 2,400 encrypted additions at update level had maximum absolute coordinate error below 0.00000005.

The analytical result concerns **one idealized training run** conditional on fixed eligibility, partitions and calibration data. The observer sees perturbed messages or their postprocessing. Neither the local operator, the unperturbed baselines, the empirical training-loss comparisons, finite precision nor the combined release of repeated fits is covered. The archive contains aggregate diagnostics rather than a protected data release. The previous protocols used different projections and clipping and have no retroactive guarantee. No original measurements were recovered.

[Calibration-only controls](START.md) showed that most performance came from initial training on separate, unprotected examples. Four encrypted adaptive updates added 0.35 movie points and 0.01 sound points on average. Only two of five sound fold means improved.

[Paired membership ranking checks](RANKS.md) compare the two allocation rules, show how each fold or seed affected the mean, and include a calibration-only reference for ranking two samples unseen by the initial model.

[Calibration and replacement checks](PROJECTION.md) show why the per-fit assumption matters. One artificial calibration change affected all ten clients in each layout. Across sound rotations, a source can occupy fitting, calibration and evaluation roles.

[Measured communication](PAYLOAD.md) covers both schedules. At the stricter bound, the median 24-step encrypted adaptive fit used 87.48 MB of serialized payloads for movies and 262.46 MB for sound. Each includes ten client uploads and one reply per update. These counters do not measure network latency.

[Planning a future joint release](RELEASE.md) illustrates how removing the private calibration stage and charging for repeated training and evaluation would change the required noise. This synthetic calculation does not change the limits of the measurements above.

## Verification

In Python 3.12 run these commands from the repository root.

~~~sh
python3 fema-checks/rebuild/audit_rebuild.py
uv run --python 3.12 --with-requirements fema-checks/accounting/requirements.txt python3 fema-checks/rebuild/rdp_check.py
~~~

The standard-library check reconstructs primary scores from counts, loss ranks from twice the pair wins with ties, paired spreads, negative controls and every scheduled Gaussian block scale. Macro scores are stored diagnostics. The independent check uses dp-accounting 0.7.0 with replacement adjacency. Its Gaussian event expects standard deviation divided by the per-record clipping norm and internally adjusts the sensitivity for replacement. All 700 comparisons at orders 2, 3, 5, 10 and 20 agreed within 0.00000000000002 Rényi units. It verifies accounting arithmetic given the recorded scales, without certifying the random sampler.

## Repeating the experiment

Use the versions in [requirements](../real/requirements.txt). Prepare the upstream training cache as in [the movie protocol](../real/PROTOCOL.md) and [the sound protocol](../sound/README.md). Set FEMA_TRAIN_DEV to the movie training and development cache, CACHE to the prepared sound training cache and OUT to a new private directory. The code selects movie training rows only. Use absolute paths and keep all input caches outside the repository.

~~~sh
for j in 1 2 3 4 5
do
    python3 fema-checks/rebuild/run.py movie "$j" "$OUT"
    python3 fema-checks/rebuild/run.py sound "$j" "$OUT" --cache "$CACHE"
done
python3 fema-checks/rebuild/audit_rebuild.py --assemble "$OUT"
python3 fema-checks/rebuild/rdp_check.py "$OUT"
~~~

Each fit uses fresh noise. Expect different scores on a new run. In the CSV files, seed identifies initialization only. In the event ledger sd_a, sd_b and sd_head are the scales before division by the fitting count. Shares use the previous perturbed aggregate. In the summary, each difference subtracts the named arm from its adaptive reference. The five units are movie seeds or sound fold means. Repeated fits, shared calibration sources and overlapping training folds limit interpretation.
