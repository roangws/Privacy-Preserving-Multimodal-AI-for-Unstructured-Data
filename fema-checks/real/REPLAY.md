# Where did the utility gap appear?

In this compact MM-IMDb simulation, the loss appeared when we added noise and reselected the decision threshold on validation movies. The average micro-F1 change was −4.826 points. Encryption changed the score by less than 0.001 point on average. The adaptive encoder allocation stayed close to an equal split. These findings suggest that the perturbation rule and decision threshold deserve attention before expanding the encrypted system.

[Exploratory plan](ATTRIBUTION.md) · [All 175 fits](replay.csv) · [Contrasts](contrasts.csv) · [5,000 paired resamples](resampled.csv) · [Genre scores](genre-summary.csv) · [Per-genre counts](genres.csv)

| Change, in order | Mean change in micro-F1 | Conditional 2.5th to 97.5th percentiles |
|---|---:|---:|
| Split pooled gradient across ten equal clients | 0 | 0 to 0 |
| Add clipping | 0 | 0 to 0 |
| Add adaptive noise under clear aggregation | −4.82583 | −5.08250 to −4.58102 |
| Replace clear aggregation with encrypted addition | −0.00035 | −0.00174 to +0.00070 |
| Overall adaptive encrypted minus centralized | −4.82618 | −5.08302 to −4.58066 |
| Adaptive minus uniform, both encrypted | +0.00124 | −0.00659 to +0.00890 |
| Adaptive minus fixed, both encrypted | −0.18723 | −0.24356 to −0.13068 |

- None of the 90,000 client gradient blocks subject to clipping exceeded 0.25. This design does not measure behavior with active clipping. The plot share in the encrypted adaptive arm ranged from 48.65% to 52.16%. The chosen threshold differed between clipped-only and adaptive clear fits in all 25 pairs. The noise contrast includes that downstream change.
- Mean F1 was lower for encrypted adaptive training than centralized training in 22 of 23 genre columns. Both recorded zero on column 23, which had 122 positives among 10,000 movies. Column numbers use the archive order starting at 1. Every genre is reported. The largest loss was 23.18 points in column 9.
- All 125 replayed thresholds matched the prior runs. With fresh encryption contexts, five micro-F1 values changed by more than 1e−10 (three adaptive, two uniform). The largest change was 0.01305 points. Six macro-F1 values changed. All clear scores matched within 1e−10. The largest encrypted sum error was below 4.33e−8. The [first measurements](large.csv) remain unchanged.
- The resamples keep every label, seed and method for a movie together within its fold. Each CSV row is a resampled mean across five seeds and five folds. These percentiles describe variation across movies conditional on the fitted models. They omit retraining and split uncertainty. This post hoc check reuses the same movies and cannot provide independent confirmation, privacy assurance or evidence on other tasks.

## Reproduce

Use the [same environment and local training cache](README.md). Run the following from this directory. The recorded run used five parallel fold workers. A new run can differ with encryption randomness. Each process writes only aggregate counts, fitted score summaries and fold bootstrap scores to the specified working directory.

~~~sh
out=$(mktemp -d)
for fold in 1 2 3 4 5
do
  python3 attribution.py large "$out" "$fold" || exit 1
done
python3 audit_replay.py "$out" "$out/combined"
~~~

Run `python3 audit_replay.py` without arguments to recompute F1 from all 4,025 saved genre rows, verify matching support and reproduce percentile endpoints without any private files. This offline check uses the saved resampled means. Regenerating the draws themselves requires rerunning the models. Columns ending in _over count client blocks above the bound before clipping. Centralized fitting has no client blocks. The split control records threshold crossings without clipping.
