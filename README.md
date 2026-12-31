# Privacy-preserving multimodal AI for unstructured data

A local experiment on movie genre prediction from plot and poster features. The question is whether a small federated model can run on one machine and whether adjusting noise by modality improves development performance relative to a fixed allocation.

**Status** — Exploratory engineering results from MM-IMDb. This repository does not reproduce a historical experiment, report held-out test performance or certify privacy. The data unit is a movie, the clients are simulated, and all roles share one machine.

## What the first run found

| Selected condition | Development micro-F1 | Development macro-F1 |
|---|---:|---:|
| Centralized fusion | 47.612 | 13.340 |
| Synchronized federated fusion | 47.612 | 13.340 |
| Clipping alone | 42.527 | 8.758 |
| Fixed allocation | 42.536 | 8.780 |
| Adaptive allocation | 42.514 | 8.737 |
| Adaptive allocation with encrypted sums | 42.541 | 8.768 |

Means over five seeds, on a 0–100 F1 scale. The [full report](local-pilot/sprint/RESULTS.md) includes plot and poster controls, variability and paired differences. The first comparison did not establish a benefit for adaptive allocation. The plain centralized and federated runs agree by design because they take one synchronized full-gradient step per round. The [earlier mini-batch pilot](local-pilot/README.md) uses a different optimizer. Its results answer a separate question.

## Inspect the evidence

- [Protocol and privacy assumptions](local-pilot/sprint/protocol.md) · [Model and accounting](local-pilot/sprint/run.py) · [Encrypted update extension](local-pilot/sprint/encrypted.py)
- [Summary CSV](local-pilot/sprint/summary.csv) · [Individual fits](local-pilot/sprint/fits.csv) · [Allocation, bytes, timing and error by round](local-pilot/sprint/rounds.csv)
- [First 35 fits and environment](local-pilot/sprint/runs/e0a4e612e721/report.json) · [Five encrypted runs](local-pilot/sprint/encrypted-runs/5105b11847dc) · [Input hashes](local-pilot/input-checks.json) · [Snapshot checksums](local-pilot/sprint/evidence-sha256.json)
- [Runbook](RUNBOOK.md) · [Independent checks](local-pilot/sprint/verify.py) · [Failure tests](local-pilot/sprint/test_checks.py)

The raw JSON and CSV F1 scores are fractions. The report multiplies them by 100. Per-fit times in the primary study exclude the separate encryption check. The extension's per-fit times include the encryption path. Do not interpret their ratio as production overhead.

## Verify without downloading data

From a clean checkout, use Python 3.12 or a compatible Python 3 version. These commands use only the standard library and run entirely locally.

```sh
cd local-pilot/sprint
python3 audit.py
python3 repeat.py
python3 -m unittest -v test_checks.py
```

The audit checks archived records against their manifest, compares summary exports to recomputed values and validates the study design. It cannot independently recompute predictions from the archived metrics. Use the [runbook](RUNBOOK.md) for the stronger local input check and a fresh run. No hosted runner or automatic upload is configured.

## Data, scope and limitations

The [MM-IMDb authors](https://github.com/johnarevalo/gmu-mmimdb) released [plot and poster features for a multilabel task](https://arxiv.org/abs/1702.01992). We use 15,552 training movies and 2,608 development movies, with 23 labels. No data arrays, movie-level predictions, secret keys, model weights or noise seeds are distributed here.

The Gaussian calculation uses [Google's DP accounting library](https://github.com/google/differential-privacy/tree/main/python/dp_accounting) under a replacement model. Its budget describes one idealized noisy transcript with all ten clients participating and only the combined noisy sum observed. The collection includes nonprivate controls. There is no suite-wide differential privacy claim. The [TenSEAL](https://github.com/OpenMined/TenSEAL) CKKS checks measure arithmetic agreement and local overhead. No real client separation, deployment security or resistance to inference has been demonstrated.

The next scientific question is how much performance changes with clipping thresholds and optimization schedules. Design that comparison before inspecting the held-out test set. Code, analysis and documentation were prepared with OpenAI Codex assistance. Independent scientific review remains necessary.

## Supervised repeat

A [second run](local-pilot/sprint/repeat/RESULTS.md) exercised the local supervisor with the same five initializations and new noise samples. All 25 deterministic fits reproduced the exact F1 scores. The adaptive-minus-fixed micro-F1 differences averaged −0.022 points in the original run and +0.258 points in the repeat. The direction changed. This does not establish a robust improvement. The second run uses the same development set, so the two runs do not constitute independent validation.

See the [event log](local-pilot/sprint/repeat/events.jsonl), [recorded measurements](local-pilot/sprint/repeat/record.json), [per-round CSV](local-pilot/sprint/repeat/rounds.csv) and [checksums](local-pilot/sprint/repeat/checksums.json). The log retains the command names and omits machine-specific executable paths. Run `python3 repeat.py` from local-pilot/sprint to verify the repeat.
