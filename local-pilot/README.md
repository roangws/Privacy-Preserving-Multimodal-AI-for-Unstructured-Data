# A local pilot for a new multimodal study

**Decision under test** — Can one Mac train small classifiers on paired plot and poster features, with ten clients simulated sequentially? This pilot is separate from the submitted manuscript. It cannot recover historical scores, privacy guarantees or run provenance.

## Two checks

| Check | Inputs and training | What it tells us |
|---|---|---|
| [Hardware check](benchmark.py) | Random paired 512-dimensional inputs, 23 random binary labels, 10 clients, 10 rounds. One warm-up round excluded, weights reset. | CPU and Apple GPU availability and elapsed time for this particular small model. See [timings](timings.json). |
| [MM-IMDb pilot](mmimdb.py) | Published plot and poster features, 23 binary genre labels, official train and development partitions. [Training code](train_local.py) compares a centralized linear classifier to a ten-client simulation. | Whether local training on real precomputed features is practical. Timings exclude download, preprocessing and evaluation. |

The [dataset creators](https://github.com/johnarevalo/gmu-mmimdb/blob/master/README.md) link to a prepared HDF5 archive. The loader requests byte ranges for numeric arrays and identifiers from that mirror. It does not need to save the full archive. The [original study](https://arxiv.org/abs/1702.01992) treats genre prediction as multilabel classification. This pilot uses F1 scores rather than treating an unspecified percentage as accuracy.

## Observed on the M5 Pro

Six CPU fits used 15,552 training films and 2,608 development films. All 18,160 movie identifiers were distinct. A second run reproduced all six pairs of F1 scores from the cached arrays. The official test set has not been scored.

| Method | Development micro-F1 | Development macro-F1 | Mean seconds per fit |
|---|---:|---:|---:|
| Centralized | 60.65 ± 0.30 | 51.04 ± 0.50 | 1.005 |
| Federated | 55.81 ± 0.18 | 33.74 ± 0.26 | 1.076 |

F1 is shown on a 0–100 scale as mean ± sample standard deviation over three seeds. The [run log](dev-results.json) uses the 0–1 scale. This pilot uses a single linear classifier on precomputed features, without private training or encrypted aggregation. The scores are not comparable to the manuscript's accuracy figures. The gap between methods is a reason to check optimization and the number of local steps before attributing an effect to privacy.

## Run locally

From this directory, with uv installed, run the scripts separately. Each uses its own pinned dependencies. On its first run the real-data script requests about 321 MB from the mirror, plus any retries. On this Mac, selected arrays are cached under `.cache/mmimdb-train-dev.npz` and excluded from Git. Subsequent runs check their hashes against `input-checks.json`. Do not redistribute the cached arrays. The scripts regenerate their respective JSON reports. Save a copy first to keep previous timing runs.

```sh
uv run benchmark.py
uv run mmimdb.py
```

Each feature vector is independently normalized to length 10. The two vectors form 4,396 inputs to a shared linear layer with 23 outputs. Both conditions start from identical weights for each seed. The loss is binary cross-entropy with a fixed positive weight of 4, using a probability threshold of 0.5. Each example is seen once per round for ten rounds. The centralized model updates after every batch. The federated simulation averages the ten resulting client models by example count after one local epoch. This is an equal-data-pass comparison. Optimizer update counts differ. There is no physical network, encryption or differential privacy in these checks.

Micro-F1 pools decisions across all films and genres. Macro-F1 averages each genre’s F1 equally. Variation across three initialization and client-partition seeds is not variation across independent data folds. The official test split is reserved for later evaluation.

## Next experiments in order

1. **Freeze the protocol.** Record the official split, feature hashes, client allocation, seeds, task metrics, thresholds, software and training budget. Compare text alone, images alone and both inputs. Include a deliberately uneven client split. Report any tuning on the development partition.
2. **Define privacy before adding noise.** Decide whether one protected unit is a movie record or a client. Neither establishes patient-level privacy. Specify the observer, sampling process, clipping, number of steps and δ. Use an accountant appropriate to that exact protocol and report the resulting ε. [Opacus accounting interface](https://opacus.ai/api/accounting/iaccountant.html)
3. **Test the contribution.** Compare plain federated learning, uniform privacy noise and a specified modality-aware rule under matched privacy budgets and data splits. Check whether the modality-aware rule itself uses private information. Evaluate its privacy cost before claiming an advantage.
4. **Measure encryption separately.** Start with a single small aggregation round and a supported library. Compare aggregate correctness, elapsed time, peak memory and bytes sent against the same unencrypted round. Record who holds keys and what each party receives. This stage may be CPU-bound. A bigger GPU alone will not establish confidentiality.
5. **Scale only on evidence.** Keep the Mac for precomputed embeddings and small models. Profile raw feature extraction or fine-tuning before renting a GPU. A single 16–24 GB NVIDIA GPU is a trial option for small batches if needed, not a measured requirement. Check storage and dataset permissions before adding audio or video.
6. **Write up a new study.** Report only newly measured outcomes. Define whether the design uses fixed splits or cross-validation, preserve logs and justify any reduced scope. If the prior submission is active, address the missing historical records and change of design transparently with the journal before substituting results.
