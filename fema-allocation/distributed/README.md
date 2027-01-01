# FEMA distributed noise with a frozen public encoder

**Private fusion identified 215 of 548 sources (39.23%).** An equal average of the same two public classifiers identified 202 (36.86%). Video alone identified 239 (43.61%). The pretrained model supplied most of the utility. We found no accuracy advantage attributable to distributed noise in this test.

[Plan fixed before scoring](PLAN.md) · [Paired scores](paired.csv) · [Previous comparisons](comparisons.csv) · [Conditional privacy ledger](accounting.csv) · [Aggregate observations](counts.json)

| Method | Correct | Top-one accuracy | Macro recall | Predicted classes |
|---|---:|---:|---:|---:|
| Pretrained audio | 37 | 6.75% | 6.13% | 82 |
| Pretrained video | 239 | 43.61% | 45.27% | 180 |
| Equal public average | 202 | 36.86% | 39.94% | 157 |
| Private fusion, distributed noise | 215 | 39.23% | 41.98% | 165 |
| Linear classifier from the same query | 10 | 1.82% | — | 3 |

## What the comparison supports

For the planned comparison with the equal public average, private weighting corrected 21 errors and introduced eight. The difference was +2.37 percentage points (two-sided exact McNemar p = 0.0241). Against video alone, fusion gained 23 and lost 47 (−4.38 points, post hoc p = 0.00558). Macro recall is a secondary check over the 202 represented classes. All models could predict 223 labels.

These tests describe paired predictions from one fitted model on previously scored sources. The p-values assume independent source pairs and do not account for experiment selection, repeated dataset use or training variability. They provide no evidence for the original adaptive noise allocation rule. The proposed fusion weight and the earlier noise allocation weight have different functions.

The [earlier linear head](../head-only/README.md) achieved 2.19%, and the [earlier adaptive architecture](../FINDINGS.md) averaged 1.29%. The closest new linear control scored 1.82%. Differences in training sources, clipping and model design preclude a causal comparison across these studies. The 39.23% model queries pretrained text vectors for class names. It would be misleading to attribute the difference from 2.19% to noise reduction.

## Local experiment

We reused the [pinned VGGSound subset](../../fema-checks/sound/PLAN.md) and the separate audio and video features credited to EmbeddingGemma 2 in [the dataset card](https://huggingface.co/datasets/harpreetsahota/VGGSound/blob/03f24eccd8b29562f77dc9f23e1d23ea899d8574/README.md). We ran the [public text encoder](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) locally on the 223 class names with three fixed prompts. We used no private calibration set. Upstream training overlap is unknown. No raw media, embeddings, weights or keys are redistributed.

We simulated ten fixed clients with 282 records each. One encrypted update combined a clipped linear classifier gradient and a scalar measuring which public stream predicted the fitting label correctly. Their joint radius was 0.25. The noisy scalar gave 41.56% weight to audio and 58.44% to video. The encrypted sum agreed with the direct perturbed sum within 0.00001 per coordinate.

The distributed scheme reduced the theoretical standard deviation of noise in the sum by **64.64%** relative to ten independent draws calibrated for the same observer. In 250,000 synthetic coordinates the observed ratio was 0.3542 against 0.3536 expected. Adding fresh independent noise to the released sum gave 20 controls with the marginal distribution of the independent-noise sum in ideal arithmetic. They averaged 39.36% with public features and 1.72% for the linear classifier. Those controls share the base draw. They provide no independent replication or convincing utility difference.

## Scope of the privacy calculation

We simulated pairwise Gaussian cancellation based on [Allouah et al.](https://proceedings.mlr.press/v235/allouah24b.html). The [plan](PLAN.md) derives the conditional cost for this specific complete graph. The verifier computes the covariance from the 45 edges and independently checks the whitened sensitivity for each possible affected client. The observer can see the full tuple of perturbed messages. Pairwise noise and independent draws must remain hidden. A simulator with access to raw data or masks is outside this guarantee. With one client's incident masks exposed the conditional cost for a remaining slot rises from rho 0.12 to 0.132923. We make no collusion, dropout, secure setup or finite-precision guarantee.

**Two recent experiments.** Replacing one fixed fitting slot can affect either the previous 4,229-row head fit or the current 2,820-row fit. Source IDs were checked for disjointness. The two fixed-slot mechanisms together cost at most max(0.12, 0.12) = 0.12 in ideal zero-concentrated differential privacy. This gives epsilon at most 2.695160 at delta 0.000001 using the [earlier conversion](../../fema-checks/rebuild/PROTOCOL.md). Public label encoding and postprocessing the noisy update add no training queries. The guarantee assumes fixed cohort membership, vocabulary, upstream features and evaluation records. It does not address repeated individuals or test-record privacy.

**Earlier history.** There is no study-wide privacy guarantee. The historical section of the ledger is a separate calculation for one fixed fitting role within each rotation. It combines the [prior audit](../../fema-secondary/COMPOSITION.md), [allocation series](../results/accounting.csv), three noisy controls per start in the [diagnostic](../sound-noise/PLAN.md) and [discontinued training attempts](attempts.csv). At multiplier 0.25 each 24-step fit cost rho 192. At multiplier 1 it cost 12. From local logs we counted 400 completed fits at 0.25 and 190 completed at 1, charging ten potentially interrupted fits at 1 in full. This gives 15,840 per rotation for that series alone. The conditional historical subtotal is at most 16,047.955 per rotation for included messages. It is neither epsilon nor a bound on all disclosures. Older runs included unprotected fits, calibration, scoring and records in changing roles. Adding the per-rotation subtotals cannot account for those uses.

## Verify without retraining

From the repository root, use Python 3.12 with [the existing dependencies](../../fema-checks/real/requirements.txt).

    folder=fema-allocation/distributed
    python3 -B "$folder/replay.py"
    python3 -B "$folder/test_noise.py"
    python3 -B "$folder/study.py" test

The first command checks the counts, paired tests, costs and earlier comparisons. The other commands use synthetic data only. To check all public predictions and fusion scores independently, use authorized inputs from the [holdout instructions](../README.md), install [the encoder requirements](encoder-requirements.txt), and set MODEL to the local snapshot at the revision linked above. The encoder checks the checkpoint hash and operates offline.

    python3 -B "$folder/encode.py" "$MODEL" "$SOUND_CACHE" "$work/text.npz"
    python3 -B "$folder/test_scores.py" "$work/test.npz" "$work/text.npz" > "$work/replayed.csv"
    diff -u "$folder/paired.csv" "$work/replayed.csv"

The scores for the private linear classifier cannot be reconstructed from aggregate counts. The original noise draws were discarded. Only for a new study with its own privacy accounting, the command below runs a fresh fit and requires a new output directory. A second fit on overlapping records spends additional privacy budget.

    python3 -B "$folder/study.py" fit "$SOUND_CACHE" "$work/test.npz" "$work/text.npz" "$work/new-fit"
