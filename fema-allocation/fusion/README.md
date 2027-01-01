# Three fusion checks on the same 548 VGGSound sources

**The public joint audio/video vector scored 46.17%, the highest accuracy observed here.** It corrected 25 errors relative to video alone and introduced 11, for a gain of 14 correct answers (2.55 percentage points). After accounting for all three comparisons, the evidence fell short of the planned significance threshold. This result describes a frozen public encoder. It does not demonstrate superiority of FEMA's private training or adaptive noise allocation.

[Plan committed before scoring](PLAN.md) · [Paired tests](paired.csv) · [Earlier results](previous.csv) · [Counts](counts.json) · [Encrypted sum checks](encrypted.json) · [Repeat timings](timing.csv)

| Method | Correct | Accuracy | Macro recall | Difference vs video (points) | Adjusted p vs video |
|---|---:|---:|---:|---:|---:|
| Earlier private weighting | 215 | 39.23% | 41.98% | −4.38 | Reference only |
| Video alone | 239 | 43.61% | 45.27% | 0 | Reference |
| Confidence gate | 238 | 43.43% | 45.42% | −0.18 | 1.000 |
| 90% video and 10% audio | 242 | 44.16% | 46.82% | +0.55 | 1.000 |
| Joint audio/video vector | 253 | 46.17% | 47.87% | +2.55 | 0.0865 |

The confidence gate used the previously released private mixture on 185 examples where the gap between the best two video scores was at most 0.01. It used video alone elsewhere. Compared with video alone, 13 predictions improved and 14 worsened. Fixed video-dominant weighting improved seven and worsened four. For the joint method, we matched the existing eg2_av vector to the exact test clip using the source ID, earliest start, class label and both original modality vectors.

All three methods surpassed the [previous private weighting](../distributed/README.md) on this subset by 4.20, 4.93 and 6.93 percentage points, respectively. The corresponding adjusted p-values were 0.00121, 0.00121 and 0.0000176. Those comparisons concern predictions on the same test examples. The historical 1.29% and 2.19% scores use different training protocols and are descriptive references only.

The two-sided exact McNemar tests use discordant pairs. Holm correction applies separately to the three tests against each reference. For joint versus video the unadjusted p-value was 0.0288. The analyses assume independent source pairs. These sources have been evaluated repeatedly and the rules were motivated by earlier results. No independent replication, security advantage or equivalence is established. Macro recall averages the 202 classes present among the 223 possible outputs.

## Privacy and computation

The new rules never query private fitting records. Only the confidence gate uses an earlier private output. Reusing this scalar and the three frozen public representations adds **zero training privacy cost**. Under the [earlier assumptions and exclusions](../distributed/README.md), the last two disjoint fixed-slot fits together retain rho 0.12, or epsilon at most 2.695160 at delta 0.000001. This does not extend protection to the historical studies, test examples, original recordings, or upstream pretraining.

For the two weighted sums, a local client computed the score weights and encrypted the weighted vectors separately. A separate process with a public CKKS context added the ciphertexts and the local client decrypted the sums. In the first run and five additional runs with fresh contexts, **no top-one predictions changed**. The largest observed absolute error was below 0.00000002. Across the five repeats, median encrypted wall time for 548 examples was 0.237 seconds for the gate and 0.234 seconds for 90/10. Each used about 29.8 MB of serialized ciphertext in both directions combined. Plain array addition took about 0.024 milliseconds per batch.

These are local functional checks. Timing includes encryption, serialization, local communication, addition and decryption. It excludes key setup, embeddings, score construction, network deployment and the confidence decision. The joint vector needs both modalities available together and was scored locally without an encrypted addition. The checks say nothing about securing a joint encoder across separate data owners.

## Reproduce

From the repository root, verify the published counts, adjusted p-values and comparison tables using the standard library.

    python3 -B fema-allocation/fusion/replay.py

To rerun scoring with authorized inputs, use the fixed [test selection](../README.md) and the [public text encoder instructions](../distributed/README.md). Use the pinned samples.json from the [credited VGGSound shard](https://huggingface.co/datasets/harpreetsahota/VGGSound/tree/03f24eccd8b29562f77dc9f23e1d23ea899d8574). This step reads the already prepared test and text files and extracts only matching test embeddings from the shard. It performs no training. Use Python 3.12 with the [pinned packages](../../fema-checks/real/requirements.txt).

    folder=fema-allocation/fusion
    python3 -B "$folder/evaluate.py" "$work/test.npz" "$work/text.npz" "$INPUT/samples.json" "$work/fusion"
    diff -u "$folder/counts.json" "$work/fusion/counts.json"
    python3 -B "$folder/verify_local.py" "$work/test.npz" "$work/text.npz" "$INPUT/samples.json" > "$work/repeats.csv"

Use a fresh output directory. Timing, ciphertext lengths and numerical errors vary. The aggregate verifier checks arithmetic and cannot infer the original predictions from counts alone.
