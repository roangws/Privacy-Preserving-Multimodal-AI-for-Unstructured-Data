# Compact audio and video evaluation

**Both inputs helped.** On the selected VGGSound training sources, the encrypted adaptive model scored 50.95% top-1 accuracy. Its audio-only and video-only controls scored 25.77% and 35.52%. Centralized training scored 52.67%. The adaptive model trailed centralized training by 1.72 percentage points on average and received no consistent benefit from adapting the noise shares.

[Plan fixed before fitting](PLAN.md) · [Source counts](selection.json) · [All comparisons](summary.csv) · [135 fits](fits.csv) · [Per-class counts](support.csv)

| Condition | Top-1 accuracy (%) | Macro recall (%) |
|---|---:|---:|
| Centralized | 52.67 | 42.73 |
| Client split | 52.67 | 42.73 |
| Client split with clipping | 52.67 | 42.73 |
| Adaptive, clear | 50.95 | 37.27 |
| Adaptive, encrypted | 50.95 | 37.27 |
| Uniform, encrypted | 50.97 | 37.30 |
| Fixed 60/40 audio/video, encrypted | 50.88 | 37.18 |
| Audio only, encrypted adaptive | 25.77 | 14.02 |
| Video only, encrypted adaptive | 35.52 | 22.01 |

The top-1 gap to centralized training was negative in all five fold means and in 14 of 15 individual pairs. Its sample SD across fold means was 0.39 points. Both inputs beat either single-input control in 15 of 15 pairs. Each control was retrained with the other projected input set to zero and the same architecture and biases. This comparison does not isolate attention. Adaptive tied uniform on the number correct in 11 pairs and lost in four. Adaptive minus uniform averaged −0.019 points. There was no clipping at the specified bound.

Clear and encrypted adaptive predictions agreed on all 21,147 source-by-initialization decisions. This is a numerical agreement check on 7,049 sources. Five encrypted conditions, 15 fits each and 24 steps per fit produced 1,800 encrypted updates. Each client contributed 10,495 gradient coordinates packed in three blocks. Median combined uploads and single replies per update for encrypted adaptive fits were 9.94 and 0.99 MB, using medians of within-fit means. These are local payloads. The program sees the individual gradients, simulates the clients and holds the decryption key. The study establishes no privacy guarantee.

[Accuracy by class frequency](CLASS-CHECK.md) shows a reversal within this sample. Relative to centralized training, encrypted adaptive accuracy was 13.89 points lower for classes with 10–19 videos and 2.90 points higher for classes with at least 40. Uniform allocation showed a similar pattern. This exploratory comparison reuses the same predictions.

## Inputs and exclusions

The [feature provider](https://huggingface.co/datasets/harpreetsahota/VGGSound/tree/03f24eccd8b29562f77dc9f23e1d23ea899d8574) identifies EmbeddingGemma 2 as the upstream encoder. The provider reports sampling one frame per second up to 32 frames and using up to 30 seconds of audio. We used separate 768-dimensional vectors and excluded the joint embedding. The extraction and upstream training corpus were not independently verified. The first shard is a convenience sample. Performance on the complete dataset, novel upstream sources and the official evaluation split is unknown.

Of 9,258 training clips, 7,576 unique source videos remained after grouping. We excluded eight with conflicting labels and 14 further sources with repeated vectors. The minimum-support rule removed 505 sources. We retained 7,049 videos from 223 of the 309 initial classes, one clip per source. Fold sizes were 1,410, 1,410, 1,410, 1,410 and 1,409. Similar content from different source videos could remain. No historical experiment was recovered.

## Verification and local reproduction

Run `python3 fema-checks/sound/audit_sound.py` from the repository root with Python 3.12. Only aggregate counts and the standard library are needed. Class columns use alphabetic order of retained labels. The verifier checks 30,105 class counts, five folds, three seeds and nine arms, then reconstructs top-1 accuracy, equally weighted class recall and the paired differences. The pooled column is a count-weighted check across all decisions. The primary columns use equal fold weights. Repeated fits and overlapping training sets preclude an independent-sample interpretation.

To repeat training, use Python 3.12 with the [pinned environment](../real/requirements.txt). Obtain only the two files identified in the plan. Keep them and all local outputs outside this checkout. In the commands below, set INPUT to their directory and OUT to a new private directory. Paths are relative to the repository root.

~~~sh
mkdir -p "$OUT"
python3 fema-checks/sound/prepare.py "$INPUT/samples.json" "$INPUT/vggsound.csv" "$OUT/private.npz" > "$OUT/selection.json"
for fold in 1 2 3 4 5
do
    python3 fema-checks/sound/train.py "$OUT/private.npz" "$OUT" "$fold"
done
python3 fema-checks/sound/audit_sound.py --assemble "$OUT"
~~~

The original measurement launched the five folds concurrently on one Apple M5 Pro. The commands above run sequentially. Wall time, payload sizes and approximate encrypted arithmetic may vary. The feature set and summary do not include any emotion-recognition results.

## IEMOCAP engineering check plan

B31 and B34. In the absence of an authorized release, test only whether an evaluation pipeline can keep paired audio and face features aligned and hold entire sessions and speakers apart. Use artificial records only. No attempt to infer, simulate or report actual IEMOCAP accuracy. Test five two-speaker sessions and three partitions per rotation. Require one evaluation appearance per utterance, strict identity and session agreement, four specified categories with explicit treatment of excited and ambiguous cases, unweighted recall and top-1 arithmetic. Exercise all nine training paths, including encrypted summation, on one artificial split. Reject deliberately altered joins, overlaps, missing labels, nonfinite inputs and scoring errors. Stop on any failed invariant or sum error at least 0.00001. Limit to one CPU worker and one addition process for 120 seconds on AC with normal resource status before 13:40 Pacific. Record diagnostics only.

### Artificial-session results

[Fixture code](iemocap_fixture.py) · [Checks only](iemocap-checks.csv)

We created 360 artificial records in five sessions with ten invented speakers. The fixture retained 300 records, merged the artificial excited label into happy and excluded 60 ambiguous examples. It used anger, sadness, neutral and happy categories. Every retained artificial utterance appeared in evaluation once across the five rotations. Session and speaker sets were disjoint across fitting, validation and evaluation in each rotation. Twelve malformed joins, partitions and scoring inputs plus one nonfinite feature case were rejected.

A single artificial split exercised all nine training paths, including 120 encrypted additions at the update level. The data have no intended relationship to participant performance. These checks yield no IEMOCAP results. A future real evaluation requires [USC access](https://sail.usc.edu/iemocap/release_form.php) and compliance with the applicable research agreement, including any required consultation. No participant data were retrieved or shared.

Run `python3 fema-checks/sound/iemocap_fixture.py` for the standard-library checks or append `--exercise` in the pinned training environment for the synthetic training path.
