# Who sees what in the compact experiment?

The simulation tests whether encrypted sums give comparable updates and predictions. A single local program prepares all inputs, runs every client, retains the decryption key and measures the results. The program can already see each contribution before encryption. The second process performs addition. This division of work does not establish confidentiality against the machine operator or a privacy guarantee for the published outputs.

## Pooled fitting creates a dependency across clients

[Fixed plan](PROJECTION.md) · [Synthetic measurements](projection.csv) · [Test code](projection.py) · [Offline verification](audit_projection.py)

We checked the same [projection function](study.py) on artificial inputs at both feature widths across 11 split layouts. No movie features or labels entered this test.

| Change to synthetic data | Result in the recorded run |
|---|---|
| Fit using the fitting rows alone | The fitting coordinates were identical in all 22 cases. |
| Shift validation or evaluation features separately | The fitting coordinates stayed identical in all 44 perturbations. The altered inputs themselves changed after projection. |
| Incorrectly center using every row | The mean of the first coordinate moved in every control, by the expected shift times the fraction of affected rows. |
| Replace one fitting row and refit the pooled transform | All nine other clients showed a change in the inner products of their projected examples in every case. |
| Keep the original transform fixed after replacement | The unchanged clients' sampled inputs kept identical projected coordinates. |

The replacement affected all 198 client comparisons. For each we took the maximum absolute change in the inner products of the first 16 projected examples, including self-products. The smallest such maximum was 0.210 and the largest was 7.006. The threshold was 0.000001. Inner products distinguish a change in geometry from a rotation or sign change. These comparisons reuse synthetic inputs. They are neither independent draws from a population of clients nor estimates of harm.

The fitting-only check concerns which rows influence preprocessing. The cross-client check concerns which contributions can change after a fitting row is replaced. A privacy calculation for this code would need to justify its sensitivity bound through pooled preprocessing. It cannot simply assume the other nine clients receive unchanged inputs. A future study could fix the transform using independent public inputs or explicitly include estimation of the transform in its privacy analysis.

## Observations and publication boundaries

| Observer | What the implementation makes available | Remaining question |
|---|---|---|
| Local experiment driver | All cached arrays, selection and duplicate decisions, pooled fitting transforms, simulated client batches, unperturbed gradients, weighted messages, direct sums, decrypted sums, model parameters and predictions | What party, if any, would be trusted with each of these in a deployment? |
| Addition process | A public CKKS context, ten serialized ciphertexts per encrypted step in client order and the encrypted result. Its reply includes processing time. | The process has no decryption key in the supplied context. It shares a host and user account with the driver. The test does not enforce system isolation, independent client identities or decryption authorization. |
| Validation and evaluation code in the driver | Validation labels select a threshold for every fit. Evaluation labels contribute to counts, diagnostic scores and resampling. | What privacy unit, neighboring records and release policy apply to validation and evaluation data? |
| Readers of the public records | Protocols, seeds, selection totals, thresholds, per-fit scores, aggregate confusion counts, timing, traffic and numerical diagnostics. Additional releases include clipping totals, share ranges, per-genre counts, resampled means and similarity counts. | Aggregate publication alone gives no formal guarantee. A proposed analysis must distinguish new queries from transformations of previously released results. |

**Source trace.** [Study driver](study.py) covers selection, preprocessing, fitting and key custody. The [addition worker](../aggregate.py) checks that its context is public and that ten messages arrived. The [replay](attribution.py) produces genre counts and resamples. The [reserved comparison](fresh.py) uses the centralized validation threshold as an extra control. The [similarity screen](similarity.py) makes additional aggregate observations on the original features. The [exclusion bounds](bounds.py) use existing aggregate counts only.

The noise seeds are public and draws are paired across comparison arms. All ten simulated clients participate in every distributed step. The adaptive share uses prior perturbed aggregate norms. No protected release history has been established for those inputs. The study has no verified accounting of all observer-visible outputs, neighboring dataset convention or run-level privacy budget. The number of encrypted additions does not specify the number of privacy releases. The separate [accounting examples](../accounting/README.md) use synthetic schedules only.

## Repeat the preprocessing checks

Use the pinned [dependencies](requirements.txt) from this directory. The test requires no dataset or cache path. The audit checks the saved results against the split grid and analytical controls and rejects eight corrupted cases. Floating-point values from a rerun may vary with the numerical backend.

~~~sh
python3 audit_projection.py
out=$(mktemp -d)
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 projection.py "$out/projection.csv"
~~~

In the CSV, direct_error compares fitting-only and original fitting outputs. The valid and eval columns give maximum fitting drift, maximum change on the altered rows and the incorrect centering control. Frozen_drift measures change under a fixed transform. Frozen_error compares that transform with the original projection. The final columns give the count of changed clients and the range of their maximum absolute inner product changes across the nine other clients.
