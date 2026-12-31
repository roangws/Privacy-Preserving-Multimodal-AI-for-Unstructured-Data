# MM-IMDb feature study · Fixed analysis plan

## Question

Can a small two-encoder model with bidirectional cross-attention complete encrypted training on real MM-IMDb features, and how does its genre prediction compare with matched controls? The primary descriptive contrast is encrypted adaptive versus centralized micro-F1. The numerical control is encrypted versus clear adaptive aggregation. Secondary comparisons cover uniform and fixed unequal allocation. No superiority hypothesis will be selected after scoring.

This is a new local feasibility study for B27, B31, B33, B34, B35 and B40. It is not a replication, a test of raw encoders, a formal privacy analysis or an evaluation of any other dataset. Results may be negative. No architecture, thresholds, seeds, number of steps or splits may be revised after seeing evaluation scores.

## Inputs and sample

Use the existing local read-only cache of [MM-IMDb](https://github.com/johnarevalo/gmu-mmimdb) plot and poster features, IMDb identifiers and 23 genre labels. Verify all four raw array digests against [the input manifest](../../local-pilot/input-checks.json). The cache contains the first 18,160 rows from the source HDF5 file. Check its integrity, then restrict all analysis, feature checks and sampling to the first 15,552 rows, the training partition. Never load the separate official test file. No external data retrieval.

Use NumPy default_rng(481628) to permute training rows. In that order retain the first 3,000 finite, nonzero paired feature rows with unique IDs, unique exact plot vectors and unique exact poster vectors. Discard a candidate if any one matches a previously retained item. This filter cannot identify semantic near-duplicates and changes the target population. Preserve the number of skipped candidates by reason. No label-dependent selection.

Split the retained order into five blocks of 600. Rotate the evaluation block once per fold. Use the next block cyclically for threshold validation and the other three for fitting. Thus 1,800 fit, 600 validation and 600 evaluation movies per fold. Split fitting rows into ten equal simulated clients. Two initializations per fold (8911 and 8912). All policies use the same items and initialization per pair.

## Model and optimization

Center each modality on fitting rows only. Fit a separate randomized PCA per modality using torch.pca_lowrank with q=56, three power iterations, seed 49200 + zero-based fold before fitting both. Keep 48 components and divide by their fitting standard deviations with a floor of 1e-6. Use two learned affine encoders, each mapping 48 values to two width-16 tokens via tanh. Compute scaled dot-product cross-attention in both directions, mean pool the two token sets, concatenate and use a linear 23-logit head. These tokens are learned projections of fixed features. They are not words or image regions.

Use CPU float64, mean binary cross-entropy over items and labels and 24 full-batch Adam steps with learning rate 0.02 and other PyTorch defaults. The coordinator applies Adam after a single client gradient per round. No early stopping or model selection. No tuning on the evaluation folds. Report a constant-label baseline predicting the genres seen in at least 20% of fitting rows.

| Arm | Definition |
|---|---|
| centralized | Pooled gradient without clipping, perturbation or encryption |
| uniform | Encrypted sum with equal noise scales |
| fixed | Encrypted sum with fixed unequal shares 0.6 and 0.4 |
| adaptive_clear | Weighted clear sum with a changing allocation |
| adaptive | Encrypted sum with the same changing rule |

For the four distributed arms clip each client's gradient to L2 norm 0.25 per encoder and head. Add independent Gaussian draws scaled by 0.002 to each head coordinate. For encoder shares w and 1−w multiply this scale by sqrt(0.5/share). In the adaptive arms start at w=0.5. Then use w=0.5+0.15(a−b)/(a+b+1e−12), where a and b are the previous perturbed aggregate encoder norms. Use matched standardized noise draws across arms from seed 700000 + 100 × fold index + initialization. Equal reciprocal variance sums across the two blocks are an arithmetic control only. Public reproducible noise seeds, shared randomness, global preprocessing and this protocol provide no differential privacy guarantee.

Use the [existing CKKS settings](../PROTOCOL.md) with one public-context worker receiving ten ciphertexts and returning the encrypted sum of contributions each weighted by 0.1. The harness holds the decryption key. One machine, no deployment-security claim. Compare each decrypted sum to the direct sum of the same ten perturbed contributions. Flag any coordinate error at or above 1e-5. Also report divergence of final clear and encrypted adaptive logits and decisions. Do not discard differences from the analysis.

## Evaluation and stopping rules

For each arm choose a single sigmoid threshold from 0.10, 0.15, …, 0.50 by maximum micro-F1 on that fold's validation rows. Resolve exact ties toward the larger threshold. Freeze all decisions in the fold before scoring its evaluation labels. Record aggregate TP, FP, FN and exact matches, micro-F1 and macro-F1 over all 23 labels with undefined F1 set to zero. Use a 0–100 scale. Report per-fold means over initializations, equal-weight means across folds, signed paired differences and their descriptive fold sample standard deviations. Compute retention from the ratio of means. Do not pool folds as independent experiments. No pivotal test, confidence claim or test-set selection. Preserve incomplete or unfavorable outcomes.

Run locally with pinned CPU dependencies and a single numerical thread, one coordinator, 235 seconds per worker, external cap 240 seconds, stop by 19:40 UTC on 31 December 2026. Abort for resource pressure, failed input verification or nonfinite quantities. If necessary resume uncompleted folds only with the same plan and disclose it. Only distribute aggregate diagnostics, code and notes. No data, item-level identifiers, predictions, private keys or weights.
