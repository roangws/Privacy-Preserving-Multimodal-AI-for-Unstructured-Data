# Compact sound classification on VGGSound training features

## Question and limits

For B31, B33–35, B40 and B41 compare encrypted adaptive training with a centralized model in top-1 percentage points. Expect a loss against centralized training and smaller changes between matched noisy clear and encrypted training. Compare adaptive with uniform and fixed allocation, and both inputs with separately retrained one-input controls. Keep ties and adverse findings. This is new internal feasibility evidence with a shared architecture, separate from the movie and emotion tasks. There is no common privacy guarantee. Do not select a winning model, change classes or tune from evaluation results.

## Frozen inputs

We inspected the public feature schema and training label frequencies before this plan. No fitting or scoring has occurred. Use [Harpreet Sahota's VGGSound feature shard](https://huggingface.co/datasets/harpreetsahota/VGGSound/tree/03f24eccd8b29562f77dc9f23e1d23ea899d8574) and the [VGGSound authors' metadata](https://github.com/hche11/VGGSound/blob/9bbc7491c054a203e53584c0065df336e1322bb7/data/vggsound.csv). Credit Chen, Xie, Vedaldi and Zisserman, [ICASSP 2020](https://doi.org/10.1109/ICASSP40776.2020.9053174). Both sources designate [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No media or input vectors are redistributed.

- samples.json SHA-256 d4276518a13fa4041a25e27482794a9fe0754fe647b1ab5db2a5ec1d4ce42fc9
- vggsound.csv SHA-256 c1816c00a237afa4994e873e88f56bac206cbb285fddb05c564184b9c3d6e6ce

The shard contains mixed metadata. Decode only separate eg2_audio and eg2_video vectors for training clips, excluding joint features, relevance scores and official evaluation rows. Check each training clip against the unique official source, start time, label and split. Drop any source present outside training. Require 768 finite nonzero values per modality. Exclude sources with conflicting labels. Keep the earliest clip per source and remove exact repeated vectors in either modality in sorted source order. Keep all classes with at least 10 unique surviving sources. Abort below 100 classes or 4,000 sources. The shard, exclusions and upstream embedding training limit generalization.

## Fixed comparisons

Sort classes by name. Shuffle sources within each class with NumPy default_rng(81723) from sorted source order. Deal them cyclically across five blocks, continuing the offset between classes. Each source serves once for evaluation in a rotation. Use four blocks to fit, with no validation or model selection. Project and standardize using fitting rows only, as in the compact movie code, with PCA seed 82000 plus zero-based fold. Use one fixed random permutation of fitting rows per fold with seed 83000 plus fold, then split into ten near-equal clients weighted by example count.

For each fold use three paired initializations 84001–84003 and independent Gaussian draw seeds 85000 + 100 times the zero-based fold + initialization index 1–3. Use the same starting weights and matched perturbation draws across conditions. Two 48-input encoders each produce two 16-wide tokens. Bidirectional cross-attention and a linear head yield one logit per class. Use cross-entropy, argmax with first-class tie breaking, 24 full-batch Adam updates at 0.02 and no early stopping. Compare centralized, clients without clipping, clipped clients, clear adaptive, encrypted adaptive, encrypted uniform, encrypted fixed 60/40 audio/video, encrypted adaptive audio only and video only. Zero the omitted projected input at all stages, retaining biases. Complete all fitting in each worker before scoring its evaluation rows.

Clip client mean gradients separately for the two encoders and head at norm 0.25 in the clipped and perturbed arms. Add the compact model's 0.002 Gaussian scale to the head, scaling each encoder by sqrt(0.5/share). Start adaptive at equal shares and set the next audio share to 0.5 + 0.15(a−b)/(a+b+1e−12), using the aggregate perturbed encoder norms. Video receives the remainder. Use the movie study CKKS context with a separate public-context addition process. Split the 3,136 + 33 times class count coordinates into blocks of at most 4,096, ten messages per block. Compare the decrypted sum to the direct sum at every update. Do not alter the existing movie driver.

Report mean top-1 accuracy and macro recall in percent and paired gaps in points. Average initializations within a fold, then weight the five folds equally. Report paired fold SD, per-fold differences and pooled top-1 as a check. Require all classes present per fold. Retain aggregate class supports and correct counts. Compare clear and encrypted adaptive predictions, not just their accuracies. Keep per-source identifiers, embeddings, predictions, fitted parameters and keys private.

## Resource limits

Use five local CPU workers at most with one addition process each and one computational thread per process. Run on AC power with normal memory and thermal status, 4 GiB free minimum and a 240-second limit per worker. Stop at 13:40 Pacific on 31 December 2026 or earlier on a failed check, nonfinite output, missing pair, leakage or maximum absolute sum error at least 0.00001. Verify independent score counts, grid completeness, disjointness, packing and negative controls. Do not retry to improve a score. A software failure and its correction must be recorded.
