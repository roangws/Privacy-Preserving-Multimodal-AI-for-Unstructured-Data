# Distributed noise and frozen public encoders for FEMA

Fix the following exploratory design before any new scores. Stay on the 223-class FEMA sound task and the existing external subset of 548 sources. This is a compact mechanism and fusion ablation. No claim about historical performance or a fresh evaluation.

## Split and public reference

Use the same frozen [EmbeddingGemma 2 audio and video features](https://huggingface.co/datasets/harpreetsahota/VGGSound/tree/03f24eccd8b29562f77dc9f23e1d23ea899d8574). Encode only the public class names locally with [the matching checkpoint](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e). For each class, average the unit embeddings of its bare name, its Classification prompt and its SearchQuery prompt, then normalize. Compare the two individual cosine classifiers and their equal average. No calibration or learned preprocessing. Use training folds indexed 0 and 1 (2,820 rows), unused in the [last one-step study](../head-only/PLAN.md), shuffled with seed 91234. No reuse of that study's 4,229 training slots. Verify disjoint sources before fitting. These records appeared in older experiments in different roles. The current work cannot repair the historical lack of a release-wide guarantee.

## One encrypted training query

Use ten fixed clients. For each row concatenate the negative gradient for the prior zero-initialized linear sound head (norm clipped at 0.24) and 0.07 times the difference in correctness between the public audio and video classifiers. Their joint norm is at most 0.25. This learns one private fusion coefficient alongside the linear head. Use a sigmoid of ten times the perturbed mean difference as audio weight, and its complement for video. Report the linear head separately. Preserve the previous encrypted sum check at 1e-5. No raw support or gradients leave the local simulator.

Use the pairwise cancellation idea of [Allouah et al. (2024)](https://proceedings.mlr.press/v235/allouah24b.html). Let s = 0.5/sqrt(2 × 0.12). Each client draws independent noise of variance s²/8 in each coordinate. Each unordered pair adds and subtracts one shared independent Gaussian vector of variance 7s²/16. The resulting client covariance in units of s² has eigenvalues 1/8 along the common direction and 4.5 in its orthogonal complement. The inverse diagonal equals 0.1/(1/8) + 0.9/4.5 = 1. Thus replacement of one fixed fitting slot costs at most rho 0.12 even for an observer of all ten noisy messages under the ideal Gaussian model. Noise draws must remain hidden. No client collusion, dropout or access to shared masks is covered. Simulate locally without a production secure exchange claim. Check the covariance numerically and against independent synthetic simulations before fitting.

For the two most recent one-step studies use parallel composition on disjoint fixed slots. Give earlier fixed-role costs separately, including attempts in the discontinued study. No budget for a second fit on these records. The upstream encoder, cohort selection, repeated persons, raw operator, finite arithmetic and evaluation data remain outside the conditional guarantee.

## Readouts and decision rule

The primary test compares the private fusion score to the equal public average on the same sources. Report paired gains and losses and an exact two-sided McNemar test. Require a positive difference and p below 0.05 for evidence on this diagnostic, conditional on the fitted model. The earlier external results are descriptive references. The new training cohort and classifiers differ.

Quantify the change in aggregate noise relative to independent clients. Compare both the new private fusion and linear head with 20 independent-noise controls simulated by adding variance (10 − 10/8)s² to the already perturbed sum. Each has the target marginal sum law in ideal arithmetic. These are correlated postprocessing draws, not independent retrainings. Include all scores and the fixed public reference. Keep null outcomes and do not attribute public transfer gains to private fitting. Release only research code and aggregate checks, scores and counts.
