# Synthetic integration check for a complete update path

## Scope and hypothesis

This prospective check addresses B27, B33, B35, B40 and B41. Can a compact, explicitly specified implementation of the proposed sequence reproduce the corresponding clear arithmetic over multiple training rounds? A passing result requires agreement at the transmitted update, updated parameters and model outputs. It cannot recover an earlier implementation, establish differential privacy, demonstrate a clinical or deployment outcome, or estimate a task score.

## Design fixed before execution

Use PyTorch CPU float64, a separate public-context addition process and TenSEAL CKKS. Use ten local clients. Generate independent standard normal tokens for two modalities with shapes (3,4) and (2,5) per example. The artificial binary target is the sign of the sum of the first channel means across the two modalities. Mask the second modality only after computing targets in the masking control. No real examples or held-out evaluation. Two linear encoders with tanh produce width-six tokens. Apply bidirectional scaled dot-product cross-attention and concatenate both means for a linear binary logit. Use mean binary cross-entropy and one gradient evaluation per client per round.

Cross seeds 7701–7704 with three conditions and two allocation policies. Use six rounds per trajectory, giving 24 trajectories and 144 recorded rounds. Equal clients have six examples each. Unequal clients have 2 through 11 examples. Masked clients use the unequal inputs with modality B set to zero at even-indexed clients. Reuse the same initialization and standardized artificial noise draws across the two policies and both arithmetic paths per condition.

Clip each client gradient separately by encoder and head to L2 norm 0.25. Add artificial Gaussian noise with standard deviations of 0.01 on all three blocks in the uniform control. In the adaptive fixture use the previous noisy aggregate's encoder block norms to set the first scale to 0.01 times (1 + 0.25 times their normalized signed difference), the second with opposite sign and the head at 0.01. Start at equal scales. This arbitrary bounded rule tests propagation of state only. There is no budget matching or utility ranking. Deterministic public seeds are suitable only for this synthetic test.

Weight each perturbed contribution by its local example count divided by total examples. Compare two independently evolving models. One uses a direct weighted sum and one applies the decrypted CKKS sum. Use step size 0.1 for both. Follow the [existing arithmetic settings](../PROTOCOL.md). The harness holds the decryption key, sends only serialized ciphertexts to the coordinator and decrypts a single reply per round. No keys or individual updates are stored.

## Independent controls and thresholds

- At initialization compare the pooled gradient against the weighted mean of unperturbed local gradients. Require maximum absolute error below 1e-10. Check one central directional derivative by a symmetric step of 1e-5 with absolute error below 1e-7.
- Compare the decrypted sum with a direct sum of the exact contributions of that round. Require maximum absolute error below 1e-5. Require maximum model parameter and logit differences below 1e-5 between the independent paths after every update. Record decision differences without treating the sign of a near-zero logit as a numerical tolerance.
- Check clipping, finite values and positive payload sizes. Confirm the adaptation actually changes scales after the first round. For unequal counts, report how far an intentionally unweighted clean gradient differs from the pooled reference. Require at least one discrepancy over 1e-8. In equal-count conditions the unweighted control must agree within 1e-10.
- Reject missing, repeated, stale or misaddressed client slots before transmission. These are local metadata checks only. They provide no message authentication.

## Execution limits

Use Python 3.12 and the three direct dependency pins. One training process and one coordinator, single numerical thread per process. CPU only, no downloads or training of a full research model. The worker must finish within 235 seconds and the local supervisor stops at 240 seconds or 19:40 UTC on 31 December 2026, whichever comes first. Abort on resource pressure, power loss, nonfinite values or worker failure. Preserve completed rows and failed checks. Do not adjust thresholds or select favorable seeds. An independent offline audit may verify saved records. Publish only source, plan, aggregate numerical diagnostics and limitations.
