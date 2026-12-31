# MM-IMDb · Supervised repeat

**Engineering checks passed.** 35 comparison fits, 5 additional encrypted fits, 50 encrypted update rounds and 10 separate shadow checks. No official test labels were scored. The manuscript was not edited.

Each row uses five seeds on one development split. Values are means ± sample standard deviations on a 0–100 F1 scale. They are not percentages of baseline accuracy.

| Condition | Micro-F1 | Macro-F1 |
|---|---:|---:|
| Plot only | 44.225 ± 0.073 | 10.376 ± 0.038 |
| Poster only | 42.842 ± 0.088 | 9.405 ± 0.082 |
| Centralized fusion | 47.612 ± 0.100 | 13.340 ± 0.082 |
| Federated fusion | 47.612 ± 0.100 | 13.340 ± 0.082 |
| Clipping only | 42.527 ± 0.070 | 8.758 ± 0.044 |
| Equal noise allocation | 42.277 ± 0.089 | 8.601 ± 0.032 |
| Adaptive allocation | 42.535 ± 0.175 | 8.751 ± 0.117 |
| Adaptive with encrypted sums, fresh noise | 42.452 ± 0.174 | 8.715 ± 0.126 |

## Interpretation

Adaptive minus fixed noise allocation averaged +0.258 micro-F1 points. The adaptive rule scored higher for 5 of 5 seeds. Paired differences were +0.127, +0.243, +0.119, +0.433, +0.370. This exploratory comparison alone cannot establish an adaptive advantage.

The identical centralized and federated scores are a control. This experiment uses synchronized full gradients with all clients at the same model. The earlier pilot used local mini-batch steps, so its scores answer a different question.

The encrypted extension used fresh noise. Its decrypted aggregates drove the model. The largest absolute error against a direct sum of the same numbers was 4.49e-08. Mean time for encryption, serialization, addition and decryption was 0.705 s per round. Mean serialized client uploads totaled 82.85 MB per round. No real network transfer was measured.

The theoretical accountant estimate is ε ≈ 2.296 at δ = 0.00001 for one ideal noisy trajectory under the stated replacement model. It covers neither the whole sweep nor any raw diagnostic output. This machine simulated all roles and held the key. No deployed privacy, end-to-end security, or patient-level guarantee has been established.

## Scope and reruns

See the [protocol](../protocol.md), [run manifest](record.json), [encrypted progress](events.jsonl) and [verifier](../verify.py). The encrypted extension followed the original comparison with five additional fits. All clients supplied independent noise contributions. Only the summed encrypted vector was decrypted by the simulated key holder. The code also computed clear reference sums locally to test correctness. The encrypted and clear scores use different noise draws, so their difference does not measure numerical encryption error.

The source and configuration identify each run directory. Random noise is freshly generated and its seeds are not saved. Do not expect bit-identical new private fits. Read saved outcomes for exact prior scores. Keep the cached input arrays private and excluded from Git.

Run `python3 repeat.py` from the parent directory to check the repeat against its archive.
