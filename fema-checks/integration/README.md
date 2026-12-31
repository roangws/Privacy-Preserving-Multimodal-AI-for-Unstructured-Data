# Multi-round integration of the FEMA update path

[Protocol fixed before execution](PROTOCOL.md) · [144 round records](rounds.csv) · [Training code](run.py) · [Verifier](verify_integration.py)

**Scope.** This compact test uses invented inputs, ten simulated clients and 79 trainable parameters. It exercises a proposed implementation of the sequence from two local encoders through bidirectional cross-attention, local differentiation, block clipping, artificial noise, encrypted addition and a new global model. The original implementation is unavailable.

## What the paired runs showed

Twenty-four pairs of models started from identical parameters. Each pair trained for six rounds with matched artificial noise draws. The clear and encrypted models used their own updated parameters and previous aggregate in subsequent rounds. The models agreed on every binary decision for the synthetic inputs used during training. These are agreement checks, with no held-out accuracy measurement.

| Input condition | Rounds | Largest sum error | Largest parameter difference | Largest logit difference |
|---|---:|---:|---:|---:|
| Equal client sizes | 48 | 2.740e-8 | 3.599e-9 | 4.913e-9 |
| Unequal client sizes | 48 | 2.330e-8 | 4.730e-9 | 4.349e-9 |
| Unequal sizes, B masked at five clients | 48 | 2.255e-8 | 4.069e-9 | 5.288e-9 |

Each error is a maximum absolute difference. All were below the prespecified 1e-5 tolerance. The sum check directly compares the encrypted sum with a clear sum of those exact inputs. The parameter and logit comparisons include accumulated differences between the independently evolving models.

**Weighting control.** Before clipping and perturbation, weighting client gradients by counts reproduced the pooled gradient to within 4.17e-17. Deliberately giving unequal clients equal weight produced a maximum difference of 0.05674 in a gradient coordinate. That difference concerns the optimization target. Equal client weighting can be appropriate when the target gives each client equal importance. The original weighting must be documented.

**Independent checks.** The maximum directional derivative discrepancy at initialization was 7.55e-12. The sender rejected four malformed slot lists before transmission. Fifteen deliberate changes to the saved round records were rejected by the verifier.

## How to inspect a row

- The keys are seed, regime, policy and step. The rows cross four initialization seeds, three input regimes, two scale policies and six steps. The 144 rounds are correlated observations.
- The pooled, unweighted and directional errors are initial controls repeated across rows of the same seed and regime. Count them once per such combination.
- The scale columns track block A in the clear path and its absolute difference from the encrypted path. The clipping column is the largest norm after clipping and before adding noise.
- The sum, parameter and logit columns are maximum absolute errors. Decision differences count disagreements at the zero-logit boundary. Upload sums ten serialized contributions. Reply is one serialized sum. Both sizes are in bytes.
- Masking replaces the second input with zeros after target generation. The encoder still has a bias. This fixture tests the pipeline under zero inputs, not robustness to missing modalities in practice.

## Limits and reproduction

The artificial noise uses public seeds. It must never be used to protect private inputs. The adaptive rule is a bounded test of state propagation with no privacy-budget matching, utility ranking or formal privacy claim. All processes run on one machine. A public-context worker adds ciphertexts and a separate local harness decrypts the sum. This does not test a real deployment or its security.

From this directory use Python 3.12 and the standard library for the first two commands. For a fresh run, install the exact direct dependencies in [requirements.txt](requirements.txt) in a separate environment. The output file must be new. Ciphertext randomness can change numerical errors and sizes between runs.

~~~sh
python3 verify_integration.py
python3 test_verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 run.py fresh.csv
python3 verify_integration.py fresh.csv
~~~
