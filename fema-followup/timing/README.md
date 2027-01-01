# Matched local timing check

This supplementary experiment measures wall time and serialized payloads on synthetic arrays matching the fitting shapes of the three tasks. It uses no recordings, embeddings, movie records or evaluation files. It estimates local implementation costs only. The model's accuracy, any privacy guarantee, real network transfer and time to a target score lie outside this experiment.

## Reproduce

Use the compact [FEMA sources at the pinned commit](https://github.com/roangws/Privacy-Preserving-Multimodal-AI-for-Unstructured-Data/tree/6abde9122c31608fabcf43e340f8c674117804ee/fema-checks). The training and aggregation modules must remain in their original relative locations. The recorded SHA-256 digests and runtime are in [host.json](measured/host.json). Read the [protocol](protocol.md) for the design and exclusions. To recalculate the supplied [summary](summary.csv) from all [observations](measured/pairs.csv), only Python 3.12 and the standard library are needed.

```sh
python3 audit.py measured > recomputed.csv
diff -u summary.csv recomputed.csv
```

To repeat the measurement, run from this directory in a Python 3.12 environment with the pinned requirements in fema-checks/real/requirements.txt. Set FEMA_CHECKS to the absolute path of the pinned fema-checks directory. The provided shell script uses an offline uv cache. Alternatively invoke measure.py directly in a prepared environment. It refuses to overwrite an existing results folder. On slower machines, a repeated experiment may reach the 200-second limit.

```sh
export FEMA_CHECKS=/path/to/checkout/fema-checks
sh run.sh repeat1
python3 audit.py repeat1 > repeat1-summary.csv
```

## Interpretation

The standard training call uses float64 tensors, per-example clipping at 0.25 per parameter block, ten simulated clients, full participation, 24 Adam steps at 0.02 and adaptive allocation with multiplier 10. Single-threaded PyTorch ran one fit at a time. The key holder and addition worker were distinct processes on one machine. The initial synthetic feature and label generators, data order and model parameters were paired within each comparison. All cryptographic randomness and per-fit noise were fresh. Exact wall times and ciphertext sizes will vary.

Full-fit time starts at the call to rebuild/run.py train. It includes copying the initialized model, creating Adam, computing and perturbing gradients, summing them and updating the model. The encrypted branch also includes the existing direct-sum correctness check, local process communication and a lightweight hook that retains references to the message tensors. Its numerator therefore measures the complete encrypted path. The clear branch sums directly in memory. The two fits use independent perturbations and encounter different updates.

The paired replay separately measures communication and aggregation on the **same ten client tensors at each of 24 steps**. Both paths use the same block boundaries, serialized uploads, a local worker and a single aggregate reply per block. The clear worker sums ten binary64 buffers in client order. The encrypted worker uses TenSEAL CKKS, modulus degree 8,192, coefficient bit sizes 60/40/40/60, scale 2^40 and 4,096 slots. Only serialized application bytes count toward the payload. Upload and reply figures refer to the ten clients combined and one aggregate recipient, respectively. Transmission over a real network, model redistribution and key generation are excluded. The replay is separate from training. Times cannot be subtracted across the two benchmarks. No physical CPU isolation or control of unrelated background applications was attempted.

Repeat 0 is warm-up for each layout. Repeats 1 through 6 are retained. Each timing is elapsed seconds for all 24 steps. Each reported ratio is the median of six within-pair ratios. Added time is the median of within-pair differences. These summaries need not equal ratios or differences of columns of medians. Payloads use decimal MB. Error is the largest absolute deviation from the direct sum in any coordinate. Verification checks the recorded grid, counts, clear byte identities and numerical tolerances. Only aggregate timing counters and synthetic seed identifiers are retained.

## Observed run

The primary measurements span approximately 16:24–16:25 Pacific on 31 December 2026. Other experimental workers began at approximately 16:25:09, overlapping the later part of this measurement. All six pairs per layout are included. The alternating order mitigates some order effects, but cannot eliminate varying load. Each replay was timed in a separate interval. For this reason, replay duration can exceed the full training time measured earlier. The result describes a shared workstation under changing load.

| Layout | Median full-fit ratio (range) | Median added seconds | Median clear / CKKS replay seconds | Replay clear / CKKS MB |
|---|---:|---:|---:|---:|
| Movie | 3.48 (3.02–3.78) | 0.790 | 0.015 / 0.833 | 8.23 / 87.48 |
| Sound | 8.42 (7.72–8.90) | 2.195 | 0.042 / 2.547 | 22.17 / 262.45 |
| Emotion | 7.63 (6.84–9.02) | 0.855 | 0.013 / 0.815 | 7.04 / 87.48 |

All 432 measured encrypted training updates and the corresponding 432 replays differed from direct summation by less than 4.33 × 10⁻⁸ per coordinate. The largest clear replay error was below 7 × 10⁻¹⁸.
