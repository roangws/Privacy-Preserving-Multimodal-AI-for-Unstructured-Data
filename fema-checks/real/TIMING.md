# Scheduling and fixed-work training time

## Plan

The two compact studies differ in fitting size and worker count. The earlier observed timing ratios are known. For B33, B41 and B42, test whether the encrypted-to-clear ratio declines with more fitting rows at the same concurrency, and whether changing concurrency alone also changes that ratio. Expect a larger workload to increase clear time proportionally more than the encrypted increment. Leave the direction of the scheduling effect open. This synthetic check cannot identify the historical slowdown or measure network latency.

Use the existing [compact training loop](study.py) and [public-context addition worker](../aggregate.py), with the [pinned dependencies](requirements.txt). No dataset, feature cache, held-out examples, model selection or performance scoring. Generate independent standard normal matrices with 48 columns each and binary targets in 23 columns with probability 0.2. For job j from 0 through 9, seed data generation with 62000 + j and initialization with 61000 + j. Use the first 1,800 or all 6,000 fitting rows of each generated job. Reuse the same initialization, inputs and Gaussian draw schedule in paired adaptive and adaptive_clear fits, with fold index zero. Match 24 full-batch steps, 10 equal clients, 3,895 parameters, default clipping, noise, optimizer and encryption configuration. The encrypted path includes the reference sum, encryption, serialization, local transfer, separate addition, decryption and checking. Exclude process startup, key setup, data preparation and any validation. No forced equality of floating-point trajectories.

1. Run four blocks in order with one, five, five and one concurrent fitting processes. Each has its own addition process. At the start of each block, each worker runs one unmeasured pair per size using a separate warm-up seed. Run all ten jobs per block, at both sizes. Jobs 0–4 and 5–9 use opposite condition orders. Reverse condition order for each job on its second exposure to the same concurrency. Reverse the order of sizes on that exposure too. Synchronize before each measured fit so five workers run the same condition and size at once. Use one computational thread per worker.
2. Retain all 80 measured pairs. Compare elapsed times from the internal training timer. For each size and worker count, report median clear and encrypted seconds, the median and range of paired ratios, median paired time difference, order-specific medians and median per-step bytes. For each size compare five versus one worker using matched ratios for the same job and order. Likewise compare larger versus smaller size at fixed concurrency. Repeats on the same machine are descriptive. Avoid treating jobs as independent estimates of real workloads.
3. Check the complete crossed design, step counts, arm order, finite results, absence of clear traffic, positive encrypted traffic and maximum summation error below 0.00001. Check malformed records and verify the aggregate summary with independent arithmetic. Stop on invariant or resource failure and disclose failures. Do not discard timing outliers or rerun for a more favorable result.
4. Use one Apple M5 Pro on AC power with at most five simultaneous fits plus five addition processes. Limit the measurement to 235 seconds for the full schedule and 240 seconds for the outer guard. Stop on a thermal warning, elevated memory pressure, less than 4 GiB free, or by 13:40 Pacific on 31 December 2026, whichever occurs first. Publish only reviewed synthetic pair statistics, aggregate summaries, protocol and code. No keys, generated examples, weights, paths or process logs.

## Findings

[All 80 synthetic pairs](timing.csv) · [Four summaries](timing-summary.csv) · [Measurement](timing.py) · [Offline verification](audit_timing.py)

The encrypted-to-clear training time ratio fell with fitting size in every matched comparison at both concurrency levels. Five workers increased the median time for both paths. The direction of the ratio change with concurrency depended on fitting size. These are local measurements of synthetic training, separate from the real movie fits.

| Fitting rows | Workers | Clear seconds | Encrypted seconds | Added seconds | Median paired ratio | Range |
|---:|---:|---:|---:|---:|---:|---:|
| 1,800 | 1 | 0.088 | 0.914 | 0.825 | 10.50× | 9.80–11.73 |
| 1,800 | 5 | 0.107 | 1.158 | 1.048 | 11.13× | 10.15–11.77 |
| 6,000 | 1 | 0.181 | 1.025 | 0.857 | 5.78× | 4.99–6.32 |
| 6,000 | 5 | 0.228 | 1.275 | 1.041 | 5.55× | 5.00–5.81 |

Each row contains 20 measured pairs for ten synthetic jobs, once in each condition order. Seconds are medians. Added seconds and ratios use paired differences and quotients before taking the median. Across matched jobs and orders, the median change in ratio from 1,800 to 6,000 rows was −4.69 with one worker and −5.69 with five. The median change from one worker to five was +0.56 with 1,800 rows and −0.22 with 6,000. These paired changes appear in both corresponding rows of the summary file.

Clear time grew more in relative terms because the gradient computation increased while the encrypted message width stayed fixed. The median added time was 0.83–1.05 seconds for 24 updates. The median payloads were about 3.31 MB uploaded across ten clients and 0.33 MB for one reply per update. The largest absolute sum deviation was below 4.72 × 10⁻⁸. The times include extra checking and local interprocess communication. No remote network was involved.

All blocks completed. We excluded the 24 planned warm-up pairs and retained all 80 measured pairs. Within each condition, clear-first runs had a higher median ratio than encrypted-first runs. Order, system load and thermal drift may still matter. Four blocks on one machine cannot establish a hardware-independent multiplier. The benchmark cannot decompose the historical or movie-study times causally.

## Verification

From the repository root, run `python3 fema-checks/real/audit_timing.py` with Python 3.12. This verifies all four groups, the order assignments, counts, error threshold, traffic and elapsed times. It also rejects 15 malformed inputs. Separate fraction-based arithmetic checked the paired medians and contrasts.

To measure again in an isolated environment with the pinned dependencies, run `python3 fema-checks/real/timing.py new-timing.csv`. The destination must be new. The driver uses no cached inputs. It launches up to five training workers and five addition processes. The original run also had an external AC, thermal, memory, storage and time guard. Wall times and encrypted arithmetic vary across runs.
