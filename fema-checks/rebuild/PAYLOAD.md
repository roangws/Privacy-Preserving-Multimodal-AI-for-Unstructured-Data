# What the matched privacy comparisons transmitted

B27, B33, B41 and B42. This is a post hoc measurement audit of the locked aggregate counters in fits.csv and start-fits.csv at 89581b1. No model rerun or data access. The earlier feasibility study measured one movie block or three sound blocks per client. We expect similar per-update amounts for these later protocols, with the four-step comparison using about a sixth of the 24-step payload. This is a comparison of schedules, not of time to matched utility.

Check every fit identity, number of clients, encrypted update count, parameter width and payload direction against the training code. Distinguish encrypted message counts inferred from the loop from actual serialized bytes recorded in training. Compute decimal MB per update for the ten clients combined and a single aggregate reply back to the driver. Report medians across fit-level means for each condition. Also report the median of each fit's combined upload plus reply, rather than adding separate medians. Compare each encrypted fit to an explicitly calculated reference of 11 dense float64 vectors per step with no serialization overhead. The reference is hypothetical. There was no serialized clear baseline. Check corresponding adaptive and uniform fits in both protocols by task, seed and fold. Report the range of paired ratios of complete 24-step to four-step totals.

No keys, setup, distribution of the updated model to clients, monitoring, framing or network traffic are included. Stop on missing partners, unexpected counters, split mismatches or incompatible block sizes. Preserve all differences. Use a single CPU process, a 30-second limit per check and finish by 13:40 Pacific on December 31, 2026.

## Measured sizes

[All 14 conditions](payload.csv) · [Source code](payload.py)

The stricter encrypted adaptive comparison used the following median payloads. Each direction is the median across fits of the within-fit mean bytes per step. The last column is the median of each fit's exact combined bytes. One MB is 1,000,000 bytes.

| Task | Steps | Fits | All uploads per step (MB) | One reply per step (MB) | Combined per fit (MB) |
|---|---:|---:|---:|---:|---:|
| Movies | 24 | 5 | 3.314 | 0.331 | 87.48 |
| Movies | 4 | 5 | 3.313 | 0.331 | 14.58 |
| Sound | 24 | 15 | 9.942 | 0.994 | 262.46 |
| Sound | 4 | 15 | 9.941 | 0.994 | 43.74 |

The paired ratios of combined 24-step bytes to four-step bytes ranged from 5.9983 to 6.0015 across all 40 pairs of encrypted adaptive and uniform fits at the stricter bound. The shorter schedule used a model trained on calibration data. Initialization involved no encrypted client traffic in this implementation. These ratios primarily reflect the number of updates. They cannot establish a training speedup or an advantage at equal predictive performance.

The primary movie model contained 3,895 coordinates, fitting within one 4,096-slot block. Sound used 10,495 coordinates and three blocks. The corresponding dense references are 342,760 and 923,560 bytes per step. At the stricter bound the median serialized bytes were 10.63 and 11.84 times the respective dense references for adaptive training from scratch. Empty slots and encoding overhead are included in the ciphertext sizes. The dense reference omits transport costs.

Across 140 encrypted fits in the two protocols, the counters recorded 21,208,489,903 bytes uploaded and 2,120,894,243 bytes returned in 2,560 updates. The loop implies 64,000 upload blocks and 6,400 reply blocks. The remaining 140 records have zero encrypted counters. That does not mean communicating unencrypted messages would cost nothing. No paired runtime estimate is available from this experiment.

Run python3 fema-checks/rebuild/payload.py from the repository root. Seven altered inputs test duplicate or missing records, swapped directions, incomplete schedules, packing, partitions and client counts. Reversing input order must give identical output.
