# B29 · Accounting for synthetic releases

This is a prospective test of release bookkeeping and software arithmetic. It uses no original training records, private inputs, model weights, outcomes or estimated historical privacy parameters. It cannot recover an earlier guarantee.

## Question and hypotheses

Does a Gaussian accountant reproduce a hand calculation for three public release schedules? The allocation between two blocks changes while their combined cost and the cost of a shared block stay constant. All three cost curves should agree. Omitting the auxiliary release should reduce the calculated cost at every order. An incomplete or altered trace must fail validation before it can be used.

## Fixed design

Two neighboring inputs differ by adding or removing one artificial record. In each of four rounds the observer receives three sums over all records with independent Gaussian noise. Each record contributes separately to A, B and a shared block S, with respective L2 clipping bounds of 1, 2 and 0.5. The same record may contribute to every block. After the rounds, one additional Gaussian sum of a scalar with absolute bound 1 is released. This is a separate query on the records. There is no sampling amplification, data-dependent selection or stopping. The test computes costs only and draws no samples.

Let C be the bound and s the standard deviation of noise on the sum. Define weight w = (C/s)². The accountant receives the multiplier s/C. Set the weights before any calculations.

| Schedule | A | B | S | Auxiliary |
|---|---:|---:|---:|---:|
| Equal | 1/4 | 1/4 | 1/16 | 1/9 once |
| Fixed unequal | 3/8 | 1/8 | 1/16 | 1/9 once |
| Alternating | 3/8 on odd rounds, 1/8 on even rounds | 1/8 on odd rounds, 3/8 on even rounds | 1/16 | 1/9 once |

Alternation is public and deterministic. It does not test adaptation to private observations. A trace marked as dependent on unaccounted raw measurements is outside this protocol.

## Controls and decisions

At Rényi orders 2, 3, 5, 10 and 20, compare the library curve with the rational expression α × (4 × (1/2 + 1/16) + 1/9) / 2. The omitted-release control subtracts α/18. This uses the Gaussian divergence and additive composition rules in [Mironov, propositions 1 and 7](https://arxiv.org/pdf/1702.07476). Compare full costs, intentionally truncated costs, the difference and cross-schedule equality with absolute tolerance 1e-12. Every difference must be positive. No conversion to a target delta or epsilon is performed.

Validate all 13 events per schedule. Reject each single omission, an extra or duplicated event, a block swap, altered bound, altered noise, nonfinite noise and an undeclared private allocation input. The truncated control runs only through the separate arithmetic calculation. Do not use an invalid trace for reporting a complete cost.

## Resources and stopping rule

Use one local CPU process with numerical libraries restricted to one thread. Python 3.12 and exact direct dependency pins are in this folder. No training, network, GPU or dataset access. One deterministic execution across the specified grid, with a 240-second external ceiling and an absolute stop by 19:40 UTC on 31 December 2026. Abort on resource pressure or power loss. Retain discrepancies, document any code corrections and keep the design fixed. A separate verification may recompute the checks. Only publish source, protocol and aggregate diagnostics.
