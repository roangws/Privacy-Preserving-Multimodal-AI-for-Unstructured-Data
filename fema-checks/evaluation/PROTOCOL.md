# B31 and B34 · Scoring and source groups

This prospective software check uses invented labels and identifiers exclusively. It cannot identify a historical metric, establish valid historical partitions or measure model performance.

## Questions and fixtures

Can different metrics give different answers for the same predictions? Can unique row IDs conceal a source appearing in more than one partition?

1. Represent four multilabel outcomes as three binary entries per row. The true rows are 110, 010, 101, 001. Decisions are 100, 010, 011, 001. Expect exact agreement on 2 of 4 rows, agreement on 9 of 12 entries and pooled micro-F1 of 8/11. Count four true positives, one false positive and two false negatives. With only negative entries in both matrices, report undefined micro-F1. Reject missing, empty, ragged and nonbinary inputs.
2. For a single-label task, use true classes AAAABBC and decisions AAAABAA in the fixed vocabulary ABC. Expect 5/7 top-one accuracy and 1/2 mean recall across classes. Reject missing rows, unknown classes and inconsistent vocabularies. Return undefined mean recall when a declared class has no examples. The scope is a single label per item.
3. Create ten artificial sources with two rows per source. In each of five folds, hold out a distinct pair of sources for testing and use the next pair cyclically for validation. Fit on the remaining six sources. Check every row against an independent inventory, exactly one partition per row and per source within each fold, nonempty partitions, and exactly one test appearance per row across the five rotations. The grouping unit must be defined before the split. The fixture says nothing about which grouping unit is appropriate in any particular application.

## Controls and decision rule

Require exact rational agreement with the hand counts, including after jointly reversing the row order. Perfect predictions must return unit scores when the requested denominator exists. Reject incomplete, repeated and extra rows, invalid roles or folds, incomplete rotations, an empty partition, a source split between roles despite distinct row IDs, and a repeated test partition with missing coverage elsewhere. A row-only check must miss the deliberately split source. Confirm the same group-aware verdict after order reversal.

Run one fixed suite and an independent verification of its saved output. Retain failures and document any implementation corrections. Use Python 3.12 standard library, one local CPU process, no training, network, real data or GPU. Limit each run to 240 seconds and finish by 19:40 UTC on 31 December 2026. Stop on power loss or resource pressure. Publish code, protocol and aggregate diagnostics only.
