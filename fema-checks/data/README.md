# Inspect the data

[Cross-study aggregate audit](../real/reconciliation.csv) · [Which measurements were recorded or inferred](../real/RECONCILIATION.md)

See the [real MM-IMDb measurements](../real/README.md) for aggregate scores, traffic, timing and controls.

All records in this folder are **synthetic checks**. There are no original model scores, raw dataset records or budgets for trained models in these files. The four CSVs in this directory are reproducible views of the records linked below. The separate training log contains the recorded round measurements.

| File | Unit of observation | How to read it |
|---|---|---|
| [checks.csv](checks.csv) | One test category | The count is defined by the unit column. Rejection counts are intentionally invalid inputs caught by the software. Do not add unlike counts. |
| [integration/rounds.csv](../integration/rounds.csv) | One step of a paired synthetic training trajectory | 144 steps across 24 pairs. See [field definitions and limitations](../integration/README.md). |
| [aggregation.csv](aggregation.csv) | One seed and vector length | 72 rows in execution order. Compare neighboring lengths within a seed. [Source and environment](../measurements.jsonl) |
| [accounting.csv](accounting.csv) | One public schedule and Rényi order | Compare a complete synthetic calculation against one deliberately omitted query. [Source](../accounting/diagnostics.json) |
| [scores.csv](scores.csv) | One scoring rule on a specified fixture | The numerator and denominator are reduced fractions. Use the [hand calculations](../evaluation/README.md) for the original counts. [Source](../evaluation/diagnostics.json) |

## Reading the aggregation measurements

- **seed** identifies artificial inputs. **length** is coordinates per client. **blocks** counts encrypted blocks per client.
- **input_bytes** counts ten unencrypted float64 arrays. **upload_bytes** sums the ten serialized contributions. **reply_bytes** counts a single aggregate reply.
- **clear_sum_ns** covers plain summation only. **coordinator_ns** covers coordinator processing. **encrypted_path_ns** includes encryption, local transfer, aggregation and decryption. Times are in nanoseconds. Their ratio cannot estimate training slowdown.
- **max_abs** is the maximum coordinate error against the plain sum. **relative_l2** measures error norm relative to the reference norm.

## Reading the other tables

The accounting columns are bounds at individual Rényi orders. The difference is the complete bound minus the control with one query removed. These are calculations on fixed schedules. No trained-model epsilon is inferred. The scoring fractions lie between zero and one. The two comparison scripts use percentage points and check deliberately constructed examples, including a zero denominator.

Run the [offline audit](../audit.py) from the repository root with Python 3.12. The default mode is read-only. The optional export mode rebuilds local CSVs and the checksum list from the current files. Verify the committed version before rebuilding it.

~~~sh
python3 fema-checks/audit.py
~~~
