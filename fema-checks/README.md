# FEMA component checks

The [new MM-IMDb study](real/README.md) covers 270 initial fits, a [175-fit replay](real/REPLAY.md) and [280 fits on a reserved sample](real/RESERVED.md). The [CREMA-D study](crema/README.md) adds 105 fits on scripted audio and video. Separate component tests use synthetic inputs. No original FEMA training records, private datasets, keys, model weights or manuscript files are included.

[Check history](LOG.md) · [CSV data](data/README.md) · [Offline audit](audit.py) · [SHA-256 file list](SHA256SUMS)

## Multi-round update path

[Integration results](integration/README.md) compare clear and encrypted training from synthetic inputs through cross-attention, perturbation and aggregation. [Inspect all 144 rounds](integration/rounds.csv).

## Full-system and allocation comparisons

[Comparison checks](comparison/README.md) cover pairing, selection chronology, score gaps, retention and variation across folds.

## Scoring and source groups

[Protocol, results and verification](evaluation/README.md) compare score definitions on identical predictions and test whether related rows cross partition boundaries.

## Gaussian release accounting

[Protocol, results and verification](accounting/README.md) cover a public release schedule, omitted queries and invalid traces.

## Encrypted addition

- [Plan fixed before measurement](PROTOCOL.md)
- [Aggregate results and limits](RESULTS.md)
- [Measurements in execution order](measurements.jsonl)

### Verify without installing packages

From this directory, use Python 3.12 to run the following offline checks.

~~~sh
python3 verify.py
python3 -m unittest -v test_verify.py
~~~

The first command verifies trial coverage, recorded errors, payload dimensions, provenance hashes and the report. It does not reconstruct discarded arrays or authenticate the source of the inputs.

### Repeat the software test

Use a separate Python 3.12 environment with the packages in requirements.txt installed. The benchmark starts a local worker. It generates fresh temporary keys and uses synthetic vectors. It refuses to overwrite the output file.

~~~sh
python3 aggregate.py new-results.jsonl
python3 verify.py new-results.jsonl
~~~

The first line of each output is environment metadata. Each subsequent line records a seed, vector length, number of blocks, byte counts, timing in nanoseconds and numerical differences. Fixed seeds apply only to the synthetic inputs. Random encryption, machine load and serialization mean individual runs can vary. The original Mac supervisor separately restricted the run by power, thermal status, disk, memory and wall time. The standalone benchmark has an internal elapsed time check.
