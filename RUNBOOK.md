# Running and checking the experiment locally

## Keep the baseline intact

The archived studies have two parts. The primary study includes seven conditions across five seeds. Ten rounds of one adaptive run also have an encrypted shadow sum. The extension uses five new noisy fits, each with ten updates driven by the decrypted aggregate. It measures numerical fidelity against a reference sum in the same process. Each complete run contains 40 fits, 150 allocation records and 60 checked encrypted sums. The supervised repeat used the same development split and fresh noise, bringing the archived total to 80 fits, 300 allocation records and 120 checked sums.

**Verify the public snapshot first.** From the repository root, run the commands below. There is no need for a GPU or the dataset to perform this check.

```sh
cd local-pilot/sprint
python3 audit.py
python3 repeat.py
python3 -m unittest -v test_checks.py
```

The verifier compares the checksums of the raw artifacts and derived exports. Git history supplies the reference version. Local hashes are consistency checks, not signatures. A failed integrity test means stop and inspect the affected record. Do not replace a failed run with a more favorable result.

## Prepare data for a fresh run

The measured environment was Apple silicon, macOS and Python 3.12. The local scripts use uv, Python dependency metadata, POSIX file locks and the macOS caffeinate utility. The dependency resolver needs package access on first use. The dataset is not in Git. Check the [original source](https://github.com/johnarevalo/gmu-mmimdb/blob/master/README.md) and applicable terms before using it.

When the cache is missing, use the following preparation commands **from the repository root**. They fetch the selected arrays from the authors’ linked mirror and verify their hashes. The loader checks the file's range responses. It does not need the entire 15.6 GB archive. This method leaves the earlier pilot reports untouched.

```sh
cd local-pilot
uv run --python 3.12 --with requests==2.34.2 --with numpy==2.6.0 --with h5py==3.16.0 python - <<'PY'
import hashlib, json
from pathlib import Path
import numpy as np
from mmimdb import load
file = Path(".cache/mmimdb-train-dev.npz")
if not file.exists():
    data = load()
    for name, spec in json.loads(Path("input-checks.json").read_text()).items():
        if hashlib.sha256(data[name]).hexdigest() != spec["sha256"]:
            raise ValueError(name)
    file.parent.mkdir(exist_ok=True)
    np.savez(file, **data)
PY
cd sprint
python3 audit.py --local
```

## Supervise a new experiment

From **local-pilot/sprint**, run `python3 supervise.py`. The supervisor first verifies the baseline and cached input hashes. It then runs the study and encrypted extension locally in an isolated, ignored directory under `.local-runs/`. Every invocation prints its run ID. Use the supervisor instead of directly running the archived workers, which write into their current workspace and can reuse existing checkpoints.

| Control | Behavior |
|---|---|
| Concurrency | A local lock prevents a second supervisor from starting in the same checkout. |
| Progress | Status files are written atomically. The primary worker refreshes its heartbeat about every three seconds. The extension updates it each round. The supervisor records progress and worker exits in events.jsonl. |
| Limits | A heartbeat older than 120 seconds after startup, ten minutes without progress, or the original 24-hour deadline stops the worker. A clock limit is a safeguard, not a deadline guarantee. |
| Recovery | After an interruption inspect worker.log and the last event. Run `python3 supervise.py --resume RUN_ID` when the problem is resolved. Completed conditions are reused. The central and federated controls run again together when the primary phase resumes. A failed scientific assertion requires investigation rather than an automatic retry. |
| Completion | The supervisor calls a separate verifier. A PASS file appears in the new directory only after successful verification. A stopped or failed run must not be described as complete. |
| Local operation | Keep the Mac powered, the lid open and the launching session alive. The workers temporarily inhibit idle sleep. No permanent power changes, scheduled services, external notifications or automatic Git pushes are installed. |

## How to interpret the logs

- **fits.csv** contains one row per condition and initialization seed. The extension uses independent fresh noise. Seed values identify initial weights and client partitioning, not the private noise stream.
- **rounds.csv** has 150 rows across the fixed, adaptive and encrypted conditions. A blank field means the operation was not measured. Upload bytes are summed over clients. Aggregate bytes describe one serialized aggregate, not a broadcast to all clients. Timings exclude network latency.
- **summary.csv** records arithmetic means and sample standard deviations over five seeds. The different seeds reuse the same validation set, so they are not independent folds.
- **Tests** check missing and malformed records, stale and failed states, invalid scores, allocation bounds, changed accounting values and encryption mismatch. The worker checks gradients, partition integrity, the analytical accounting curve and centralized equivalence. Separate human review is required for study design, privacy assumptions and interpretation.
- **Reproducibility** means the source, input identifiers, algorithm and recorded outcomes can be checked. New noisy draws, CKKS keys and timings vary. A new comparison should get a separate protocol and new results, with all seeds retained.
