"""Combine five completed aggregate fold exports without modifying the originals."""
import csv
import json
from pathlib import Path
import sys
from report import FIELDS, summarize


def combine(source, study, output):
    if study not in ("small", "large"):
        raise ValueError("Expected small or large")
    rows, info = [], []
    for i in range(1, 6):
        base = source / f"{study}-{i}"
        with base.with_suffix(".csv").open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError("Unexpected fields")
            rows.extend(reader)
        info.append(json.loads(base.with_suffix(".json").read_text()))
    with (output / f"{study}.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / f"{study}.json").open("x") as f:
        print(json.dumps(info, sort_keys=True, indent=2, allow_nan=False), file=f)
    table, summary = summarize(study, output)
    with (output / f"{study}-summary.csv").open("x") as f:
        f.write(table)
    print(summary)


if __name__ == "__main__":
    combine(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
