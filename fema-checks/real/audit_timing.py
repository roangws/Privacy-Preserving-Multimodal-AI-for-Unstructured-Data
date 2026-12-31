"""Verify fixed-work synthetic timing from paired fit summaries only."""
import csv
import io
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
HEADER = ("block workers job rows first clear_seconds encrypted_seconds clear_steps "
          "encrypted_steps upload_bytes reply_bytes max_sum_error").split()
OUTPUT = ("rows workers pairs clear_s encrypted_s paired_ratio ratio_min ratio_max "
          "added_s clear_first_ratio encrypted_first_ratio upload_bytes_per_step "
          "reply_bytes_per_step max_sum_error five_minus_one_ratio large_minus_small_ratio").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def calculate(records):
    cells = {}
    for row in records:
        b, w, j, n = (int(row[k]) for k in ("block", "workers", "job", "rows"))
        require(1 <= b <= 4 and w == (1, 5, 5, 1)[b - 1], "schedule")
        require(0 <= j < 10 and n in (1800, 6000), "inputs")
        first = ("clear", "encrypted")[int((j >= 5) != (b >= 3))]
        require(row["first"] == first, "condition order")
        require(row["clear_steps"] == row["encrypted_steps"] == "24", "work")
        c, e, error = (float(row[k]) for k in ("clear_seconds", "encrypted_seconds", "max_sum_error"))
        require(all(isfinite(t) and t > 0 for t in (c, e, e / c if c else 0)), "timing")
        require(0 <= error < 1e-5, "error")
        up, reply = int(row["upload_bytes"]), int(row["reply_bytes"])
        require(up > reply > 0, "traffic")
        key = (n, w, first, j)
        require(key not in cells, "duplicate")
        cells[key] = c, e, e / c, e - c, up / 24, reply / 24, error
    require(len(cells) == 80, "coverage")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(OUTPUT)
    matched = list(product(("clear", "encrypted"), range(10)))
    for n, w in product((1800, 6000), (1, 5)):
        c, e, ratios, extras, up, reply, errors = zip(*(cells[n, w, a, j] for a, j in matched))
        concurrency = median(cells[n, 5, a, j][2] - cells[n, 1, a, j][2] for a, j in matched)
        size = median(cells[6000, w, a, j][2] - cells[1800, w, a, j][2] for a, j in matched)
        nums = (median(c), median(e), median(ratios), min(ratios), max(ratios), median(extras),
                median(ratios[:10]), median(ratios[10:]), median(up), median(reply))
        writer.writerow([n, w, len(c), *[f"{v:.9f}" for v in nums], f"{max(errors):.12g}",
                         f"{concurrency:.9f}", f"{size:.9f}"])
    return out.getvalue()


def verify():
    with (ROOT / "timing.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == HEADER, "header")
        records = list(reader)
    text = calculate(records)
    require(text == calculate(records[::-1]), "row order")
    cases = [records[1:], records + records[-1:]]
    for field, bad in (("block", 0), ("workers", 3), ("job", 11), ("rows", 5999),
                       ("first", "none"), ("clear_seconds", "nan"), ("encrypted_seconds", "inf"),
                       ("clear_seconds", 0), ("clear_steps", 23), ("encrypted_steps", 25),
                       ("upload_bytes", -1), ("reply_bytes", 0), ("max_sum_error", 1e-5)):
        cases.append([dict(records[0], **{field: str(bad)})] + records[1:])
    for case in cases:
        try:
            calculate(case)
        except ValueError:
            continue
        raise ValueError("bad fixture accepted")
    if sys.argv[1:] == ["--stdout"]:
        sys.stdout.write(text)
    else:
        require(len(sys.argv) == 1, "use --stdout to print the summary")
        require(text.encode() == (ROOT / "timing-summary.csv").read_bytes(), "timing summary")
        print(f"PASS 80 synthetic timing pairs, 4 crossed conditions, {len(cases)} rejections")


if __name__ == "__main__":
    verify()
