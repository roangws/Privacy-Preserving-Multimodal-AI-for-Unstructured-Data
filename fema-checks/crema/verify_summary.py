"""Independent recheck of locked aggregates only. No training or scoring on media."""

import csv
import itertools
import json
import math
import statistics
from decimal import Decimal as D
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run verification without Python optimization")


def read(name):
    with Path("out", name + ".csv").open(newline="") as source:
        return list(csv.DictReader(source))


arms = (
    "central",
    "clipped",
    "clear10",
    "uniform10",
    "adaptive10",
    "audio_only",
    "video_only",
)
rows = read("summary")
summary = {r["arm"]: r for r in rows}
assert len(rows) == 7 and set(summary) == set(arms)
raw = {}
sizes = {}
histograms = {}

records = read("fits")
assert len(summary) == 7 and len(records) == 105
labels = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
fields = ["macro", "accuracy"] + labels
scores = {}
events = 0
err = 0
for i in range(5):
    rows = json.loads(Path(f"out/fold-{i}.json").read_text())
    assert len(rows) == 21
    for row in rows:
        key = i, row["arm"], row["seed"]
        assert key not in scores and i == row["fold"]
        mat = row["cm"]
        assert len(mat) == 6 and all(
            len(line) == 6 and all(type(x) is int and x >= 0 for x in line)
            for line in mat
        )
        raw[key] = row
        size = tuple(row[name] for name in ("nfit", "ncal", "ntest"))
        assert min(size) > 0 and sizes.setdefault(i, size) == size
        encrypted = row["arm"] in arms[3:]
        noisy = row["arm"] in arms[2:]
        assert row["steps"] == 24 and row["encrypted_steps"] == 24 * encrypted
        assert row["clients"] == (1 if row["arm"] == "central" else 10)
        assert all(
            row[name] > 0 if encrypted else row[name] == 0
            for name in ("upload", "reply")
        )
        assert 0 <= row["max_error"] < 1e-5
        assert len(row["events"]) == 24 * noisy and row["multiplier"] == 10 * noisy
        for step, (j, clients, w, a, b, h, rho) in enumerate(row["events"], 1):
            assert (j, clients) == (step, 10) and 0.35 <= w <= 0.65
            if j == 1 or row["arm"] == "uniform10":
                assert w == 0.5
            assert abs(rho - 0.005) < 1e-12
            for sd, weight in [(a, w), (b, 1 - w), (h, 0.5)]:
                assert abs(sd - 5 * math.sqrt(1.5 / weight)) < 1e-11
        t = [D(mat[j][j]) for j in range(6)]
        p = [sum(line) for line in zip(*mat)]
        n = [sum(line) for line in mat]
        assert sum(n) == row["ntest"] and histograms.setdefault(i, n) == n
        f = []
        recs = []
        for j, a in enumerate(t):
            recall = a / n[j]
            precision = a / p[j] if p[j] else D(0)
            f.append(2 * precision * recall / (precision + recall) if a > 0 else D(0))
            recs.append(recall)
        scores[key] = [100 * x for x in [sum(f) / 6, sum(t) / sum(n), *recs]]
        assert len(row["rec"]) == 6
        for observed, value in zip(
            [row["macro"], row["acc"], *row["rec"]], scores[key]
        ):
            assert abs(D(str(observed)) - value) < D("1e-9")
        if row["events"]:
            z = sum(
                D("0.125") / D(str(sd)) ** 2 for e in row["events"] for sd in e[3:6]
            )
            assert abs(z - D("0.12")) < D("1e-12")
            events += len(row["events"]) * 3
        err = max(err, row["max_error"])
total = sum(s[2] for s in sizes.values())
for i, size in sizes.items():
    assert sum(size) == total and size[1] == sizes[(i + 1) % 5][2]
assert sum(r["encrypted_steps"] for r in raw.values()) == 1440
assert {(int(r["fold"]), r["arm"], int(r["seed"])) for r in records} == set(scores)
assert events == 5400 and err < 1e-5
assert set(scores) == set(itertools.product(range(5), summary, range(94121, 94124)))


def check(a, b):
    assert abs(a - D(b)) < D("1e-9")


for r in records:
    key = int(r["fold"]), r["arm"], int(r["seed"])
    assert int(r["n"]) == raw[key]["ntest"]
    for name in ("encrypted_steps", "max_error", "upload", "reply"):
        assert D(r[name]) == D(str(raw[key][name]))
    for s, k in zip(scores[key], fields):
        check(s, r[k])


def mean(i, arm, k):
    return sum(scores[i, arm, seed][k] for seed in range(94121, 94124)) / 3


for arm, r in summary.items():
    for k, name in enumerate(fields):
        check(sum(mean(i, arm, k) for i in range(5)) / 5, r[name])
    contrasts = [mean(i, "adaptive10", 0) - mean(i, arm, 0) for i in range(5)]
    for j, d in enumerate(contrasts, 1):
        check(d, r["diff" + str(j)])
    check(sum(contrasts) / 5, r["adaptive_minus_arm"])
    check(statistics.stdev(contrasts), r["paired_sd"])
    print(
        arm,
        "adaptive macro wins",
        sum(d > 0 for d in contrasts),
        "accuracy difference",
        round(D(summary["adaptive10"]["accuracy"]) - D(r["accuracy"]), 3),
    )
print("PASS 105 confusion matrices, all 7 summaries and 35 fold differences")
print(
    "block events",
    events,
    "largest encrypted addition error",
    err,
    "epsilon",
    0.12 + 2 * math.sqrt(0.12 * math.log(10**6)),
)
