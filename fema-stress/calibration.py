"""Check paired score changes and recorded movie thresholds. No models are fitted."""
import csv
from fractions import Fraction
import gzip
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PAIRS = (
    ("warm_adaptive", "initial", "Four adaptive updates vs. calibration alone"),
    ("warm_equal", "initial", "Four equal updates vs. calibration alone"),
    ("warm_adaptive", "warm_equal", "Four adaptive vs. four equal updates"),
    ("adaptive", "equal", "Adaptive vs. equal from scratch"),
    ("smooth", "equal", "Smoothed vs. equal from scratch"),
)
GRID = {i / 100 for i in range(10, 51, 5)}


def records():
    for i in range(1, 7):
        with gzip.open(HERE / "results" / f"block-{i}.jsonl.gz", "rt") as f:
            for line in f:
                yield json.loads(line)


def read_grid(items):
    expected = {(task, start + s, f) for task, start, nf in
                (("movie", 101001, 1), ("sound", 102001, 5))
                for s in range(60) for f in range(1, nf + 1)}
    scores, thresholds = {}, {}
    for row in items:
        task, seed, fold = row["task"], row["seed"], row["fold"]
        key = (task, seed, fold)
        assert key in expected, key
        expected.remove(key)
        n = row["sizes"][2]
        for arm in ("initial", "warm_adaptive", "warm_equal", "adaptive", "equal", "smooth"):
            result = row["results"][arm]
            warm = arm.startswith("warm_")
            assert result["steps"] == (4 if warm else 24)
            encrypted = 0 if arm == "initial" else result["steps"]
            assert result["encrypted_steps"] == len(result["events"]) == encrypted
            cost = sum(e[-1] for e in result["events"])
            assert abs(cost - (0.12 if encrypted else 0)) < 1e-10
            counts = result["scores"]["intact"]
            if task == "movie":
                assert result["threshold"] in GRID and n == 2519
                thresholds[arm, seed] = result["threshold"]
                tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
                assert min(tp, fp, fn) >= 0 and tp + fn == 6277 and tp+fp+fn <= n*23
                value = Fraction(200*tp, 2*tp+fp+fn)
            else:
                assert result["threshold"] is None
                assert n == (1409 if fold == 5 else 1410) and 0 <= counts["correct"] <= n
                value = Fraction(100*counts["correct"], n)
            assert abs(float(value) - counts["value"]) < 1e-9
            scores[arm, task, seed, fold] = value
    assert not expected
    return scores, thresholds


def changes(thresholds, left, right, start, size):
    diff = [thresholds[left, seed] - thresholds[right, seed] for seed in range(start, start+size)]
    return "/".join(str(sum(test(x) for x in diff)) for test in
                    (lambda x: x < 0, lambda x: x == 0, lambda x: x > 0))


def contrasts(scores, thresholds):
    with (HERE / "results/summary.csv").open(newline="") as f:
        saved = {(r["task"], r["left"], r["right"]): r for r in csv.DictReader(f)}
    for left, right, label in PAIRS:
        cells = [label]
        for task, start, nf in (("movie", 101001, 1), ("sound", 102001, 5)):
            diffs = [mean(scores[left, task, seed, f] - scores[right, task, seed, f]
                          for f in range(1, nf+1)) for seed in range(start, start+60)]
            center = float(mean(diffs))
            half = 2.00099538 * stdev(diffs) / sqrt(60)
            row = saved[task, left, right]
            assert int(row["seeds"]) == len(diffs)
            for col, x in zip(("difference", "lower95", "upper95"),
                              (center, center-half, center+half), strict=True):
                assert abs(x - float(row[col])) < 5.01e-8
            cells.append(f"{center:+.3f} [{center-half:+.3f}, {center+half:+.3f}]")
        cells.append(changes(thresholds, left, right, 101001, 60))
        yield "| " + " | ".join(cells) + " |"


def earlier():
    path = HERE.parent / "fema-checks/rebuild/start-fits.csv"
    values = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["task"] == "movie":
                key = (row["arm"], int(row["seed"]))
                assert key not in values and float(row["threshold"]) in GRID
                values[key] = float(row["threshold"])
    assert len(values) == 25
    return [changes(values, arm, "initial", 92001, 5) for arm in ("adaptive10", "uniform10")]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    report = (HERE / "FINDINGS.md").read_text()
    for line in contrasts(*read_grid(records())):
        print(line)
        assert line in report, line
    assert earlier() == ["1/3/1", "0/3/2"]
    print("PASS 10 paired contrasts and movie thresholds across both calibration studies")
