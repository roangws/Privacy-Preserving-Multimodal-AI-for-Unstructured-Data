"""Summarize realized two-input allocations from public aggregate step ledgers."""
from collections import defaultdict
import csv
import gzip
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fema-checks"
PRIMARY = {"movie": (92001, 5, 1), "sound": (93001, 3, 5), "emotion": (94121, 3, 5)}
REPEATS = {"movie": (101001, 60, 1), "sound": (102001, 60, 5)}


def scheduled():
    for group, tasks in (("primary", PRIMARY), ("repeat", REPEATS)):
        for task, (start, n, folds) in tasks.items():
            arms = ["equal", "adaptive"]
            if group == "repeat":
                arms.append("smooth")
            elif task != "emotion":
                arms.append("fixed")
            if task != "emotion":
                arms.extend(["warm_equal", "warm_adaptive"])
            for arm in arms:
                for fold in range(1, folds + 1):
                    for seed in range(start, start + n):
                        yield group, task, arm, fold, seed


def ledgers():
    for filename, prefix in (("events.csv", ""), ("start-events.csv", "warm_")):
        data = defaultdict(list)
        with (SOURCE / "rebuild" / filename).open(newline="") as f:
            for row in csv.DictReader(f):
                arm = {"adaptive10": "adaptive", "uniform10": "equal",
                       "fixed10": "fixed"}.get(row["arm"])
                if arm:
                    key = ("primary", row["task"], prefix + arm,
                           int(row["fold"]), int(row["seed"]))
                    data[key].append((int(row["step"]), int(row["clients"]),
                                      *(float(row[c]) for c in
                                        ("share", "sd_a", "sd_b", "sd_head", "rho"))))
        yield from data.items()
    for fold in range(5):
        path = SOURCE / "crema" / "out" / f"fold-{fold}.json"
        for fit in json.loads(path.read_text()):
            assert fold == fit["fold"]
            if fit["arm"] in ("adaptive10", "uniform10"):
                arm = "adaptive" if fit["arm"] == "adaptive10" else "equal"
                yield ("primary", "emotion", arm, fold+1, fit["seed"]), fit["events"]
    for i in range(1, 7):
        with gzip.open(HERE / "results" / f"block-{i}.jsonl.gz", "rt") as f:
            for line in f:
                row = json.loads(line)
                for arm in ("equal", "adaptive", "smooth", "warm_equal", "warm_adaptive"):
                    yield ("repeat", row["task"], arm, row["fold"], row["seed"]), row["results"][arm]["events"]


def audit(records):
    expected = set(scheduled())
    stats = defaultdict(list)
    for key, events in records:
        assert key in expected, key
        expected.remove(key)
        arm = key[2]
        n = 4 if arm.startswith("warm_") else 24
        assert len(events) == n, key
        # At the same total rho, each uniform coordinate has variance 75*n/24.
        equal_sd = sqrt(75 * n / 24)
        last = 0.5
        for t, (step, clients, share, a, b, h, cost) in enumerate(events, 1):
            assert step == t and clients == 10 and 0.35 <= share <= 0.65
            if arm == "fixed":
                assert share == 0.6
            elif step == 1 or arm.endswith("equal"):
                assert share == 0.5
            if arm == "smooth":
                assert 0.35 - 1e-12 <= (share - 0.8 * last) / 0.2 <= 0.65 + 1e-12
            last = share
            assert min(a, b, h) > 0 and isclose(h, equal_sd, rel_tol=1e-12)
            assert isclose(0.5*(h/a)**2, share, rel_tol=1e-12)
            assert isclose(0.5*(h/b)**2, 1-share, rel_tol=1e-12)
            assert isclose(0.125 * sum(x**-2 for x in (a, b, h)), cost, rel_tol=1e-12)
            assert isclose(cost*n, 0.12, rel_tol=1e-12)
            if step > 1:
                delta = max(abs(a/equal_sd-1), abs(b/equal_sd-1))
                stats[key[:3]].append((share, delta))
    assert not expected, sorted(expected)[:3]
    return stats


def describe(rows):
    shares, scales = zip(*rows)
    return (len(rows), 100*min(shares), 100*max(shares),
            100*mean(abs(s-0.5) for s in shares), 100*max(scales))


def check_report(results):
    report = (HERE / "FINDINGS.md").read_text()
    for (group, task, arm), values in results.items():
        if arm != "adaptive":
            continue
        n, low, high, distance, sd = describe(values)
        study = "Initial" if group == "primary" else "Additional"
        label = "acted emotion" if task == "emotion" else task
        assert (f"| {study} {label} | {n:,} | {low:.2f}–{high:.2f} | "
                f"{distance:.3f} | {sd:.3f} |") in report
        if group == "primary":
            assert sd < 0.63


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    results = audit(ledgers())
    check_report(results)
    print("study task arm updates min_pct max_pct mean_abs_pp max_sd_change_pct")
    for key, values in sorted(results.items()):
        count, *stats = describe(values)
        print(*key, count, *(f"{v:.4f}" for v in stats))
    print("PASS allocation checks for", len(set(scheduled())), "fits")
