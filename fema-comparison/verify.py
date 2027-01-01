"""Check the archived comparison or collect new results. Standard library only."""

from pathlib import Path
import math, csv, sys, statistics as st
from collections import defaultdict

here = Path(__file__).resolve().parent
arms = ["split0", "split01", "split1", "matched"]
units = [("movie", 1, i) for i in range(92001, 92006)] + [
    ("sound", j, i) for j in range(1, 6) for i in range(93001, 93004)
]


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def key(r):
    return r["task"], int(r["fold"]), int(r["seed"])


def emit(p, rows):
    with p.open("x") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(folder):
    rows, events = [], []
    for task, fold, seed in units:
        for arm in arms:
            name = f"{task}-{fold}-{seed}-{arm}.csv"
            (row,) = read(folder / name)
            assert key(row) == (task, fold, seed) and row["arm"] == arm
            rows.append(row)
            for e in read(folder / ("events-" + name)):
                events.append(
                    dict(
                        task=task,
                        fold=fold,
                        seed=seed,
                        arm=arm,
                        clip="",
                        sd="",
                        rho="",
                        upload="",
                        reply="",
                    )
                    | e
                )
    return rows, events


def verify(rows, events, base):
    expected = {(u, a) for u in units for a in arms}
    assert len(rows) == 80 and {(key(r), r["arm"]) for r in rows} == expected
    assert len(events) == 1920 and {
        (key(r), r["arm"], int(r["step"])) for r in events
    } == {(u, a, i) for u, a in expected for i in range(1, 25)}
    by = defaultdict(list)
    for e in events:
        movie = e["task"] == "movie"
        arm = e["arm"]
        by[key(e), arm].append(e)
        count = {
            "matched": 2 if movie else 3,
            "split01": 4 if movie else 32,
            "split0": 0,
            "split1": 0,
        }[arm]
        assert int(e["blocks"]) == count
        err = float(e["max_error"])
        if arm == "matched":
            c, s = float(e["clip"]), float(e["sd"])
            assert int(e["upload"]) > int(e["reply"]) > 0
            assert abs(c - math.sqrt(3) / 4) < 1e-12 and abs(s - 20 * c) < 1e-12
            assert (
                abs(float(e["rho"]) - 0.5 * (2 * c / s) ** 2) < 1e-12
                and 0 <= err < 1e-5
            )
        else:
            assert all(not e[k] for k in ("clip", "sd", "rho", "upload", "reply"))
            assert 0 <= err <= (2**-23 + 1e-12 if arm == "split01" else 0)
    refs = [r for r in base if r["arm"] == "adaptive10"]
    orig = {key(r): r for r in refs}
    assert len(refs) == 20 and set(orig) == set(units)
    grid = {}
    for row in rows:
        u, a = key(row), row["arm"]
        assert all(
            row[k] == orig[u][k] for k in ("fit", "calibration", "evaluation", "steps")
        )
        log = by[u, a]
        assert int(row["steps"]) == len(log) == 24 and int(row["blocks"]) == sum(
            int(e["blocks"]) for e in log
        )
        assert float(row["max_error"]) == max(float(e["max_error"]) for e in log)
        n = int(row["evaluation"])
        if u[0] == "movie":
            tp, fp, fn = map(int, (row["tp"], row["fp"], row["fn"]))
            assert min(tp, fp, fn) >= 0 and tp + fn == 6277 and fp <= 23 * n - 6277
            assert float(row["threshold"]) in [i / 100 for i in range(10, 51, 5)]
            score = 200 * tp / (2 * tp + fp + fn)
        else:
            assert not row["threshold"] and 0 <= int(row["correct"]) <= n
            score = 100 * int(row["correct"]) / n
        auc = 50 * int(row["rank2"]) / (int(row["fit"]) * n)
        assert (
            0 <= auc <= 100
            and abs(score - float(row["primary"])) < 1e-9
            and abs(auc - float(row["auc"])) < 1e-9
        )
        grid[u, a] = row
    results = []
    for task in ("movie", "sound"):
        us = [u for u in units if u[0] == task]
        for a in ["adaptive10"] + arms:
            for metric in ("primary", "auc"):
                vals = []
                diffs = defaultdict(list)
                for u in us:
                    x = float((orig[u] if a == "adaptive10" else grid[u, a])[metric])
                    vals.append(x)
                    diffs[u[2]].append(float(orig[u][metric]) - x)
                delta = [st.mean(group) for group in diffs.values()]
                k = len(delta)
                half = (
                    (2.776445105 if k == 5 else 4.302652730)
                    * st.stdev(delta)
                    / math.sqrt(k)
                )
                mean = st.mean(delta)
                results.append(
                    dict(
                        task=task,
                        arm=a,
                        metric=metric,
                        n_fits=len(us),
                        seeds=k,
                        mean=st.mean(vals),
                        fema_minus_arm=mean,
                        sd=st.stdev(delta),
                        lo=mean - half,
                        hi=mean + half,
                        positive=sum(x > 0 for x in delta),
                    )
                )
    return results


def main():
    assert __debug__
    base = read(here.parent / "fema-checks/rebuild/fits.csv")
    if len(sys.argv) == 2:
        folder = Path(sys.argv[1])
        rows, events = collect(folder)
        summary = verify(rows, events, base)
        for name, data in [("fits", rows), ("steps", events), ("summary", summary)]:
            emit(folder / (name + ".csv"), data)
    else:
        assert len(sys.argv) == 1
        rows, events = read(here / "fits.csv"), read(here / "steps.csv")
        summary = verify(rows, events, base)
        for x, y in zip(read(here / "summary.csv"), summary, strict=True):
            assert x.keys() == y.keys()
            for k, v in y.items():
                if str(v) != x[k]:
                    assert abs(float(x[k]) - float(v)) < 1e-10
        for data, i, k, value in [
            (rows, 0, "rank2", "-1"),
            (rows, 2, "primary", "-1"),
            (events, 0, "blocks", "555"),
            (events, 72, "rho", "0"),
            (events, 24, "step", "2"),
        ]:
            old = data[i][k]
            data[i][k] = value
            try:
                verify(rows, events, base)
            except AssertionError:
                pass
            else:
                raise ValueError("Accepted invalid " + k)
            data[i][k] = old
        print("Rejected five invalid records")
    for row in summary:
        if row["metric"] == "primary":
            print(
                row["task"],
                row["arm"],
                *(round(row[k], 3) for k in ("mean", "fema_minus_arm", "lo", "hi")),
            )
    print("Verified all 80 fits and 1,920 round records")


if __name__ == "__main__":
    main()
