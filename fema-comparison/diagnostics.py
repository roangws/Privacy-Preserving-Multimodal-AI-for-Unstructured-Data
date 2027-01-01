"""Recompute the additional controls from aggregate data."""

from verify import key, read, emit, here
from pathlib import Path
import sys, statistics as st, math
from collections import defaultdict, Counter

arms = ["split01", "matched", "joint", "adaptive10"]
units = [("movie", 1, i) for i in range(92101, 92111)] + [
    ("sound", j, i) for j in range(1, 6) for i in range(93101, 93104)
]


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
                        clients="",
                        share="",
                        sa="",
                        sb="",
                        sh="",
                    )
                    | e
                )
    return rows, events


def constant(data, task, fold):
    def counts(role):
        matches = [
            r
            for r in data
            if r["task"] == task and int(r["fold"]) == fold and r["role"] == role
        ]
        return {int(r["label"]): int(r["positive"]) for r in matches}, int(
            matches[0]["examples"]
        )

    c, n = counts("calibration")
    e, m = counts("evaluation")
    if task == "sound":
        return 100 * e[max(sorted(c), key=c.get)] / m, ""

    def micro(th, table, number):
        cols = [k for k in c if c[k] / n >= th]
        return (
            200
            * sum(table[k] for k in cols)
            / (sum(table.values()) + number * len(cols))
        )

    _, th = max((micro(i / 100, c, n), i / 100) for i in range(10, 51, 5))
    return micro(th, e, m), str(th)


def verify(rows, events):
    expected = {(u, a) for u in units for a in arms}
    assert len(rows) == 100 and {(key(r), r["arm"]) for r in rows} == expected
    assert len(events) == 2400 and {
        (key(r), r["arm"], int(r["step"])) for r in events
    } == {(u, a, i) for u, a in expected for i in range(1, 25)}
    by = defaultdict(list)
    for e in events:
        movie = e["task"] == "movie"
        arm = e["arm"]
        by[key(e), arm].append(e)
        count = {
            "matched": 2 if movie else 3,
            "joint": 1 if movie else 3,
            "adaptive10": 1 if movie else 3,
            "split01": 4 if movie else 32,
        }[arm]
        assert int(e["blocks"]) == count
        assert 0 <= float(e["max_error"]) < 1e-5
        if arm == "split01":
            assert not e["rho"] and float(e["max_error"]) <= 2**-23 + 1e-12
            continue
        if arm == "adaptive10":
            w = float(e["share"])
            assert 0.349999 <= w <= 0.650001 and int(e["clients"]) == 10
            for k, p in zip(("sa", "sb", "sh"), (w, 1 - w, 0.5)):
                assert abs(float(e[k]) - 5 * math.sqrt(1.5 / p)) < 1e-10
        else:
            c, s = float(e["clip"]), float(e["sd"])
            assert int(e["upload"]) > int(e["reply"]) > 0
            assert abs(c - math.sqrt(3) / 4) < 1e-12 and abs(s - 20 * c) < 1e-12
        assert abs(float(e["rho"]) - 0.005) < 1e-12
    labels = read(here / "labels.csv")
    baseline = {(t, f): constant(labels, t, f) for t, f, i in units}
    sizes = {(r["task"], int(r["fold"]), r["role"]): int(r["examples"]) for r in labels}
    grid = {}
    for x in rows:
        u, a = key(x), x["arm"]
        log = by[u, a]
        assert int(x["steps"]) == len(log) == 24 and int(x["blocks"]) == sum(
            int(e["blocks"]) for e in log
        )
        assert float(x["max_error"]) == max(float(e["max_error"]) for e in log)
        n = int(x["evaluation"])
        for role in ["fit", "evaluation", "calibration"]:
            assert int(x[role]) == sizes[u[:2] + (role,)]
        if u[0] == "movie":
            tp, fp, fn = map(int, (x["tp"], x["fp"], x["fn"]))
            assert min(tp, fp, fn) >= 0 and tp + fn == 6277 and fp <= 23 * n - 6277
            assert float(x["threshold"]) in [i / 100 for i in range(10, 51, 5)]
            score = 200 * tp / (2 * tp + fp + fn)
        else:
            assert not x["threshold"] and 0 <= int(x["correct"]) <= n
            score = 100 * int(x["correct"]) / n
        assert 0 <= int(x["rank2"]) <= 2 * int(x["fit"]) * n
        assert abs(score - float(x["primary"])) < 1e-9
        assert abs(50 * int(x["rank2"]) / (int(x["fit"]) * n) - float(x["auc"])) < 1e-9
        assert 1 <= int(x["distinct"]) <= n and math.ceil(
            n / int(x["distinct"])
        ) <= int(x["mode"]) <= n + 1 - int(x["distinct"])
        assert 0 <= int(x["changed"]) <= n and 0 <= float(x["shifted"]) <= 100
        if not int(x["changed"]):
            assert float(x["shifted"]) == float(x["primary"])
        value, th = baseline[u[:2]]
        assert (
            abs(float(x["constant"]) - value) < 1e-9 and x["constant_threshold"] == th
        )
        grid[u, a] = x
    results = []
    for task in ("movie", "sound"):
        us = [u for u in units if u[0] == task]
        for a in arms:
            sample = [grid[u, a] for u in us]

            def avg(k):
                return st.mean(float(x[k]) for x in sample)

            d = defaultdict(list)
            for u in us:
                d[u[2]].append(
                    float(grid[u, "joint"]["primary"]) - float(grid[u, a]["primary"])
                )
            paired = [st.mean(group) for group in d.values()]
            half = (
                (2.262157163 if task == "movie" else 4.30265273)
                * st.stdev(paired)
                / math.sqrt(len(paired))
            )
            results.append(
                dict(
                    task=task,
                    arm=a,
                    fits=len(us),
                    primary=avg("primary"),
                    auc=avg("auc"),
                    constant=avg("constant"),
                    shifted=avg("shifted"),
                    unchanged=sum(int(x["changed"]) == 0 for x in sample),
                    single=sum(int(x["distinct"]) == 1 for x in sample),
                    median_patterns=st.median(int(x["distinct"]) for x in sample),
                    joint_minus_arm=st.mean(paired),
                    lo=st.mean(paired) - half,
                    hi=st.mean(paired) + half,
                )
            )
    return results


def joint_costs(events):
    """Retrospective accounting for the two jointly clipped networks only."""
    attention = 4 * (8 + 1) * 8 + (8 + 1) * 16 + (16 + 1) * 8 + 2 * 2 * 8
    # Seven integration blocks share weights across directions. One server block.
    trunk = 2 * (48 + 1) * 16 + 8 * attention + 2 * (8 + 1) * 8 + 2 * 8
    costs = {}
    for task, classes in (("movie", 23), ("sound", 223)):
        width = {"joint": 2 * 49 * 32 + 33 * classes, "matched": trunk + 9 * classes}
        expected = {(u, a, i) for u in units if u[0] == task
                    for a in width for i in range(1, 25)}
        traffic = defaultdict(int)
        for e in events:
            a = e["arm"]
            if e["task"] != task or a not in width:
                continue
            u = key(e)
            expected.remove((u, a, int(e["step"])))
            assert int(e["blocks"]) == math.ceil(width[a] / 4096)
            assert abs(float(e["sd"]) ** 2 - 75) < 1e-10
            up, down = int(e["upload"]), int(e["reply"])
            assert up > down > 0
            traffic[u, a] += up + down
        assert not expected
        pairs = [u for u in units if u[0] == task]
        ratios = [traffic[u, "matched"] / traffic[u, "joint"] for u in pairs]
        # E[||Z||^2] = dimension * variance before division by fit size.
        costs[task] = (len(pairs), width["matched"], width["joint"],
                       width["matched"] / width["joint"], st.median(ratios))
    return costs


if __name__ == "__main__":
    assert __debug__
    if len(sys.argv) == 2:
        folder = Path(sys.argv[1])
        rows, events = collect(folder)
        summary = verify(rows, events)
        for name, data in [
            ("repeat", rows),
            ("repeat-steps", events),
            ("repeat-summary", summary),
        ]:
            emit(folder / (name + ".csv"), data)
    else:
        assert len(sys.argv) == 1
        rows, events = read(here / "repeat.csv"), read(here / "repeat-steps.csv")
        summary = verify(rows, events)
        for x, y in zip(read(here / "repeat-summary.csv"), summary, strict=True):
            assert x.keys() == y.keys()
            for k, v in y.items():
                if str(v) != x[k]:
                    assert abs(float(x[k]) - float(v)) < 1e-10
        for data, i, k, value in [
            (rows, 0, "constant", "-1"),
            (rows, 1, "distinct", "0"),
            (events, 72, "rho", "0"),
        ]:
            old = data[i][k]
            data[i][k] = value
            try:
                verify(rows, events)
            except AssertionError:
                pass
            else:
                raise ValueError("Accepted invalid " + k)
            data[i][k] = old
        print("Rejected three corrupted controls")
    for task, (pairs, alt, compact, noise, payload) in joint_costs(events).items():
        print(f"{task} joint clipping: {pairs} pairs, {alt}/{compact} parameters, "
              f"expected squared noise ratio {noise:.3f}, median payload ratio {payload:.3f}")
    for x in summary:
        print(
            x["task"],
            x["arm"],
            *(
                round(x[k], 3)
                for k in (
                    "primary",
                    "constant",
                    "shifted",
                    "single",
                    "median_patterns",
                    "lo",
                    "hi",
                )
            ),
        )
    print("Verified 100 repeat fits and 2,400 round records")
