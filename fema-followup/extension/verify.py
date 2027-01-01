"""Combine local worker files with --runs PATH, or independently check archived aggregates."""

from pathlib import Path as P
import csv, math, statistics as st, sys, itertools, io
from collections import defaultdict

assert __debug__


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def encode(rows):
    f = io.StringIO()
    cw = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    cw.writeheader()
    cw.writerows(rows)
    return f.getvalue()


def get(filename):
    if len(sys.argv) == 1:
        return read(filename + ".csv")
    assert sys.argv[1] == "--runs" and len(sys.argv) == 3
    return [
        row
        for task in ("movie", "sound")
        for j in range(1, 6)
        for row in read(
            P(sys.argv[2])
            / (
                ("events-" if filename == "ledger" else "")
                + task
                + "-"
                + str(j)
                + ".csv"
            )
        )
    ]


fits, events = get("additional"), get("ledger")


def unit(x):
    return x["task"], int(x["fold"]), int(x["seed"])


def key(x):
    return unit(x) + (x["arm"], int(x["m"]))


expected = {("movie", 1, s) for s in range(92001, 92006)} | {
    ("sound", f, s) for f in range(1, 6) for s in range(93001, 93004)
}
assert len(fits) == 100 and len(events) == 2400
ref = read("../records/privacy-fits.csv")
groups = {unit(x): x for x in ref if x["arm"] == "central"}
assert set(groups) == expected
newkeys = {
    u + (a, m)
    for u in expected
    for a, m in [
        ("uniform", 6),
        ("adaptive", 6),
        ("uniform", 8),
        ("adaptive", 8),
        ("split", 10),
    ]
}
assert {key(x) for x in fits} == newkeys
assert {(key(x), int(x["step"])) for x in events} == set(
    itertools.product(newkeys, range(1, 25))
)
err = defaultdict(float)
cost = defaultdict(float)
for row in events:
    k = key(row)
    caps = [float(row["clip_" + a]) for a in ("a", "b", "head")]
    sd = [float(row["sd_" + a]) for a in ("a", "b", "head")]
    assert min(caps + sd) > 0 and abs(sum(c**2 for c in caps) - 3 * 0.25**2) < 1e-12
    if k[3] == "split":
        assert (
            all(
                abs(c * c - 3 * 0.25**2 * w) < 1e-12
                for c, w in zip(caps, (0.25, 0.25, 0.5))
            )
            and len(set(sd)) == 1
        )
    else:
        assert caps == [0.25] * 3
        weights = [1.5 * (0.5 * k[4] / s) ** 2 for s in sd]
        assert (
            abs(weights[2] - 0.5) < 1e-10 and abs(weights[0] + weights[1] - 1) < 1e-10
        )
        assert 0.349999 < weights[0] < 0.650001
        if k[3] == "uniform" or row["step"] == "1":
            assert abs(weights[0] - 0.5) < 1e-10
    z = sum(0.5 * (2 * c / s) ** 2 for c, s in zip(caps, sd))
    assert abs(z - float(row["rho"])) < 1e-12 and abs(z - 0.5 / k[4] ** 2) < 1e-12
    err[k] = max(err[k], float(row["error"]))
    cost[k] += z
    assert 0 <= float(row["error"]) < 1e-5
scores = {}
for x in fits:
    ku = key(x)
    size = groups[unit(x)]
    assert all(x[n] == size[n] for n in ("evaluation", "fit", "calibration"))
    assert (
        int(x["upload"]) > int(x["reply"]) > 0
        and abs(err[ku] - float(x["max_error"])) < 1e-14
    )
    assert abs(cost[ku] - 12 / ku[4] ** 2) < 1e-10
    if x["task"] == "movie":
        tp, fp, fn = [int(x[n]) for n in ("tp", "fp", "fn")]
        assert (
            tp + fn == 6277
            and min(tp, fp, fn) >= 0
            and int(round(float(x["threshold"]) * 100)) in range(10, 51, 5)
        )
        val = 200 * tp / (2 * tp + fp + fn)
    else:
        assert 0 <= int(x["correct"]) <= int(x["evaluation"])
        val = 100 * int(x["correct"]) / int(x["evaluation"])
    assert abs(float(x["primary"]) - val) < 1e-9
    scores[ku] = val
for x in ref:
    if x["arm"] in ("uniform4", "adaptive4", "uniform10", "adaptive10"):
        scores[unit(x) + (x["arm"].rstrip("014"), int(x["multiplier"]))] = float(
            x["primary"]
        )
table = []
for task, m in itertools.product(("movie", "sound"), (10, 8, 6, 4)):
    rho = 12 / m**2
    eps = rho + 2 * math.sqrt(rho * math.log(1e6))
    us = sorted(u for u in expected if u[0] == task)
    for arm in ["uniform", "adaptive", "split"] if m == 10 else ["uniform", "adaptive"]:
        values = [scores[u + (arm, m)] for u in us]
        d = [scores[u + ("adaptive", m)] - scores[u + (arm, m)] for u in us]
        grouped = defaultdict(list)
        for u, v in zip(us, d):
            grouped[u[2] if task == "movie" else u[1]].append(v)
        means = list(map(st.mean, grouped.values()))
        assert len(means) == 5
        table.append(
            dict(
                task=task,
                m=m,
                epsilon=eps,
                arm=arm,
                fits=len(us),
                utility=st.mean(values),
                adaptive_minus_arm=st.mean(means),
                paired_sd=st.stdev(means),
                wins=sum(v > 0 for v in means),
            )
        )
        print(
            task,
            m,
            arm,
            *(
                round(v, 4)
                for v in (eps, st.mean(values), st.mean(means), st.stdev(means))
            ),
            sum(v > 0 for v in means),
        )
for name, rows in [("additional", fits), ("ledger", events), ("curve", table)]:
    path = P(name + ".csv")
    if len(sys.argv) > 1:
        with path.open("x") as f:
            f.write(encode(rows))
    if name == "curve":
        for a, b in zip(read(path), rows, strict=True):
            assert all(
                a[k] == str(v) if isinstance(v, str) else abs(float(a[k]) - v) < 1e-9
                for k, v in b.items()
            )
print(
    "PASS 100 follow-up fits, 2400 encrypted steps and matched contrasts. Max error",
    max(err.values()),
)
