"""Validate every planned condition, aggregate from counts, check each noise event independently."""

import csv
import itertools
import json
import math
import statistics
from importlib.metadata import version
from pathlib import Path as P

import dp_accounting as dp
import numpy as np

assert version("dp-accounting") == "0.7.0" and __debug__
arms = [
    "central",
    "clipped",
    "clear10",
    "uniform10",
    "adaptive10",
    "audio_only",
    "video_only",
]
labels = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
seeds = [94121, 94122, 94123]
avg = statistics.mean
assert not P("out/summary.csv").exists() and not P("out/fits.csv").exists(), (
    "Use a new work directory for a fresh run"
)
manifest = json.loads(P("manifest.json").read_text())
omitted = set(map(int, json.loads(P("excluded.json").read_text())))
assert omitted <= set(range(7432))
assert 7432 - len(omitted) >= 7442 * 0.95
actors = sorted(set(r["key"][:4] for r in manifest))
assert len(actors) == 91
permutation = np.random.default_rng(94120).permutation(actors)
groups = [set(permutation[k::5]) for k in range(5)]
assert sum(len(g) for g in groups) == len(set.union(*groups)) == 91
counts = []
for f, g in enumerate(groups):
    subset = [
        r for i, r in enumerate(manifest) if i not in omitted and r["key"][:4] in g
    ]
    assert all(r["fold"] == f for r in subset)
    counts.append([sum(r["label"] == k for r in subset) for k in labels])
    assert min(counts[-1]) > 0
fits = {}
nblocks = 0
maxerr = 0
orders = [2, 3, 5, 10, 20]
for f in range(5):
    rows = json.loads(P(f"out/fold-{f}.json").read_text())
    assert len(rows) == 21
    for r in rows:
        arm = r["arm"]
        key = f, r["seed"], arm
        assert key not in fits and r["fold"] == f
        assert (
            r["ntest"] == sum(counts[f])
            and r["ncal"] == sum(counts[(f + 1) % 5])
            and r["nfit"] == 7432 - len(omitted) - r["ncal"] - r["ntest"]
        )
        cm = r["cm"]
        assert len(cm) == 6 and all(
            len(row) == 6 and all(type(v) == int and v >= 0 for v in row) for row in cm
        )
        assert list(map(sum, cm)) == counts[f]
        tp = [cm[i][i] for i in range(6)]
        actual = counts[f]
        predicted = list(map(sum, zip(*cm)))
        f1 = avg(100 * 2 * t / (a + p) for t, a, p in zip(tp, actual, predicted))
        accuracy = 100 * sum(tp) / sum(actual)
        recalls = [100 * t / n for t, n in zip(tp, actual)]
        assert (
            max(
                abs(a - b)
                for a, b in zip(
                    [r["acc"], r["macro"]] + r["rec"],
                    [accuracy, f1] + recalls,
                    strict=True,
                )
            )
            < 1e-9
        )
        encrypted = arm in arms[3:]
        noisy = arm in arms[2:]
        assert r["steps"] == 24 and r["encrypted_steps"] == 24 * int(encrypted)
        assert r["clients"] == (1 if arm == "central" else 10)
        assert (r["upload"] > 0) == (r["reply"] > 0) == encrypted and 0 <= r[
            "max_error"
        ] < 1e-5
        assert len(r["events"]) == 24 * int(noisy) and r["multiplier"] == 10 * int(
            noisy
        )
        if noisy:
            account = dp.rdp.RdpAccountant(
                orders=orders, neighboring_relation=dp.NeighboringRelation.REPLACE_ONE
            )
            for step, event in enumerate(r["events"], 1):
                j, n, w, a, b, h, rho = event
                assert (
                    (j, n) == (step, 10)
                    and 0.35 <= w <= 0.65
                    and (w == 0.5 if step == 1 or arm == "uniform10" else True)
                )
                assert abs(rho - 0.005) < 1e-12
                for sd, share in zip([a, b, h], [w, 1 - w, 0.5]):
                    assert abs(sd - 5 * math.sqrt(1.5 / share)) < 1e-11
                    account.compose(dp.GaussianDpEvent(sd / 0.25))
                    nblocks += 1
            delta = max(abs(z - order * 0.12) for z, order in zip(account.rdp, orders))
            assert delta < 1e-10
            maxerr = max(maxerr, delta)
        fits[key] = dict(
            fold=f,
            seed=r["seed"],
            arm=arm,
            n=r["ntest"],
            macro=f1,
            accuracy=accuracy,
            **dict(zip(labels, recalls)),
            encrypted_steps=r["encrypted_steps"],
            max_error=r["max_error"],
            upload=r["upload"],
            reply=r["reply"],
        )
assert set(fits) == set(itertools.product(range(5), seeds, arms)) and nblocks == 5400
assert sum(v["encrypted_steps"] for v in fits.values()) == 1440
print(
    "PASS 105 fits, 1440 encrypted updates, 5400 independently checked Gaussian block events, maximum RDP difference",
    maxerr,
)


def fold(f, arm, m="macro"):
    return avg(fits[(f, seed, arm)][m] for seed in seeds)


summary = []
for arm in arms:
    vals = {
        k: avg(fold(f, arm, k) for f in range(5))
        for k in ["macro", "accuracy"] + labels
    }
    differences = [fold(f, "adaptive10") - fold(f, arm) for f in range(5)]
    summary.append(
        dict(
            arm=arm,
            **vals,
            adaptive_minus_arm=avg(differences),
            paired_sd=statistics.stdev(differences),
            **{f"diff{i}": d for i, d in enumerate(differences, 1)},
        )
    )
    assert (
        abs(
            avg(differences)
            - (avg(fold(f, "adaptive10") for f in range(5)) - vals["macro"])
        )
        < 1e-9
    )


def save(name, items):
    with P("out", name).open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


save("fits.csv", list(fits.values()))
save("summary.csv", summary)
for r in summary:
    print(r["arm"], round(r["macro"], 3), round(r["accuracy"], 3))
print(
    "Primary macro-F1 point difference",
    summary[3]["adaptive_minus_arm"],
    "paired SD",
    summary[3]["paired_sd"],
)
print(
    "PASS rederived every score and all 5 paired fold differences. No actor-level or joint guarantee."
)
