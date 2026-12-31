"""Paired sensitivity of archived compact scores. No model or data imports."""
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
import csv
import hashlib
import io
import itertools
import signal
import sys

ROOT = Path(__file__).resolve().parent
DIGEST = {
    "small": "53f75069b156b5c4a22e41ded0f54c711fa6bce54ae4170eb30050df9584cc08",
    "large": "0494cfcb2aa67ee324fde9da8083ee419360a9243f4783e19666a2c1304effdf",
    "fresh": "df698bf15b4a8f90b46dc06a7b897572cf47da1f041d5c839d30716750d51860",
}
COMMON = ("centralized", "uniform", "fixed")
BASE = COMMON + ("adaptive", "adaptive_clear")
SPECS = {
    "small": (600, range(5), range(8911, 8913), BASE + ("uneven_weighted", "uneven_equal")),
    "large": (2000, range(5), range(9011, 9016),
              BASE + ("uneven_weighted", "uneven_equal", "label_sorted")),
    "fresh": (2519, range(1), range(21001, 21021),
              BASE + ("split", "clipped", "reverse", "half", "double", "tight_clean",
                      "tight", "plot_only", "poster_only")),
}
FIELDS = ("study reference pairs wins ties losses min_gap max_gap mean_gap "
          "omit_fold_min omit_fold_max omit_seed_min omit_seed_max pooled_folds_gap "
          "unique_stream_pairs unique_stream_folds unique_stream_gap "
          "balanced_pairs balanced_gap").split()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read(name):
    with (ROOT / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def micro(counts):
    tp, fp, fn = counts
    return F(200 * tp, 2 * tp + fp + fn)


def grid(name, records):
    n, folds, seeds, arms = SPECS[name]
    grouped, support = {}, {}
    for r in records:
        f, s, a = int(r.get("fold", 1)) - 1, int(r["seed"]), r["arm"]
        require(r.get("study", "fresh") == name and int(r["n"]) == n, "sample")
        require((f, s, a) not in grouped, "duplicate")
        t, p, m = (int(r[k]) for k in ("tp", "fp", "fn"))
        require(min(t, p, m) >= 0 and 0 < t + p + m <= n * 23, "counts")
        require(support.setdefault(f, t + m) == t + m, "support")
        require(abs(micro((t, p, m)) - F(r["micro"])) < F(1, 10**9), "score")
        grouped[f, s, a] = (t, p, m)
    require(set(grouped) == set(itertools.product(folds, seeds, arms)), "incomplete grid")
    return grouped


def stream(pair):
    f, s = pair
    return 700000 + 100 * f + s


def folded(diffs, folds, keep):
    # Equal fold weight even when the exclusion creates unequal seed counts.
    parts = [[diffs[f, s] for j, s in keep if j == f] for f in folds]
    return mean(map(mean, parts)) if parts and all(parts) else None


def limits(diffs, folds, seeds, axis):
    if len((folds, seeds)[axis]) == 1:
        return None, None
    values = []
    for omit in (folds, seeds)[axis]:
        keep = [pair for pair in diffs if pair[axis] != omit]
        used = [f for f in folds if axis == 1 or f != omit]
        values.append(folded(diffs, used, keep))
    return min(values), max(values)


def pooled(records, folds, seed, arm):
    return micro(tuple(sum(counts) for counts in zip(*(records[f, seed, arm] for f in folds))))


def display(x):
    return "" if x is None else f"{float(x):.9f}"


def results(name, records, collisions):
    _, folds, seeds, _ = SPECS[name]
    pairs = list(itertools.product(folds, seeds))
    clean = [pair for pair in pairs if stream(pair) not in collisions]
    affected = {s for f, s in pairs if stream((f, s)) in collisions}
    balanced = [(f, s) for f, s in pairs if s not in affected]
    summary = read(name + "-summary")
    if name == "fresh":
        archived = {r["arm"]: F(r["micro"]) for r in summary}
    else:
        archived = {r["condition"]: F(r["mean"]) for r in summary if r["metric"] == "micro"}
    refs = COMMON + (("reverse", "plot_only", "poster_only") if name == "fresh" else ())
    for arm in ("adaptive", *refs):
        scores = {(f, s): micro(records[f, s, arm]) for f, s in pairs}
        require(abs(folded(scores, folds, pairs) - archived[arm]) <= F(1, 2000000), "mean")
    for ref in refs:
        gaps = {(f, s): micro(records[f, s, "adaptive"]) - micro(records[f, s, ref])
                for f, s in pairs}
        pool = None
        if len(folds) > 1:
            pool = mean(pooled(records, folds, s, "adaptive") - pooled(records, folds, s, ref)
                        for s in seeds)
        v = list(gaps.values())
        values = [min(v), max(v), folded(gaps, folds, pairs),
                  *limits(gaps, folds, seeds, 0), *limits(gaps, folds, seeds, 1), pool]
        yield [name, ref, len(v), sum(x > 0 for x in v), v.count(0), sum(x < 0 for x in v),
               *map(display, values), len(clean), len({f for f, s in clean}),
               display(folded(gaps, folds, clean)), len(balanced),
               display(folded(gaps, folds, balanced))]


def controls():
    gaps = {(0, 1): F(1), (0, 2): F(3), (1, 1): F(5), (1, 2): F(7)}
    require(limits(gaps, (0, 1), (1, 2), 0) == (2, 6), "fold deletion")
    require(limits(gaps, (0, 1), (1, 2), 1) == (3, 5), "seed deletion")
    require(folded(gaps, (0, 1), [(0, 1), (1, 1), (1, 2)]) == F(7, 2), "unequal")
    require(folded(gaps, (0, 1), [(0, 1)]) is None, "missing fold")
    data = {(0, 1, "a"): (1, 0, 0), (1, 1, "a"): (0, 6, 0)}
    require(pooled(data, (0, 1), 1, "a") == 25, "pooled control")
    good = read("small")
    corrupt = [good[:-1], good + good[:1]]
    for key, value in [("arm", "other"), ("fold", "9"), ("seed", "0"), ("n", "1"),
                       ("study", "large"), ("tp", "-1"), ("fn", "50000"), ("micro", "0")]:
        corrupt.append([dict(good[0], **{key: value})] + good[1:])
    # Keep the stored score consistent with the perturbation to isolate support checking.
    changed = dict(good[-1], fn=str(int(good[-1]["fn"]) + 1))
    changed["micro"] = str(micro(tuple(int(changed[k]) for k in ("tp", "fp", "fn"))))
    corrupt.append(good[:-1] + [changed])
    for fixture in corrupt:
        try:
            grid("small", fixture)
        except ValueError:
            continue
        raise ValueError("corruption accepted")
    return len(corrupt)


def run():
    require("manual_seed(700000 + 100 * fold + seed)" in (ROOT / "study.py").read_text(),
            "noise formula changed")
    require("seed, 0, server," in (ROOT / "fresh.py").read_text(), "reserved schedule")
    streams = {}
    for name, (_, folds, seeds, _) in SPECS.items():
        streams[name] = set(map(stream, itertools.product(folds, seeds)))
        require(len(streams[name]) == len(folds) * len(seeds), "within-sample collision")
    shared = streams["small"] & streams["large"]
    require(len(shared) == 8 and not streams["fresh"] & (streams["small"] | streams["large"]),
            "cross-sample schedule")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for name, digest in DIGEST.items():
        require(hashlib.sha256((ROOT / (name + ".csv")).read_bytes()).hexdigest() == digest, name)
        rows = read(name)
        data = list(results(name, grid(name, rows), shared))
        require(data == list(results(name, grid(name, rows[::-1]), shared)), "input order")
        writer.writerows(data)
    return out.getvalue()


if __name__ == "__main__":
    if hasattr(signal, "alarm"):
        signal.alarm(30)
    rejected = controls()
    output = run()
    if sys.argv[1:] == ["--stdout"]:
        sys.stdout.write(output)
    else:
        require(len(sys.argv) == 1, "use --stdout to print the aggregate table")
        require(output.encode() == (ROOT / "stability.csv").read_bytes(), "stability table")
        print(f"PASS 12 paired contrasts, 8 overlapping streams, {rejected} rejections")
