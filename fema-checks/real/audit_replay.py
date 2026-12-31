"""Join private fold-level aggregates or independently verify public summaries."""
import csv
from io import StringIO
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
ARMS = "centralized split clipped adaptive_clear adaptive uniform fixed".split()
PAIRS = [(ARMS[j], ARMS[j-1]) for j in range(1, 5)] + [
    ("adaptive", a) for a in ["centralized", "uniform", "fixed"]]
SEEDS = range(9011, 9016)
FOLDS = range(1, 6)


def check(value, label):
    if not value:
        raise ValueError(label)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, header, rows, create):
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    if create:
        with path.open("x") as stream:
            stream.write(out.getvalue())
    check(path.read_text() == out.getvalue(), path.name)


def combine(source, target):
    import numpy as np
    target.mkdir(exist_ok=False)
    for name in ("genres", "replay"):
        rows = [r for f in FOLDS for r in read(source / f"{name}-{f}.csv")]
        write(target / (name + ".csv"), rows[0].keys(), (r.values() for r in rows), True)
    draws = np.mean([np.load(source / f"draws-{f}.npy", allow_pickle=False) for f in FOLDS], axis=0)
    check(draws.shape == (5000, 7), "bootstrap dimensions")
    write(target / "resampled.csv", ARMS, draws, True)


def key(r):
    return int(r["fold"]), int(r["seed"]), r["arm"]


def percentile(v, q):
    v = sorted(v)
    x = q*(len(v)-1)
    i = int(x)
    return v[i]+(v[i+1]-v[i])*(x-i)


def audit(folder, create=False):
    grid = [(f,s,a) for f in FOLDS for s in SEEDS for a in ARMS]
    rows = read(folder / "replay.csv")
    check([key(r) for r in rows] == grid, "incomplete replay")
    by = {key(r):r for r in rows}
    original = {key(r):r for r in read(ROOT / "large.csv")}
    labels = read(folder / "genres.csv")
    check([(key(r),int(r["column"])) for r in labels] ==
          [(k,j) for k in grid for j in range(1,24)], "genre grid")
    support, scores = {}, {}
    drift, changed, over = [], 0, 0
    for i,k in enumerate(grid):
        r = by[k]
        f, s, a = k
        check(float(r["threshold"]) in {j/100 for j in range(10,51,5)}, "threshold")
        check(0 <= float(r["sum_error"]) < 1e-5, "sum error")
        for name in ("plot_over", "poster_over", "head_over"):
            check(0 <= int(r[name]) <= 240, "clip count")
            if a not in ("centralized","split"):
                over += int(r[name])
        if a.startswith("adaptive"):
            check(0.35 <= float(r["share_min"]) <= 0.5 <= float(r["share_max"]) <= 0.65, "shares")
        t = d = 0
        for j, rec in enumerate(labels[i*23:(i+1)*23], 1):
            tp, fp, fn = [int(rec[x]) for x in ("tp", "fp", "fn")]
            check(min(tp, fp, fn) >= 0 and tp+fp+fn <= 2000, "counts")
            check(support.setdefault((f,j),tp+fn) == tp+fn, "inconsistent support")
            t += tp
            den = 2*tp+fp+fn
            d += den
            scores[k,j] = 200*tp/max(1,den)
        micro = 200*t/max(1,d)
        macro = mean(scores[k,j] for j in range(1,24))
        check(abs(micro-float(r["micro"]))<1e-10 and abs(macro-float(r["macro"]))<1e-10, "F1")
        if k in original:
            drift.append(abs(micro-float(original[k]["micro"])))
            changed += r["threshold"] != original[k]["threshold"]
    check(len(drift)==125, "prior pairs")
    summary = []
    for j in range(1,24):
        vals = [mean(scores[(f,s,a),j] for f in FOLDS for s in SEEDS) for a in ARMS]
        summary.append([j, sum(support[f,j] for f in FOLDS), *vals, vals[4]-vals[0]])
    write(folder / "genre-summary.csv", ["column","support",*ARMS,"adaptive_minus_centralized"], summary, create)
    sample = read(folder / "resampled.csv")
    check(len(sample)==5000 and all(list(r)==ARMS and all(0<=float(v)<=100 for v in r.values())
                                   for r in sample), "resamples")
    contrasts = []
    for a,b in PAIRS:
        diff = mean(float(by[f,s,a]["micro"])-float(by[f,s,b]["micro"]) for f in FOLDS for s in SEEDS)
        boot = [float(r[a])-float(r[b]) for r in sample]
        contrasts.append([a,b,*[f"{x:.8f}" for x in (diff,percentile(boot,.025),percentile(boot,.975))]])
    write(folder / "contrasts.csv", ["left","right","micro_gap","conditional_p025","conditional_p975"],
          contrasts,create)
    adaptive = [r for r in rows if r["arm"]=="adaptive"]
    print("PASS 175 fits, 4025 genre checks, 5000 stratified draws")
    print("Threshold changes", changed, "micro changes", sum(d>1e-10 for d in drift), "max", max(drift))
    print("Clips", over, "of", 5*25*240*3, "adaptive share range",
          min(float(r["share_min"]) for r in adaptive), max(float(r["share_max"]) for r in adaptive))
    print("Genre losses", sum(r[-1]<0 for r in summary), "ties",sum(r[-1]==0 for r in summary))


if __name__ == "__main__":
    if len(sys.argv)==3:
        source, target = map(Path, sys.argv[1:])
        combine(source, target)
        audit(target, True)
    elif len(sys.argv)==1:
        audit(ROOT)
    else:
        sys.exit("Use no arguments for audit, or source and fresh output directories to combine.")
