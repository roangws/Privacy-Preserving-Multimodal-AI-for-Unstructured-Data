"""Screen frozen cross-partition feature pairs. Save aggregate counts only."""
import csv
import itertools
import math
from pathlib import Path
import sys
import time
import numpy as np
from study import sample, require

CUTS = (0.95, 0.99, 0.999)
MODES = ("plot", "poster", "either", "both")


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(norm).all() and (norm > 0).all(), "invalid norm")
    return x / norm


def flags(a, b, cut):
    u, v = a >= cut, b >= cut
    return u, v, u | v, u & v


def controls():
    q = unit(np.array([[1., 0.]]))
    r = unit(np.array([[1., 0.], [3., 0.], [0., 1.]]))
    a = q @ r.T
    require(a.tolist() == [[1., 1., 0.]], "copy and orthogonal control")
    for c in CUTS:
        modes = flags(a[:, 1:], a[:, 1:][:, ::-1], c)
        require([int(x.sum()) for x in modes] == [1, 1, 2, 0], "different references")
        require(flags(a, a, c)[3].sum() == 2, "same reference")
    try:
        unit(np.zeros((1, 2)))
    except ValueError:
        return
    raise ValueError("zero accepted")


def cross(left, right, deadline):
    # Retain only directional counts per row, threshold and mode in memory.
    n, m = len(left[0]), len(right[0])
    counts = [np.zeros((3, 4, k), dtype=np.int64) for k in (n, m)]
    worst = 0.
    for start in range(0, n, 256):
        require(time.monotonic() < deadline, "deadline")
        block = slice(start, start+256)
        matrices = []
        for x, y in zip(left, right, strict=True):
            z = x[block] @ y.T
            require(np.isfinite(z).all() and np.max(np.abs(z)) <= 1+1e-10, "cosine")
            if start == 0:
                for i,j in itertools.product(range(3), repeat=2):
                    value = math.fsum(float(a)*float(b) for a,b in zip(x[i], y[j], strict=True))
                    worst = max(worst, abs(value-z[i,j]))
                require(worst <= 1e-10, "scalar disagreement")
            matrices.append(z)
        for k, cut in enumerate(CUTS):
            for h, mask in enumerate(flags(*matrices, cut)):
                counts[0][k,h,block] = mask.sum(axis=1)
                counts[1][k,h] += mask.sum(axis=0)
    require(np.array_equal(counts[0].sum(axis=2), counts[1].sum(axis=2)), "pair total")
    return counts, worst


def screen(name, spans, vectors, deadline):
    history, worst = {}, 0.
    for a,b in itertools.combinations(range(len(spans)), 2):
        left, right = [[v[spans[index]] for v in vectors] for index in (a,b)]
        (history[a,b],history[b,a]), err = cross(left, right, deadline)
        worst = max(worst,err)
    print(name, "block pairs", len(history)//2, "max scalar difference", worst, flush=True)
    for fold in range(1 if name=="fresh" else 5):
        test, valid = (2,1) if name=="fresh" else (fold,(fold+1)%5)
        fit = [k for k in range(len(spans)) if k not in (test, valid)]
        for role, query, refs in [("eval_fit", test, fit), ("eval_valid", test, [valid]),
                                  ("eval_prior", test, fit+[valid]), ("valid_fit", valid, fit)]:
            hits = sum(history[query,ref] for ref in refs)
            m = sum(spans[j].stop-spans[j].start for j in refs)
            for k,cut in enumerate(CUTS):
                for h,mode in enumerate(MODES):
                    v = hits[k,h]
                    require(v.max() <= m, "invalid multiplicity")
                    yield [name,fold+1,role,cut,mode,len(v),m,len(v)*m,int(v.sum()),int((v>0).sum())]


def main(dest):
    start = time.monotonic()
    controls()
    # The shared loader verifies all four arrays. No labels enter similarity calculations.
    data, info = sample("fresh")
    require(info["accepted"] == 15519, "selection")
    vectors = [unit(v.numpy()) for v in data[:2]]
    rows = []
    for name, spans in [
        ("small", [slice(i, i+600) for i in range(0,3000,600)]),
        ("large", [slice(i, i+2000) for i in range(3000,13000,2000)]),
        ("fresh", [slice(0,11000),slice(11000,13000),slice(13000,15519)])]:
        rows.extend(screen(name, spans, vectors, start+235))
    require(len(rows)==528 and time.monotonic()-start < 235, "incomplete")
    with dest.open("x", newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow("study fold comparison cutoff modality queries references pairs matched_pairs matched_queries".split())
        writer.writerows(rows)
    print("PASS",len(rows),"rows, seconds",round(time.monotonic()-start,2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
