"""Deterministic bounds for fixed-prediction evaluation deletions using aggregates."""
from fractions import Fraction
from itertools import product
from math import floor, ceil
from pathlib import Path
from statistics import mean
import sys
import time

from audit_replay import check, read, write
from audit_similarity import verify
from audit_fresh import audit

ROOT = Path(__file__).resolve().parent
CONTROLS = ("centralized", "uniform", "fixed", "plot_only", "poster_only")
HEADER = "cutoff max_movies contrast original_gap lower upper direction"


def score(tp, errors):
    return Fraction(200*tp, max(1, 2*tp+errors))


def interval(tp, errors, budget):
    check(min(tp, errors, budget)>=0, "negative count")
    return score(max(0,tp-budget),errors), score(tp,max(0,errors-budget))


def controls():
    cases = 0
    for t,e,b in product(range(11),range(11),range(21)):
        values = [score(t-i,e-j) for i in range(t+1) for j in range(e+1) if i+j<=b]
        check((min(values),max(values))==interval(t,e,b), "exhaustive control")
        cases += 1
    return cases


def main(export):
    start = time.monotonic()
    cases = controls()
    audit(ROOT)
    summary = verify(read(ROOT/"similarity.csv"))
    budgets = [(r[1],r[7]) for r in summary if r[0]=="fresh" and r[2]=="either"]
    check(len(budgets)==3, "cutoff grid")
    counts = {}
    for row in read(ROOT/"fresh.csv"):
        t,e = int(row["tp"]),int(row["fn"])+int(row["fp"])
        value = score(t,e)
        check(float(value)==float(row["micro"]) and interval(t,e,0)==(value,value), "baseline")
        counts[int(row["seed"]),row["arm"]] = t,e
    rows = []
    for other in CONTROLS:
        prev = None
        for cut,k in budgets:
            triples = []
            for seed in range(21001,21021):
                x,y = (counts[seed,arm] for arm in ("adaptive",other))
                left, right = (interval(*z,23*k) for z in (x,y))
                triples.append((score(*x)-score(*y),left[0]-right[1],left[1]-right[0]))
            gap, lo, hi = map(mean,zip(*triples))
            check(lo<=gap<=hi, "containment")
            check(prev is None or prev[0]<=lo<=hi<=prev[1], "nesting")
            prev = lo,hi
            direction = "negative" if hi<0 else "positive" if lo>0 else "unresolved"
            rows.append([cut,k,"adaptive_minus_"+other,f"{float(gap):.6f}",
                         f"{floor(lo*10**6)/10**6:.6f}",f"{ceil(hi*10**6)/10**6:.6f}",direction])
    check(time.monotonic()-start < 30, "time limit")
    write(ROOT/"bounds.csv",HEADER.split(),rows,export)
    print("PASS",cases,"count controls and",len(rows),"deletion bounds")


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--export"]), "arguments")
    main(bool(sys.argv[1:]))
