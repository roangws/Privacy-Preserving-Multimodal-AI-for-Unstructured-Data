"""Recompute the expected synthetic threshold decisions using exact fractions."""
import csv
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from itertools import product

COLUMNS = ([75,125,175,225,375,425,475,525]*3)[:23]
CUTS = list(range(100,501,50))
TARGET = {"low":150,"high":400,"plateau":250,"empty":1000}
CASES = [("low","high"),("low","low"),("high","low"),("plateau","high"),("empty","high")]
SIZES = {"small":14,"large":40,"replay":35,"fresh":56}
FIELDS = ("driver block validation evaluation selections candidates low_offset_threshold "
          "high_offset_threshold mean_micro common_scores wrong_source_rejected "
          "wrong_tie_rejected early_score_rejected").split()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(None)
def reference(target, offset, threshold):
    actual = {j for j,v in enumerate(COLUMNS) if v>=TARGET[target]}
    predicted = {j for j,v in enumerate(COLUMNS) if v+offset>=threshold}
    return Fraction(200*len(actual & predicted), max(1,len(actual)+len(predicted)))


@lru_cache(None)
def best(target, offset):
    scores = {j:reference(target,offset,j) for j in CUTS}
    return tuple(j for j in CUTS if scores[j]==max(scores.values()))


def verify(rows):
    scopes = list(product(SIZES,range(1,6),CASES))
    check(len(rows)==len(scopes), "coverage")
    for r,(name,block,(v,e)) in zip(rows,scopes,strict=True):
        n = SIZES[name]
        check(list(r)==FIELDS and [r["driver"],int(r["block"]),r["validation"],r["evaluation"]]
              == [name,block,v,e], "scope")
        check(int(r["selections"])==n and int(r["candidates"])==9*n, "grid")
        expected = [max(best(v,d)) for d in (0,50)]
        check([int(r[k]) for k in FIELDS[6:8]]==expected, "wrong selection")
        score = sum(reference(e,50*(i%2),expected[i%2]) for i in range(n))/n
        check(abs(float(r["mean_micro"])-float(score))<=1e-9, "evaluation score")
        counts = [n if name=="fresh" else 0,n if (v,e)==("low","high") else 0,
                  n if v in ("plateau","empty") else 0,1]
        check([int(r[k]) for k in FIELDS[9:]]==counts, "controls")
    for start in range(0,len(rows),len(CASES)):
        a,b,c = rows[start:start+3]
        for k in FIELDS[6:8]:
            check(a[k]==b[k] and b[k]!=c[k],"label perturbations")
        check(a["mean_micro"]!=b["mean_micro"],"unchanged evaluation score")
    return sum(int(r["selections"]) for r in rows)


if __name__=="__main__":
    with Path(__file__).with_name("selection.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    total = verify(data)
    print("PASS",total,"synthetic selections and",total*9,"candidate scores")
