"""Verify the archived synthetic projection controls using only Python."""
import csv
from math import isclose, isfinite
from pathlib import Path

FIELDS = ("rows split width fit validation evaluation direct_error "
          "valid_fit_drift valid_effect valid_wrong_center "
          "eval_fit_drift eval_effect eval_wrong_center frozen_drift frozen_error "
          "other_clients_changed min_gram_change max_gram_change").split()
PARTS = {3000:(1800,600,600),10000:(6000,2000,2000),15519:(11000,2000,2519)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(rows):
    expected = {(n,i,d) for n in PARTS for i in range(1,2 if n==15519 else 6)
                for d in (300,4096)}
    changed = 0
    for r in rows:
        check(list(r)==FIELDS and all(isfinite(float(v)) and float(v)>=0 for v in r.values()),
              "schema or measurement")
        n,i,d,a,b,c = (int(r[k]) for k in FIELDS[:6])
        check((n,i,d) in expected and PARTS[n]==(a,b,c), "partition")
        expected.remove((n,i,d))
        for key in ("direct_error","valid_fit_drift","eval_fit_drift","frozen_error"):
            check(float(r[key])<=1e-9,"fit separation")
        check(float(r["frozen_drift"])==0,"frozen control")
        for phase,size in (("valid",b),("eval",c)):
            check(float(r[phase+"_effect"])>1e-6,"ineffective perturbation")
            check(isclose(float(r[phase+"_wrong_center"]),20*size/n,abs_tol=1e-10,rel_tol=0),
                  "incorrect centering control")
        hits = int(r["other_clients_changed"])
        lo,hi = float(r["min_gram_change"]),float(r["max_gram_change"])
        check(lo<=hi and hits<=9 and (lo>1e-6)==(hits==9) and (hi>1e-6)==(hits>0),
              "geometry counts")
        changed += hits
    check(not expected, "missing layout")
    return changed


if __name__=="__main__":
    with Path(__file__).with_name("projection.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = verify(rows)
    invalid = [rows[:-1],rows+[rows[0]]]
    for k,v in [("frozen_drift","1"),("direct_error","nan"),("eval_wrong_center","0"),
                ("valid_fit_drift","1"),("other_clients_changed","10"),("min_gram_change","99")]:
        invalid.append([dict(rows[0],**{k:v})]+rows[1:])
    for sample in invalid:
        try:
            verify(sample)
        except ValueError:
            continue
        raise ValueError("corrupted diagnostic accepted")
    print(f"PASS 22 synthetic projections, 8 rejections, {result}/198 client geometry changes")
