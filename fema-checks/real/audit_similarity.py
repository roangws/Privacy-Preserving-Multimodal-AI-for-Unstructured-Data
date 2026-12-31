"""Check aggregate relationships and produce a compact summary without source data."""
import csv
from pathlib import Path
from itertools import product
from audit_replay import check, write

ROOT = Path(__file__).resolve().parent
CUTS = ["0.95","0.99","0.999"]
MODES = ["plot","poster","either","both"]
ROLES = ["eval_fit","eval_valid","eval_prior","valid_fit"]
STUDIES = {"small":(5,600,600,1800),"large":(5,2000,2000,6000),"fresh":(1,2519,2000,11000)}
HEADER = "study fold comparison cutoff modality queries references pairs matched_pairs matched_queries".split()


def verify(rows):
    expected = [(s,str(f+1),r,c,m) for s,(folds,*_) in STUDIES.items()
                for f,r,c,m in product(range(folds),ROLES,CUTS,MODES)]
    check(len(rows)==len(expected) and all(list(r)==HEADER for r in rows), "grid")
    table = {}
    for key,row in zip(expected,rows,strict=True):
        check(tuple(row[x] for x in HEADER[:5])==key, "wrong order or key")
        s,f,r,c,m = key
        _,t,v,a = STUDIES[s]
        n,ref,pairs,hits,items = [int(row[x]) for x in HEADER[5:]]
        check(n==(v if r=="valid_fit" else t) and ref==dict(zip(ROLES,[a,v,a+v,a]))[r], "partition")
        check(pairs==n*ref and 0<=items<=n and items<=hits<=items*ref, "count bounds")
        table[key] = hits,items
        if c!=CUTS[0]:
            lower = table[s,f,r,CUTS[CUTS.index(c)-1],m]
            check(hits<=lower[0] and items<=lower[1], "cutoff order")
        if r=="eval_prior":
            x,y = (table[s,f,z,c,m] for z in ROLES[:2])
            check(hits==x[0]+y[0] and max(x[1],y[1])<=items<=x[1]+y[1], "reference union")
        if m=="both":
            x,y,z = (table[s,f,r,c,k] for k in MODES[:3])
            check(hits<=min(x[0],y[0]) and z[0]==x[0]+y[0]-hits, "modality pair union")
            check(max(x[1],y[1])<=z[1]<=x[1]+y[1]-items, "modality query union")
    result = []
    for s,(folds,t,v,a) in STUDIES.items():
        for c,m in product(CUTS,MODES):
            count = [table[s,str(f+1),"eval_prior",c,m] for f in range(folds)]
            hits,items = map(sum,zip(*count))
            result.append([s,c,m,t*folds,v+a,t*folds*(v+a),hits,items,f"{100*items/(t*folds):.5f}"])
    return result


def main(create=False):
    with (ROOT/"similarity.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = verify(rows)
    for i, field, value in [(0,"matched_queries","-1"),(3,"matched_pairs","-1"),
                            (8,"fold","2"),(104,"references","7"),(160,"pairs","0"),
                            (520,"modality","both"),(527,"matched_pairs","1")]:
        broken = [dict(r) for r in rows]
        broken[i][field] = value if value!=broken[i][field] else "invalid"
        try:
            verify(broken)
        except ValueError:
            continue
        raise ValueError("corruption accepted")
    header = "study cutoff modality queries references_per_query pairs matched_pairs matched_queries pct_queries"
    write(ROOT/"similarity-summary.csv",header.split(),summary,create)
    primary, = [r for r in summary if r[:3]==["fresh","0.99","either"]]
    print("PASS 528 similarity rows, 7 rejections, primary matched movies",primary[7],"of",primary[3])


if __name__=="__main__":
    import sys
    check(sys.argv[1:] in ([], ["--export"]), "arguments")
    main(bool(sys.argv[1:]))
