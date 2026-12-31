"""Paired, count-based diagnostic on fixed records. See RANKS.md."""
import argparse
from fractions import Fraction as Q
from itertools import product
from statistics import mean, stdev
from audit_rebuild import ROOT, check, data, encode

PRIMARY = "central clipped pooled10 clear10 uniform10 fixed10 adaptive10 uniform4 adaptive4".split()
START = "initial central pooled10 uniform10 adaptive10".split()


def cells(rows, start):
    result = {}
    for row in rows:
        task = row["task"]
        k = (task, int(row["fold"]), int(row["seed"]), row["arm"])
        check(k not in result, "duplicate fit")
        fit, n = int(row["fit"]), int(row["evaluation"])
        ranks = int(row["rank2"])
        check(fit > 0 and n > 0 and 0 <= ranks <= 2*fit*n, "rank support")
        auc = Q(50*ranks, fit*n)
        if task == "movie":
            tp, fp, fn = (int(row[field]) for field in ("tp","fp","fn"))
            check((fit,n)==(11000,2519) and min(tp,fp,fn)>=0, "movie counts")
            score = Q(200*tp, 2*tp+fp+fn)
        else:
            check(task=="sound" and fit==4229+int(k[1] in (4,5)) and n==1410-int(k[1]==5), "sound counts")
            score = Q(100*int(row["correct"]), n)
        check(abs(auc-Q(row["auc"])) < Q(1,10**10) and
              abs(score-Q(row["primary"])) < Q(1,10**10), "stored scores")
        result[k] = (auc, score)
    arms = START if start else PRIMARY
    expected = set(product(["movie"], [1], range(92001,92006), arms))
    expected.update(product(["sound"], range(1,6), range(93001,93004), arms))
    check(set(result)==expected, "pair coverage")
    return result


def contrasts(start):
    if start:
        return [("initial","chance")] + [(a,"initial") for a in START[1:]]
    return [(a,b) for a,b in (("adaptive10","central"),("adaptive10","uniform10"),
                               ("adaptive4","central"),("adaptive4","uniform4"),
                               ("adaptive10","adaptive4"))]


def compute(records, start):
    cube=cells(records,start)
    ref={(r["task"],r["arm"]):r for r in data(ROOT / ("start-summary.csv" if start else "summary.csv"))}
    rows=[]
    for task in ("movie","sound"):
        def units(a,idx):
            if a=="chance":
                check(idx==0, "no chance utility")
                return [Q(50)]*5
            if task=="movie":
                values=[cube[task,1,s,a][idx] for s in range(92001,92006)]
            else:
                values=[mean(cube[task,f,s,a][idx] for s in range(93001,93004)) for f in range(1,6)]
            if idx or not start:
                check(abs(mean(values)-Q(ref[task,a]["primary" if idx else "membership_auc"]))<=Q(1,200000000),
                      "published mean")
            return values

        def fmt(x):
            return f"{float(x):.8f}"

        for left,right in contrasts(start):
            for i,metric in enumerate(["auc","utility"]):
                if right=="chance" and i:
                    continue
                x,y=units(left,i),units(right,i)
                d=[u-v for u,v in zip(x,y,strict=True)]
                omissions=[mean(d[:j]+d[j+1:]) for j in range(5)]
                check(mean(omissions)==mean(d), "omission identity")
                rows.append(dict(study="start" if start else "primary",task=task,metric=metric,
                                 left=left,right=right,left_mean=fmt(mean(x)),right_mean=fmt(mean(y)),
                                 difference=fmt(mean(d)),sd=fmt(stdev(d)),positive=sum(z>0 for z in d),
                                 tie=d.count(0),negative=sum(z<0 for z in d),
                                 omission_min=fmt(min(omissions)),omission_max=fmt(max(omissions)),
                                 **{f"unit{k+1}":fmt(z) for k,z in enumerate(d)}))
    return rows


def checks(start):
    rows=data(ROOT / ("start-fits.csv" if start else "fits.csv"))
    result=compute(rows,start)
    check(result==compute(rows[::-1],start), "input order")
    for bad in [rows[:-1],rows+[rows[0]],[rows[1]]+rows[1:],
                [dict(rows[0],rank2="-1")]+rows[1:],[dict(rows[0],auc="70.25")]+rows[1:]]:
        try:
            cells(bad,start)
        except ValueError:
            continue
        raise ValueError("bad control not caught")
    return result


def direct_check():
    # Optional dependency check against the exact function called by the training code.
    from run import ranking, torch
    examples=[torch.tensor(x,dtype=torch.float64) for n in (1,2,3)
              for x in product((0.,1.,2.),repeat=n)]
    for a,b in product(examples,repeat=2):
        exact=sum(2*int(x<y)+int(x==y) for x in a.tolist() for y in b.tolist())
        check(ranking(a,b)==exact, "pair count")
        check(ranking(a,b)+ranking(b,a)==2*len(a)*len(b), "direction")
    print("PASS",len(examples)**2,"enumerated artificial ranking cases")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--direct",action="store_true")
    args=ap.parse_args()
    if args.direct:
        direct_check()
    result=checks(False)+checks(True)
    path=ROOT/"rank-pairs.csv"
    if args.write:
        with path.open("xb") as f:
            f.write(encode(result))
    check(encode(result)==path.read_bytes(),"ranking summary")
    print("PASS",len(result),"rank and utility contrasts, 10 rejections")
