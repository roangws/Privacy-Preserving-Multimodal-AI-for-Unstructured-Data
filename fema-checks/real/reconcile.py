"""Audit compact studies from saved counts alone, with no training imports."""
import csv
from fractions import Fraction as Q
import io
import itertools
import math
from pathlib import Path
import statistics as stats
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = "centralized adaptive_clear adaptive uniform fixed"
INITIAL = BASE+" uneven_weighted uneven_equal"
REPLAY = BASE+" split clipped"
GRIDS = {
    "small": (600,5,8911,2,INITIAL),
    "large": (2000,5,9011,5,INITIAL+" label_sorted"),
    "replay": (2000,5,9011,5,REPLAY),
    "fresh": (2519,1,21001,20,REPLAY+" tight_clean tight reverse half double plot_only poster_only"),
}
CLEAR = set("centralized split clipped adaptive_clear tight_clean".split())
REFS = ("centralized","uniform","fixed","adaptive_clear")
HEADER = ("study fits encrypted_fits recorded_encrypted_steps inferred_encrypted_steps "
          "adaptive_micro centralized_micro retention_pct gap_sd_unit gap_sd "
          "minus_centralized minus_uniform minus_fixed minus_adaptive_clear "
          "disagreements decisions median_paired_time_ratio ratio_of_median_times "
          "median_fit_mean_upload_bytes median_fit_mean_reply_bytes").split()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    with (ROOT/(name+".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(r):
    return (int(r.get("fold",1)), int(r["seed"]), r["arm"])


def counts(r,n,width):
    t,p,m = map(int,(r["tp"],r["fp"],r["fn"]))
    check(min(t,p,m)>=0 and t+p+m<=n*width, "confusion counts")
    return t,p,m


def f1(t,p,m):
    return Q(200*t,max(1,2*t+p+m))


def agree(actual, saved, places):
    check(abs(float(actual)-float(saved))<=0.5*10**(-places)+1e-12, "disagreement with "+str(saved))


def paired_decisions(x,y,n):
    # On the positive entries and the negative entries separately, two sets
    # of predicted positives cannot disagree less than their size difference.
    d = int(x["differing_decisions"])
    hits, negatives = int(x["tp"])+int(x["fn"]),n*23-int(x["tp"])-int(x["fn"])
    low,high = 0,0
    for field,available in [("tp",hits),("fp",negatives)]:
        a,b = int(x[field]), int(y[field])
        low += abs(a-b)
        high += min(a+b,2*available-a-b)
    check(low<=d<=high and (d-low)%2==0, "decision bounds")
    check(abs(int(x["exact"])-int(y["exact"]))<=d, "exact match change")
    if d==0:
        check(x["macro"]==y["macro"], "macro changed without changed decisions")
    return d


def groups(name,rows,genres,prior):
    n,folds,seed0,num,arms = GRIDS[name]
    fs = range(1,folds+1)
    seeds = range(seed0,seed0+num)
    plan = set(itertools.product(fs,seeds,arms.split()))
    by = {key(r):r for r in rows}
    check(set(by)==plan and len(by)==len(rows),"grid")
    per_label = {}
    if name=="replay":
        support = {}
        for r in genres:
            j = int(r["column"])
            k = key(r)
            t,p,m = counts(r,n,1)
            check(support.setdefault((k[0],j),t+m)==t+m, "column support")
            per_label[k,j] = t,p,m
        check(len(genres)==len(per_label)==len(plan)*23 and
              set(per_label)==set(itertools.product(plan,range(1,24))), "genre grid")

    values = {}
    enc = recorded = implied = 0
    for k,r in by.items():
        f,s,a = k
        check(Q(r["threshold"]) in {Q(j,20) for j in range(2,11)}, "threshold")
        check(0<=Q(r["macro"])<=100, "macro range")
        encrypted = a not in CLEAR
        enc += int(encrypted)
        check(0<=float(r["sum_error"])<1e-5 and (encrypted or float(r["sum_error"])==0), "sum error")
        if name=="replay":
            cols = [per_label[k,j] for j in range(1,24)]
            t,p,m = map(sum,zip(*cols))
            agree(stats.mean(f1(*c) for c in cols),r["macro"],10)
            implied += 24*encrypted
        else:
            check(int(r["n"])==n, "evaluation size")
            t,p,m = counts(r,n,23)
            wrong = n-int(r["exact"])
            check(0<=wrong<=n and wrong<=p+m<=23*wrong,"exact and entry counts")
            steps = int(r["encrypted_steps"])
            check(steps==24*encrypted,"step count")
            recorded += steps
            if name in ("small","large"):
                check(r["study"]==name and int(r["steps"])==24 and Q(r["seconds"])>0,"timing")
                u,d = int(r["upload_bytes"]),int(r["reply_bytes"])
                check(u>d>0 if encrypted else u==d==0,"traffic")
        split = ("large" if name=="replay" else name, f)
        check(prior.setdefault(split,t+m)==t+m,"support across fits")
        values[k] = f1(t,p,m)
        agree(values[k],r["micro"],10)

    def avg(a,f):
        return stats.mean(values[f,s,a] for s in seeds)

    def diff(a,b):
        return [avg(a,f)-avg(b,f) for f in fs]

    def overall(a):
        return stats.mean(avg(a,f) for f in fs)

    if name in ("small","large"):
        table = {(r["condition"],r["metric"]):r for r in read(name+"-summary")}
        for a in arms.split():
            row = table[a,"micro"]
            agree(overall(a),row["mean"],6)
            for f in fs:
                agree(avg(a,f),row["fold"+str(f)],6)
        for b in REFS:
            row = table["adaptive_minus_"+b,"micro_gap"]
            series = diff("adaptive",b)
            agree(stats.mean(series),row["mean"],6)
            agree(stats.stdev(series),row["fold_sd"],6)
    elif name=="replay":
        for r in read("contrasts"):
            agree(stats.mean(diff(r["left"],r["right"])),r["micro_gap"],8)
    else:
        for r in read("fresh-summary"):
            a = r["arm"]
            agree(overall(a),r["micro"],7)
            for b in ("centralized","adaptive"):
                agree(overall(a)-overall(b),r["gap_to_"+b],7)
            paired = [values[1,s,a]-values[1,s,"adaptive"] for s in seeds]
            agree(stats.stdev(paired),r["sd_gap_to_adaptive"],7)
            check(sum(v>0 for v in paired)==int(r["wins_vs_adaptive"]), "wins")

    gap = diff("adaptive","centralized")
    if name=="fresh":
        gap = [values[1,s,"adaptive"]-values[1,s,"centralized"] for s in seeds]
    adaptive,central = overall("adaptive"),overall("centralized")
    def show(x):
        return f"{float(x):.9f}"
    result = [name,len(rows),enc,recorded,implied,show(adaptive),show(central),
              show(100*adaptive/central),"seed" if name=="fresh" else "fold",
              show(stats.stdev(gap)),*[show(adaptive-overall(b)) for b in REFS]]
    pairs = [(by[f,s,"adaptive"],by[f,s,"adaptive_clear"]) for f in fs for s in seeds]
    if name=="replay":
        result += ["",""]
    else:
        result += [sum(paired_decisions(x,y,n) for x,y in pairs),len(pairs)*23*n]
    if name in ("small","large"):
        x = [Q(a["seconds"]) for a,b in pairs]
        y = [Q(b["seconds"]) for a,b in pairs]
        ratios = [a/b for a,b in zip(x,y,strict=True)]
        costs = [stats.median(ratios),stats.median(x)/stats.median(y)]
        for field in ["upload_bytes","reply_bytes"]:
            costs.append(stats.median(Q(int(a[field]),24) for a,b in pairs))
        result.extend(map(show,costs))
    else:
        result.extend([""]*4)
    return result


def controls():
    good = read("small")
    bad = [good[:-1],good+[good[0]]]
    for field,value in [("exact","600"),("tp","-1"),("fp","20000"),("micro","0"),
                        ("threshold","0.99"),("encrypted_steps","24"),("seconds","0"),
                        ("upload_bytes","1"),("n","601"),("arm","unknown")]:
        bad.append([dict(good[0],**{field:value})]+good[1:])
    for field,value in [("differing_decisions","1"),("reply_bytes","0")]:
        altered = [dict(r) for r in good]
        next(r for r in altered if r["arm"]=="adaptive")[field] = value
        bad.append(altered)
    for rows in bad:
        try:
            groups("small",rows,[],{})
        except ValueError:
            continue
        raise ValueError("accepted corrupted fixture")
    return len(bad)


def main(export):
    start = time.monotonic()
    support = {}
    records = [groups(n,read(n),read("genres") if n=="replay" else [],support) for n in GRIDS]
    rejected = controls()
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(records)
    path = ROOT/"reconciliation.csv"
    check(time.monotonic()-start<30,"deadline")
    if export:
        with path.open("x") as f:
            f.write(buf.getvalue())
    check(buf.getvalue()==path.read_text(),"archived reconciliation")
    print("PASS independent reconciliation",sum(r[1] for r in records),"fits,",
          sum(r[3] for r in records),"recorded steps,",sum(r[4] for r in records),
          "inferred steps,",rejected,"rejections")


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--export"]),"arguments")
    main(bool(sys.argv[1:]))
