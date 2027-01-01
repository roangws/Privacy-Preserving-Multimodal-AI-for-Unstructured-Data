"""Verify and summarize the fixed six exploratory FEMA comparisons, offline."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev

ARMS = "equal adaptive placebo reverse early late quarter initial head encoders all".split()
SPLITS = {"movie": [[11000,2000,2519]], "sound": [[4229,1410,1410]]*3+
          [[4230,1409,1410], [4230,1410,1409]]}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def same(a, b):
    check(abs(a-b)<1e-9, f"{a} != {b}")


def score(rec, n, movie, full):
    keys = {"tp","fp","fn","value"} if movie else {"correct","value"}
    if "loss" in rec:
        keys.update(["loss","distinct"])
        check(1 <= rec["distinct"] <= n and 0 <= rec["loss"] < 1e6, "diagnostics")
    check(set(rec)==keys,"score fields")
    if movie:
        tp,fp,fn = rec["tp"],rec["fp"],rec["fn"]
        check(min(tp,fp,fn)>=0 and tp+fp+fn<=23*n and
              all(isinstance(z,int) for z in (tp,fp,fn)),"movie counts")
        check(not full or tp+fn==6277,"movie targets")
        value = 200*tp/max(1,2*tp+fp+fn)
    else:
        check(isinstance(rec["correct"],int) and 0<=rec["correct"]<=n,"sound counts")
        value = 100*rec["correct"]/n
    same(rec["value"],value)
    return value


def audit(row):
    check(set(row)==set("task fold seed sizes eligible constant results".split()),"unit keys")
    task,fold = row["task"],row["fold"]
    movie = task=="movie"
    check(row["sizes"]==SPLITS[task][fold-1],"split sizes")
    n = row["sizes"][2]
    m = row["eligible"]
    check(isinstance(m,int) and 1<m<=n and (movie or m==n),"matched coverage")
    check(set(row["results"])==set(ARMS),"conditions")
    out = {"constant":score(row["constant"],n,movie,True)}
    widths = [1568,1568,759 if movie else 7359]
    for arm in ARMS:
        rec = row["results"][arm]
        check(set(rec)==set("threshold seconds events full paired swap".split()),"fields")
        check(0<rec["seconds"]<420,"elapsed")
        check(rec["threshold"] in ([j/100 for j in range(10,51,5)] if movie else [None]),"threshold")
        out[arm] = score(rec["full"],n,movie,True)
        out[arm+".distinct"] = rec["full"]["distinct"]
        for tag in ("paired","swap"):
            out[arm+"."+tag] = score(rec[tag],m,movie,False)
            out[arm+"."+tag+"_loss"] = rec[tag]["loss"]
        if movie:
            count = lambda r: r["tp"]+r["fn"]
            check(count(rec["paired"])==count(rec["swap"])<=6277,"matched targets")
        if m==n:
            same(out[arm],out[arm+".paired"])
            same(rec["full"]["loss"],rec["paired"]["loss"])
        length = 0 if arm=="initial" else 4 if arm in ("head","encoders","all") else 24
        check(len(rec["events"])==length,"steps")
        total = payload = coords = peak = 0
        for j, (step, w, cost, sd, sizes, up, down, error) in enumerate(rec["events"]):
            check(step==j+1 and .35<=w<=.65,"step and share")
            if j==0 or arm not in ("adaptive","reverse","placebo"):
                same(w,.5)
            if arm in ("early","late"):
                target = (.09 if ((arm=="early")==(j<12)) else .03)/12
            else:
                target = .12/length
            same(cost,target)
            if arm=="quarter":
                expected = [z//4+int(j%4<z%4) for z in widths]
            elif arm=="head":
                expected = widths[2:]
            elif arm=="encoders":
                expected = widths[:2]
            else:
                expected = widths
            check(sizes==expected and len(sd)==len(sizes),"message dimensions")
            fractions = [w/1.5,(1-w)/1.5,1/3] if len(sd)==3 else [1/len(sd)]*len(sd)
            for scale, prob in zip(sd,fractions):
                check(scale>0,"positive scale")
                same(.125/scale**2,prob*target)
            total += sum(.125/s**2 for s in sd)
            check(0<=error<1e-5 and up>down>0,"encrypted sum")
            peak = max(peak,error)
            payload += up+down
            coords += sum(sizes)
        same(total,.12 if length else 0)
        out[arm+".error"] = peak
        out[arm+".bytes"] = payload
        out[arm+".coords"] = coords
    check(out["quarter.coords"]*4==out["equal.coords"],"coordinate reduction")
    return out


def contrasts():
    yield from [("adaptive","equal"),("adaptive","placebo"),("adaptive","constant"),
                ("placebo","constant"),("adaptive","reverse"),("reverse","equal"),
                ("early","equal"),("late","equal"),("early","late"),("quarter","equal"),
                ("quarter.bytes","equal.bytes"),("quarter.coords","equal.coords"),
                ("head","initial"),("encoders","initial"),("all","initial"),
                ("head","all"),("encoders","all")]
    for arm in ARMS:
        yield arm+".paired",arm+".swap"
        yield arm+".swap_loss",arm+".paired_loss"


def summarize(rows):
    expected = {(t,f,s) for t,first in [("movie",103001),("sound",104001)]
                for f in range(1,len(SPLITS[t])+1) for s in range(first,first+10)}
    values, constant, coverage = {}, {}, {}
    for row in rows:
        key = row["task"],row["fold"],row["seed"]
        check(key in expected and key not in values, "unit identity")
        values[key] = audit(row)
        check(coverage.setdefault(key[:2],row["eligible"])==row["eligible"],"coverage")
        same(constant.setdefault(key[:2],values[key]["constant"]),values[key]["constant"])
    check(set(values)==expected,"missing unit")
    table = io.StringIO()
    writer = csv.writer(table,lineterminator="\n")
    writer.writerow("task left right starts left_mean right_mean diff low95 high95 positive tied negative omit_rotation_min omit_rotation_max".split())
    for t in SPLITS:
        folds = list(range(1,len(SPLITS[t])+1))
        seeds = sorted({k[2] for k in values if k[0]==t})
        for a,b in contrasts():
            def series(tag):
                return [mean(values[t,f,s][tag] for f in folds) for s in seeds]
            x,y = series(a),series(b)
            d = [u-v for u,v in zip(x,y)]
            half = 2.262157163*stdev(d)/math.sqrt(10)
            pos,neg = sum(v>1e-10 for v in d),sum(v< -1e-10 for v in d)
            omitted = [mean(values[t,f,s][a]-values[t,f,s][b] for s in seeds for f in folds if f!=i)
                       for i in folds] if t=="sound" else []
            lo,hi = (round(min(omitted),9),round(max(omitted),9)) if omitted else ("","")
            writer.writerow([t,a,b,len(seeds),*[round(z,9) for z in (mean(x),mean(y),mean(d),mean(d)-half,mean(d)+half)],
                             pos,len(d)-pos-neg,neg,lo,hi])
        print(t,"eligible by rotation",[coverage[t,f] for f in folds],
              "mean distinct per adaptive fit",mean(v["adaptive.distinct"] for k,v in values.items() if k[0]==t))
    print("Verified",len(rows),"units,",sum(len(r["events"]) for row in rows for r in row["results"].values()),
          "encrypted steps. Maximum discrepancy",max(v[a+".error"] for v in values.values() for a in ARMS))
    return table.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--from-runs",type=Path)
    args = parser.parse_args()
    archive = args.folder/"records.jsonl.gz"
    summary = args.folder/"contrasts.csv"
    if args.from_runs:
        records = [json.loads(p.read_text()) for p in sorted(args.from_runs.glob("*.json"))]
        report = summarize(records)
        raw = "".join(json.dumps(x,allow_nan=False,separators=(",",":"))+"\n" for x in records).encode()
        args.folder.mkdir(exist_ok=True,parents=True)
        if archive.exists():
            check(gzip.decompress(archive.read_bytes())==raw,"previously released records differ")
        else:
            archive.write_bytes(gzip.compress(raw,mtime=0))
        summary.write_text(report)
    with gzip.open(archive,"rt") as f:
        check(summarize([json.loads(line) for line in f])==summary.read_text(),"contrast mismatch")


if __name__=="__main__":
    main()
