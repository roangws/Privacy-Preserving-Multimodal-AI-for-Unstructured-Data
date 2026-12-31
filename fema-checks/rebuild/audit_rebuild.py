"""No data or model needed. Reconcile every reported bound and paired estimate."""
import argparse
import csv
from collections import defaultdict
import io
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ARMS = "central clipped pooled10 clear10 uniform10 fixed10 adaptive10 uniform4 adaptive4".split()
GRID = {("movie",1,s,a) for s,a in itertools.product(range(92001,92006),ARMS)}
GRID.update(("sound",f,s,a) for f,s,a in itertools.product(range(1,6),range(93001,93004),ARMS))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def data(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def encode(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def key(r):
    return r["task"], int(r["fold"]), int(r["seed"]), r["arm"]


def multiplier(a):
    return 4 if a.endswith("4") else 10 if a.endswith("10") else 0


def epsilon(m):
    rho = 12 / m**2
    return rho + 2 * math.sqrt(rho * math.log(1e6))


def verify(fits, events):
    rows = {key(r):r for r in fits}
    check(len(rows) == len(fits) and set(rows) == GRID, "fit coverage")
    seen = defaultdict(set)
    costs = defaultdict(float)
    for r in events:
        k, step = key(r), int(r["step"])
        arm = k[-1]
        m = multiplier(arm)
        check(k in rows and m and 1 <= step <= 24 and step not in seen[k], "event identity")
        check(r["clients"] == rows[k]["clients"], "message count")
        seen[k].add(step)
        w = float(r["share"])
        if arm == "fixed10":
            check(w == .6, "fixed")
        elif arm in ("uniform4","uniform10","pooled10") or step == 1:
            check(w == .5, "initial or uniform")
        check(.35 <= w <= .65, "allocation")
        scales = [float(r[x]) for x in ("sd_a","sd_b","sd_head")]
        for sd, share in zip(scales, (w, 1-w, .5)):
            check(sd > 0 and abs(sd**2*share - .375*m*m) < 1e-10, "scale")
        cost = sum(.125/(s*s) for s in scales)
        check(abs(cost - float(r["rho"])) < 1e-12, "ledger")
        costs[k] += cost
    for k,r in rows.items():
        task,f,_,a = k
        m = multiplier(a)
        check(int(r["multiplier"]) == m and int(r["steps"]) == 24, "schedule")
        check(int(r["clients"]) == (1 if a in ("central","pooled10") else 10), "clients")
        check(len(seen[k]) == (24 if m else 0), "missing release")
        if m:
            check(abs(costs[k] - 12/m**2) < 1e-12, "composition")
        fit,cal,n = (int(r[v]) for v in ("fit","calibration","evaluation"))
        if task == "movie":
            check((fit,cal,n)==(11000,2000,2519) and float(r["threshold"]) in
                  [j/100 for j in range(10,51,5)], "movie split")
            tp,fp,fn = [int(r[v]) for v in ("tp","fp","fn")]
            check(min(tp,fp,fn)>=0 and 0<tp+fp+fn<=n*23 and r["correct"]=="", "movie counts")
            score = 200*tp/(2*tp+fp+fn)
        else:
            check((fit+cal+n,cal,n)==(7049,1410-int(f==4),1410-int(f==5)), "sound split")
            check(0<=int(r["correct"])<=n and all(r[x]=="" for x in ("tp","fp","fn","threshold")),
                  "sound counts")
            score = 100*int(r["correct"])/n
        check(0 <= float(r["macro"]) <= 100 and abs(score-float(r["primary"])) < 1e-9, "score")
        wins = int(r["rank2"])
        check(0<=wins<=2*fit*n and abs(50*wins/(fit*n)-float(r["auc"]))<1e-9, "ranks")
        sent,reply,steps = [int(r[v]) for v in ("upload","reply","encrypted_steps")]
        err=float(r["max_error"])
        if a in ARMS[4:]:
            check(steps==24 and sent>reply>0 and 9.5<sent/reply<10.5 and 0<=err<1e-5, "ciphertexts")
        else:
            check(sent==reply==steps==err==0, "clear")
    return rows


def report(rows):
    results = []
    for task in ("movie","sound"):
        for a in ARMS:
            m = multiplier(a)
            paired = "adaptive4" if m==4 else "adaptive10"
            pairs = [(r,rows[t,f,s,paired]) for (t,f,s,b),r in sorted(rows.items()) if t==task and b==a]
            units = defaultdict(list)
            for r,p in pairs:
                units[r["seed" if task=="movie" else "fold"]].append(float(p["primary"])-float(r["primary"]))
            diffs = [mean(group) for group in units.values()]
            check(len(diffs)==5, "paired units")
            def average(k):
                return f"{mean(float(r[k]) for r,p in pairs):.8f}"
            results.append(dict(task=task,arm=a,fits=len(pairs),rho=f"{12/m**2:.6f}" if m else "",
                                epsilon=f"{epsilon(m):.8f}" if m else "",delta="0.000001" if m else "",
                                primary=average("primary"),macro=average("macro"),membership_auc=average("auc"),
                                adaptive_reference=paired,adaptive_minus_arm=f"{mean(diffs):.8f}",
                                paired_sd=f"{stdev(diffs):.8f}",positive=sum(x>0 for x in diffs),
                                ties=diffs.count(0),negative=sum(x<0 for x in diffs),
                                **{f"diff{i}":f"{v:.8f}" for i,v in enumerate(diffs,1)}))
    return encode(results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assemble", type=Path)
    args=p.parse_args()
    folder=args.assemble or ROOT
    if args.assemble:
        for kind in ("fits","events"):
            rows=[r for task in ("movie","sound") for i in range(1,6)
                  for r in data(folder/f"{kind}-{task}-{i}.csv")]
            with (folder/f"{kind}.csv").open("xb") as file:
                file.write(encode(rows))
    fits,events=[data(folder/f"{p}.csv") for p in ("fits","events")]
    result=report(verify(fits,events))
    check(result==report(verify(fits[::-1],events[::-1])), "row order")
    bad=[(fits[:-1],events), (fits+[fits[0]],events), (fits,events[1:]), (fits,events+[events[0]])]
    for field,v in (("rho","nan"),("sd_head","0"),("sd_a","-1"),("sd_b","1"),("step","0"),
                    ("share","0.6"),("clients","99"),("seed","-1")):
        bad.append((fits,[dict(events[0],**{field:v})]+events[1:]))
    for field,v in (("macro","inf"),("primary","-2"),("evaluation","1"),("rank2","-1"),
                    ("encrypted_steps","1"),("fit","2"),("multiplier","4"),("auc","nan")):
        bad.append(([dict(fits[0],**{field:v})]+fits[1:],events))
    for fs,es in bad:
        try:
            verify(fs,es)
        except ValueError:
            continue
        raise ValueError("negative control passed")
    if args.assemble:
        with (folder/"summary.csv").open("xb") as file:
            file.write(result)
    check(result==(folder/"summary.csv").read_bytes(),"mismatched summary")
    print(f"PASS {len(fits)} fits, {len(events)} Gaussian steps, {len(bad)} rejections")


if __name__=="__main__":
    main()
