"""Reconstruct scores and matched gains over the calibration-only control."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev
from audit_rebuild import check, data, encode, ROOT, GRID, key

ARMS=("initial","central","pooled10","uniform10","adaptive10")
EXPECTED={(t,f,s,a) for t,f,s,_ in GRID for a in ARMS}
M=10/math.sqrt(6)


def verify(fits,events):
    rows={key(r):r for r in fits}
    check(set(rows)==EXPECTED and len(rows)==len(fits)==100, "coverage")
    done=defaultdict(set)
    for e in events:
        k,i=key(e),int(e["step"])
        check(k in rows and i not in done[k] and 1<=i<=4 and k[-1] in ARMS[2:], "identity")
        done[k].add(i)
        w=float(e["share"])
        check(.35<=w<=.65 and (w==.5 or (i>1 and k[-1]=="adaptive10")), "share")
        check(e["clients"]==rows[k]["clients"], "messages")
        sd=[float(e[j]) for j in ("sd_a","sd_b","sd_head")]
        for sigma,share in zip(sd,(w,1-w,.5)):
            check(sigma>0 and abs(sigma*sigma*share-6.25)<1e-11, "Gaussian scales")
        check(abs(float(e["rho"])-.03)<1e-12 and abs(sum(.125/s**2 for s in sd)-.03)<1e-12,"cost")
    for (t,f,s,a),r in rows.items():
        check(len(done[t,f,s,a])==(4 if a in ARMS[2:] else 0), "event coverage")
        check(int(r["steps"])==(0 if a=="initial" else 4), "steps")
        check(abs(float(r["multiplier"])-(M if a in ARMS[2:] else 0))<1e-12,"multiplier")
        check(int(r["clients"])==(0 if a=="initial" else 1 if a in ARMS[1:3] else 10),"clients")
        u,d,h=map(int,(r["upload"],r["reply"],r["encrypted_steps"]))
        err=float(r["max_error"])
        if a in ARMS[3:]:
            check(h==4 and u>d>0 and 9.5<u/d<10.5 and 0<=err<1e-5,"ciphertexts")
        else:
            check(h==u==d==err==0,"clear")
        train,cal,n=(int(r[k]) for k in ("fit","calibration","evaluation"))
        if t=="movie":
            check((train,cal,n)==(11000,2000,2519) and float(r["threshold"]) in
                  [i/100 for i in range(10,51,5)],"movie splits")
            tp,fp,fn=(int(r[k]) for k in ("tp","fp","fn"))
            check(min(tp,fp,fn)>=0 and 0<tp+fp+fn<=23*n,"counts")
            value=200*tp/(2*tp+fp+fn)
        else:
            check((train+cal+n,cal,n)==(7049,1410-int(f==4),1410-int(f==5)), "sound splits")
            check(0<=int(r["correct"])<=n, "hits")
            value=100*int(r["correct"])/n
        check(abs(value-float(r["primary"]))<1e-10 and 0<=float(r["macro"])<=100,"primary")
        check(0<=int(r["rank2"])<=2*train*n and
              abs(float(r["auc"])-50*int(r["rank2"])/(train*n))<1e-10,"loss ranks")
    return rows


def report(rows):
    output=[]
    for t in ("movie","sound"):
        for a in ARMS:
            units=defaultdict(list)
            scores=[]
            for (task,f,s,arm),r in sorted(rows.items()):
                if task!=t or arm!=a:
                    continue
                score=float(r["primary"])
                scores.append(score)
                units[s if t=="movie" else f].append(score-float(rows[t,f,s,"initial"]["primary"]))
            gains=[mean(group) for group in units.values()]
            check(len(gains)==5, "units")
            output.append(dict(task=t, arm=a, count=len(scores),primary=f"{mean(scores):.8f}",
                               gain=f"{mean(gains):.8f}", paired_sd=f"{stdev(gains):.8f}",
                               positive=sum(g>0 for g in gains),ties=gains.count(0),negative=sum(g<0 for g in gains),
                               **{f"gain{i}":f"{v:.8f}" for i,v in enumerate(gains,1)}))
    return encode(output)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--assemble",type=Path)
    args=ap.parse_args()
    folder=args.assemble or ROOT
    if args.assemble:
        for tag in ("events","fits"):
            rows=[r for t in ("movie","sound") for i in range(1,6)
                  for r in data(folder/f"{tag}-{t}-{i}.csv")]
            with (folder/f"start-{tag}.csv").open("xb") as file:
                file.write(encode(rows))
    fits,events=[data(folder/f"start-{tag}.csv") for tag in ("fits","events")]
    result=report(verify(fits,events))
    check(result==report(verify(fits[::-1],events[::-1])),"ordering")
    for fs,es in ((fits[:-1],events),(fits,events[:-1]),(fits,events+[events[0]]),
                  (fits,[dict(events[0],sd_head="1")]+events[1:]),
                  ([dict(fits[0],steps="4")]+fits[1:],events)):
        try:
            verify(fs,es)
        except ValueError:
            continue
        raise ValueError("negative check")
    dest=folder/"start-summary.csv"
    if args.assemble:
        with dest.open("xb") as file:
            file.write(result)
    check(result==dest.read_bytes(),"summary mismatch")
    print("PASS 100 calibration comparisons, 240 Gaussian steps, 5 rejections")
