"""Reconcile measured encrypted bytes and distinguish an unframed dense reference."""
import argparse
from collections import defaultdict
from fractions import Fraction as Q
from statistics import median

from audit_rebuild import ROOT, check, data, encode, key, verify
from audit_start import verify as verify_start

COMMON = ("uniform10","adaptive10")
PRIMARY = COMMON + ("fixed10","uniform4","adaptive4")
MB = 10**6


def fmt(x):
    return f"{float(x):.8f}"


def totals(first,second):
    primary=verify(first,data(ROOT/"events.csv"))
    follow=verify_start(second,data(ROOT/"start-events.csv"))
    pairs=defaultdict(list)
    groups=defaultdict(list)
    for tag,grid,arms,steps in (("primary",primary,PRIMARY,24),("follow",follow,COMMON,4)):
        for k,r in grid.items():
            task,fold,seed,a=k
            sent,reply=int(r["upload"]),int(r["reply"])
            if a not in arms:
                check(int(r["encrypted_steps"])==sent==reply==0,"unexpected payload")
                continue
            check(int(r["encrypted_steps"])==steps and int(r["clients"])==10, "traffic schedule")
            dim = 2*(48+1)*32 + (32+1)*(23 if task=="movie" else 223)
            blocks = (dim+4095)//4096
            packets = steps*blocks
            check(300000 < Q(sent,10*packets) < 360000 and
                  300000 < Q(reply,packets) < 360000, "mean serialized block size")
            groups[tag,task,a,steps,dim,blocks].append((sent,reply))
            if tag=="follow":
                ref=primary[k]
                check(all(ref[c]==r[c] for c in ("fit","calibration","evaluation")), "paired splits")
                pairs[task,a].append(Q(int(ref["upload"])+int(ref["reply"]),sent+reply))
    output=[]
    for (tag,task,a,t,d,b),group in sorted(groups.items()):
        n=len(group)
        check(n==(5 if task=="movie" else 15),"unexpected group count")
        u=median([x for x,y in group])
        v=median([y for x,y in group])
        both=median([x+y for x,y in group])
        ratios=pairs.get((task,a),[]) if tag=="follow" else []
        check(len(ratios)==(n if tag=="follow" else 0),"paired coverage")
        dense=11*8*d
        output.append(dict(study=tag,task=task,arm=a,fits=n,steps_per_fit=t,
                           coordinates=d,blocks_per_client=b,upload_blocks=n*t*b*10,reply_blocks=n*t*b,
                           upload_bytes=sum(x for x,y in group),reply_bytes=sum(y for x,y in group),
                           median_upload_MB_per_step=fmt(Q(u,t*MB)),median_reply_MB_per_step=fmt(Q(v,t*MB)),
                           median_combined_MB_per_fit=fmt(Q(both,MB)),dense_reference_bytes_per_step=dense,
                           median_expansion=fmt(Q(both,dense*t)),
                           paired_ratio_min=fmt(min(ratios)) if ratios else "",
                           paired_ratio_max=fmt(max(ratios)) if ratios else ""))
    check(len(output)==14 and sum(r["fits"] for r in output)==140, "coverage")
    check(sum(r["fits"]*r["steps_per_fit"] for r in output)==2560,"step count")
    check(sum(r["upload_blocks"]+r["reply_blocks"] for r in output)==70400,"block count")
    for side in ("upload","reply"):
        check(sum(int(r[side]) for r in first+second)==sum(r[side+"_bytes"] for r in output),
              "direction totals")
    return encode(output)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    x,y=data(ROOT/"fits.csv"),data(ROOT/"start-fits.csv")
    result=totals(x,y)
    check(result==totals(x[::-1],y[::-1]),"order")
    p=next(r for r in y if r["task"]=="sound" and r["arm"]=="adaptive10")
    invalid=[y[:-1],y+[p]]
    invalid.extend([[dict(r,**changes) if key(r)==key(p) else r for r in y] for changes in
                    (dict(reply=p["upload"],upload=p["reply"]),dict(encrypted_steps="3"),
                     dict(upload=str(int(p["upload"])//3),reply=str(int(p["reply"])//3)),
                     dict(fit="1"),dict(clients="9"))])
    for case in invalid:
        try:
            totals(x,case)
        except ValueError:
            continue
        raise ValueError("undetected bad counter")
    path=ROOT/"payload.csv"
    if args.write:
        with path.open("xb") as f:
            f.write(result)
    check(path.read_bytes()==result,"payload summary")
    print("PASS 140 encrypted fits, 2560 steps, 40 schedule pairs, 7 rejections")
