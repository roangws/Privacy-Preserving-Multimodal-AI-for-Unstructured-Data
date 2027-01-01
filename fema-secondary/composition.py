"""Replay conditional Gaussian training costs from archived scales. No raw inputs."""
from collections import defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STANDARD = (.25, .25, .25)
MAIN = ("pooled10", "clear10", "uniform10", "fixed10", "adaptive10", "uniform4", "adaptive4")
WARM = ("pooled10", "uniform10", "adaptive10")
EXTRA = ("uniform6", "adaptive6", "uniform8", "adaptive8", "split10")
DIAG = ("matched", "joint", "adaptive10")
STRESS = ("equal", "adaptive", "smooth", "pooled", "warm_equal", "warm_adaptive")
SECOND = ("equal", "adaptive", "reverse", "early", "late", "quarter", "head", "encoders", "all")
EMOTION = ("clear10", "uniform10", "adaptive10", "audio_only", "video_only")


def ensure(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y):
    ensure(math.isfinite(x) and abs(x-y) < 1e-10, (x,y))


def cost(radii, scales):
    ensure(len(scales) == len(radii) > 0 and min(scales) > 0, "scales")
    return math.fsum(2*(c/s)**2 for c,s in zip(radii, scales))


def events(root):
    # Each row is one joint step. The replacement affects one fixed slot.
    for group, path in [
        ("base", "fema-checks/rebuild/events.csv"),
        ("warm", "fema-checks/rebuild/start-events.csv"),
        ("extension", "fema-followup/extension/ledger.csv"),
        ("matched", "fema-comparison/steps.csv"),
        ("diagnostic", "fema-comparison/repeat-steps.csv"),
    ]:
        with (root/path).open() as file:
            for r in csv.DictReader(file):
                arm = r["arm"]
                radii = STANDARD
                if group in ("matched", "diagnostic"):
                    if arm.startswith("split"):
                        ensure(not r["rho"], "unmatched split procedure")
                        continue
                    if arm in ("joint", "matched"):
                        radii = (float(r["clip"]),)
                        close(radii[0], .25*math.sqrt(3))
                        sd = [float(r["sd"])]
                    else:
                        sd = [float(r[x]) for x in ("sa","sb","sh")]
                else:
                    sd = [float(r["sd_"+block]) for block in ("a","b","head")]
                    if group=="extension":
                        radii = tuple(float(r["clip_"+block]) for block in ("a","b","head"))
                        close(sum(c*c for c in radii),3*.25**2)
                        arm += r["m"]
                    else:
                        ensure(int(r["clients"])==(1 if arm=="pooled10" else 10), "source count")
                rho = cost(radii,sd)
                close(rho,float(r["rho"]))
                yield (r["task"],int(r["fold"]),group,int(r["seed"]),arm), int(r["step"]), rho
    for f in range(5):
        rows = json.loads((root/f"fema-checks/crema/out/fold-{f}.json").read_text())
        for r in rows:
            ensure(r["fold"]==f,"emotion rotation")
            if r["arm"] in ("central","clipped"):
                ensure(not r["events"],"unperturbed control")
                continue
            for j, clients, _, a, b, h, stored in r["events"]:
                ensure(clients==10,"emotion clients")
                rho = cost(STANDARD,[a,b,h])
                close(rho,stored)
                yield ("emotion",f+1,"emotion",r["seed"],r["arm"]), j, rho
    files = [("stress",root/f"fema-stress/results/block-{i}.jsonl.gz") for i in range(1,7)]
    files.append(("secondary",root/"fema-secondary/results/records.jsonl.gz"))
    for group,path in files:
        with gzip.open(path,"rt") as file:
            for line in file:
                row = json.loads(line)
                for arm, rec in row["results"].items():
                    if arm=="initial":
                        ensure(not rec["events"],"calibration")
                        continue
                    if group=="stress" and arm in ("skew_equal","skew_adaptive","omit_equal","omit_adaptive"):
                        continue  # label-dependent client reassignment
                    if group=="secondary" and arm=="placebo":
                        continue  # zero fitting gradients by construction
                    for event in rec["events"]:
                        if group=="stress":
                            j, clients, _, a, b, h, stored = event
                            ensure(clients==(1 if arm=="pooled" else 10),"stress clients")
                            rho = cost(STANDARD,[a,b,h])
                        else:
                            j, _, stored, sd, widths, *_ = event
                            width = {"head":1,"encoders":2}.get(arm,3)
                            ensure(len(widths)==width,"active blocks")
                            rho = cost([.25]*width,sd)
                        close(rho,stored)
                        yield (row["task"],row["fold"],group,row["seed"],arm), j, rho


def planned():
    for task in ("movie","sound","emotion"):
        for fold in range(1,2 if task=="movie" else 6):
            if task=="emotion":
                grid = [("emotion",94121,3,EMOTION)]
            else:
                first,count = (92001,5) if task=="movie" else (93001,3)
                grid = [("base",first,count,MAIN),("warm",first,count,WARM),
                        ("extension",first,count,EXTRA),("matched",first,count,("matched",)),
                        ("diagnostic",first+100,10 if task=="movie" else 3,DIAG),
                        ("stress",101001 if task=="movie" else 102001,60,STRESS),
                        ("secondary",103001 if task=="movie" else 104001,10,SECOND)]
            for group,start,n,arms in grid:
                for seed in range(start,start+n):
                    for arm in arms:
                        four = group=="warm" or arm.startswith("warm_") or arm in ("head","encoders","all")
                        yield (task,fold,group,seed,arm),4 if four else 24


def report(root):
    seen = defaultdict(dict)
    for key,j,rho in events(root):
        ensure(j not in seen[key],("duplicate step",key,j))
        seen[key][j] = rho
    plan = dict(planned())
    ensure(set(plan)==set(seen),"missing or unexpected training arm")
    batches = defaultdict(list)
    for key,length in plan.items():
        task,fold,group,seed,arm = key
        ensure(set(seen[key])==set(range(1,length+1)),("incomplete",key))
        total = math.fsum(seen[key].values())
        expected = {"uniform4":.75,"adaptive4":.75,"uniform6":1/3,"adaptive6":1/3,
                    "uniform8":.1875,"adaptive8":.1875}.get(arm,.12)
        close(total,expected)
        batches[task,fold].append((arm,length,total))
    out = io.StringIO()
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow("task rotation included_fits included_steps client_or_shared_rho pooled_rho combined_nominal_rho".split())
    for (task,fold),fits in batches.items():
        pooled = math.fsum(v for arm,_,v in fits if arm.startswith("pooled"))
        other = math.fsum(v for arm,_,v in fits if not arm.startswith("pooled"))
        if task=="emotion":
            close(pooled,0)
            close(other,5*3*.12)
        else:
            starts,diagnostics = (5,10) if task=="movie" else (3,3)
            main = 5*.12+2*.75+2*(12/36)+2*(12/64)+2*.12+3*.12
            repeats = (3*diagnostics+6*60+9*10)*.12
            close(pooled,(2*starts+60)*.12)
            close(other+pooled,starts*main+repeats)
        writer.writerow([task,fold,len(fits),sum(s for _,s,_ in fits),
                         *(f"{v:.9f}" for v in (other,pooled,other+pooled))])
    return out.getvalue()


if __name__=="__main__":
    text = report(ROOT)
    if sys.argv[1:]==["--print"]:
        print(text,end="")
    else:
        ensure(not sys.argv[1:], "usage: python3 composition.py [--print]")
        ensure(text==Path(__file__).with_name("composition.csv").read_text(),"totals differ")
        print("PASS conditional composition for one movie split, five sound and five emotion rotations")
