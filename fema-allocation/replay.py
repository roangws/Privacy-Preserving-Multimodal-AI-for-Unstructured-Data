"""Check and summarize complete aggregate FEMA jobs. No training or access to source features."""
import argparse, csv, gzip, io, json, math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from design import jobs, CASES, RULES, key

HERE = Path(__file__).resolve().parent
SIZES = {"movie": [[11000,2000,2519]],"sound": [[4229,1410,1410]]*3+[[4230,1409,1410],[4230,1410,1409]]}
T95 = 2.093024054408263


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def near(x,y):
    check(math.isfinite(x) and abs(x-y)<1e-10, "numeric mismatch")


def score(s,n,movie):
    fields = {"tp","fp","fn"} if movie else {"correct"}
    check(set(s)==fields|{"distinct","value"} and 1<=s["distinct"]<=n,"score fields")
    check(all(type(s[k]) is int and s[k]>=0 for k in fields|{"distinct"}),"counts")
    if movie:
        a,b,c = (s[k] for k in ("tp","fp","fn"))
        check(a+c==6277 and a+b+c<=23*n,"movie totals")
        value = 200*a/(2*a+b+c)
    else:
        check(s["correct"]<=n and s["distinct"]<=223,"sound totals")
        value = 100*s["correct"]/n
    near(s["value"],value)
    return value


def audit_steps(rec,spec,n,seed,fold):
    m,mask,rule = spec
    events = rec["events"]
    check(len(events)==24 and rec["seconds"]>0 and math.isfinite(rec["seconds"]),"fit")
    check(all(type(rec[k]) is int and rec[k]>0 for k in ("upload","reply")),"payload")
    w = {"fixed40":.4,"fixed60":.6}.get(rule,.5)
    coins = np.random.default_rng(10*seed+fold).integers(2,size=24)
    for i,event in enumerate(events):
        check(len(event)==8 and all(math.isfinite(x) for x in event),"event format")
        share,sa,sb,sh,rho,ea,eb,err = event
        check(.049999<=share<=.950001 and ea>=0 and eb>=0 and 0<=err<1e-5,"event range")
        near(share,w)
        for scale,weight in zip((sa,sb,sh),(share,1-share,.5),strict=True):
            check(scale>0,"scale")
            near(scale**2*weight,.375*m*m)
        near(rho,sum(.125/s**2 for s in (sa,sb,sh)))
        if rule in ("adaptive","strong","corrected"):
            if rule=="corrected":
                ea = max(0,ea-15680*(sa/n)**2)
                eb = max(0,eb-15680*(sb/n)**2)
            a,b = math.sqrt(ea), math.sqrt(eb)
            w = .5+(.45 if rule=="strong" else .15)*(a-b)/(a+b+1e-12)
        elif rule=="random":
            w = (.35,.65)[coins[i]]
    near(sum(e[4] for e in events),12/m**2)
    near(max(e[7] for e in events),rec["max_error"])


def audit(row):
    check(set(row)=={"task","fold","seed","sizes","constant","results"},"unit fields")
    task,fold,seed = (row[k] for k in ("task","fold","seed"))
    check((task,fold,seed) in jobs() and row["sizes"]==SIZES[task][fold-1],"unit")
    n,_,test = row["sizes"]
    movie = task=="movie"
    rows = row["results"]
    check(set(rows)=={key(*s) for s in CASES} and len(rows)==28,"complete grid")
    constant = row["constant"]
    check(set(constant)==({"internal"} if movie else {"internal","external"}),"constant fields")
    for view,s in constant.items():
        score(s,test if view=="internal" else 548,movie)
        check(s["distinct"]==1,"constant prediction")
    for spec in CASES:
        m,mask,rule = spec
        rec = rows[key(*spec)]
        fields = {"events","max_error","seconds","upload","reply","threshold","internal"}
        if movie:
            fields.add("common")
        elif m==10 and mask=="clean" and rule in RULES:
            fields.add("external")
        check(set(rec)==fields,"output fields")
        audit_steps(rec,spec,n,seed,fold)
        score(rec["internal"],test,movie)
        if movie:
            score(rec["common"],test,True)
            check(rec["threshold"] in {x/100 for x in range(10,51,5)},"calibration grid")
            if rec["threshold"]==rows[key(m,mask,"equal")]["threshold"]:
                check(rec["internal"]==rec["common"],"shared cutoff")
        else:
            check(rec["threshold"] is None,"sound threshold")
            if "external" in fields:
                score(rec["external"],548,False)
    return task,fold,seed


def quantity(row, arm, view):
    if arm=="constant":
        return row["constant"]["internal" if view=="common" else view]["value"]
    rec = row["results"][arm]
    weights = [100*e[0] for e in rec["events"][1:]]
    if view=="first_share":return mean(weights)
    if view=="movement":return mean(abs(v-50) for v in weights)
    if view=="distinct":return rec["internal"]["distinct"]
    return rec[view]["value"]


def contrast(data,task,view,left,right):
    groups=defaultdict(list)
    for row in data:
        if row["task"]==task:
            groups[row["seed"]].append([quantity(row,k,view) for k in (left,right)])
    pairs=[list(map(mean,zip(*v))) for v in groups.values()]
    check(len(pairs)==20 and all(len(v)==(1 if task=="movie" else 5) for v in groups.values()),"paired starts")
    a,b=zip(*pairs)
    diff=[x-y for x,y in pairs]
    mu=mean(diff)
    half=T95*stdev(diff)/math.sqrt(20)
    return [task,view,left,right,20,mean(a),mean(b),mu,mu-half,mu+half,
            sum(x>0 for x in diff),diff.count(0),sum(x<0 for x in diff)]


def table(header,records):
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(header.split())
    for row in records:
        writer.writerow([format(x,'.10f') if type(x) is float else x for x in row])
    return buf.getvalue().encode()


def summarize(data):
    comparisons=[]
    for task in ("movie","sound"):
        views=["internal"]+(["common"] if task=="movie" else [])
        def add(view,a,b):
            comparisons.append(contrast(data,task,view,a,b))
        for m,mask,rule in CASES:
            a = key(m,mask,rule)
            ref = key(m,mask,"equal")
            if rule!="equal":
                for view in views+["first_share","movement","distinct"]:
                    add(view,a,ref)
            if rule=="corrected":
                for view in views+["first_share","movement"]:
                    add(view,a,key(m,mask,"adaptive"))
            if mask!="clean":
                for view in views+["first_share"]:
                    add(view,a,key(m,"clean",rule))
            if mask=="clean" and m==10:
                for view in views:
                    add(view,a,"constant")
                    if rule in ("random","strong","fixed40","fixed60"):
                        add(view,key(10,"clean","corrected"),a)
                        add(view,key(10,"clean","adaptive"),a)
        if task=="sound":
            for rule in RULES:
                a=key(10,"clean",rule)
                add("external",a,"constant")
                if rule!="equal":add("external",a,"10-clean-equal")
            add("external","10-clean-corrected","10-clean-adaptive")
    check(len({tuple(row[:4]) for row in comparisons})==len(comparisons),"duplicate contrast")
    out={"contrasts.csv":table("task view left right starts mean_left mean_right difference low95 high95 wins ties losses", comparisons)}
    prior=[]
    for task in ("movie","sound"):
        for folder,file,n in [("fema-stress","summary.csv",60),("fema-secondary","contrasts.csv",10)]:
            with (HERE.parent/folder/"results"/file).open() as stream:
                row,=[a for a in csv.DictReader(stream) if (a["task"],a["left"],a["right"])==(task,"adaptive","equal")]
            fields=("difference","lower95","upper95") if n==60 else ("diff","low95","high95")
            prior.append([task,folder,n,*[float(row[k]) for k in fields]])
        current,=[c for c in comparisons if c[:4]==[task,"internal","10-clean-adaptive","10-clean-equal"]]
        prior.append([task,"fema-allocation",20,*current[7:10]])
    out["previous.csv"]=table("task series starts adaptive_minus_equal low95 high95",prior)
    costs=[]
    for m in (4,6,8,10):
        per_job=sum(s[0]==m for s in CASES)
        rho=12/m**2
        eps=rho+2*math.sqrt(rho*math.log(1e6))
        costs.append([m,per_job,rho,eps,20*per_job*rho,60*per_job*rho])
    out["accounting.csv"]=table("multiplier fits_per_job rho_per_fit epsilon_per_fit_delta_1e-6 movie_training_rho sound_training_rho_three_rotations",costs)
    return out


def analyze(rows):
    units={}
    constants={}
    for r in rows:
        k=audit(r)
        check(k not in units,"repeat")
        units[k]=r
        check(constants.setdefault(k[:2],r["constant"])==r["constant"],"constant baseline changed")
    check(set(units)==set(jobs()),"incomplete")
    data=[units[k] for k in jobs()]
    summaries=summarize(data)
    peak=max(z["max_error"] for r in data for z in r["results"].values())
    print(f"PASS 120 jobs, 3360 fits, 80640 encrypted sums, maximum discrepancy {peak:.6g}")
    return summaries


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("--export-from",type=Path)
    args=ap.parse_args()
    path=args.folder/"records.jsonl.gz"
    if args.export_from:
        names=[f"{a}-{b}-{c}.json" for a,b,c in jobs()]
        check(set(names)=={p.name for p in args.export_from.glob('*.json')},"job files")
        rows=[json.loads((args.export_from/name).read_bytes()) for name in names]
        summaries=analyze(rows)
        args.folder.mkdir(parents=True,exist_ok=False)
        with path.open("xb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as stream:
            for r in rows:
                stream.write((json.dumps(r,allow_nan=False,separators=(",",":"))+"\n").encode())
        for name,b in summaries.items():(args.folder/name).write_bytes(b)
    with gzip.open(path,"rt") as stream:
        reports=analyze(map(json.loads,stream))
    for name,b in reports.items():
        check((args.folder/name).read_bytes()==b,name)
    print("PASS complete contrasts, previous series and conditional costs")


if __name__=="__main__":main()
