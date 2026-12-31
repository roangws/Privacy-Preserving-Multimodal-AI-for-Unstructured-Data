"""Audit the single reserved sample. No model, data, or external dependency needed."""
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from audit_replay import check, read, write
from report import score_check

ROOT = Path(__file__).resolve().parent
ARMS = ("centralized split clipped adaptive_clear adaptive uniform fixed reverse "
        "half double tight_clean tight plot_only poster_only").split()
SEEDS = range(21001,21021)
FIELDS = ("seed arm threshold tp fp fn exact n micro macro common_threshold common_micro "
          "clips sum_error encrypted_steps differing_decisions").split()


def combine(source, target):
    target.mkdir(exist_ok=False)
    info = [(source / f"fresh-{i}.json").read_text() for i in range(1,6)]
    check(len(set(info))==1, "inconsistent selections")
    (target / "fresh.json").write_text(info[0])
    rows = [r for i in range(1,6) for r in read(source / f"fresh-{i}.csv")]
    check(all(list(r)==FIELDS for r in rows), "fit fields")
    write(target / "fresh.csv", FIELDS, (r.values() for r in rows), True)


def audit(folder, create=False):
    info = json.loads((folder / "fresh.json").read_text())
    n = info["accepted"]-13000
    check(info["study"]=="fresh" and info["scanned"]==15552 and info["no_exact_overlap"] is True
          and n>=2000 and n+sum(info["skipped"].values())==2552 and info["truncated"]==0, "selection")
    rows = read(folder / "fresh.csv")
    check([(int(r["seed"]),r["arm"]) for r in rows]==[(s,a) for s in SEEDS for a in ARMS], "grid")
    by = {(int(r["seed"]),r["arm"]):r for r in rows}
    targets = set()
    for (seed,a),r in by.items():
        check(list(r)==FIELDS, "unexpected fields")
        score_check(r,n)
        targets.add(int(r["tp"])+int(r["fn"]))
        check(float(r["threshold"]) in {i/100 for i in range(10,51,5)}, "threshold grid")
        check(r["common_threshold"]==by[seed,"centralized"]["threshold"]
              and 0<=float(r["common_micro"])<=100, "paired threshold")
        if r["common_threshold"]==r["threshold"]:
            check(float(r["micro"])==float(r["common_micro"]), "score consistency")
        encrypted = a not in ("centralized","split","clipped","adaptive_clear","tight_clean")
        check(int(r["encrypted_steps"])==24*encrypted and 0<=float(r["sum_error"])<float("inf"),
              "encryption")
        check(encrypted or float(r["sum_error"])==0, "clear sum")
        check(0 <= int(r["clips"]) <= (0 if a in ("centralized","split") else 720), "clips")
        if a=="adaptive":
            check(0<=int(r["differing_decisions"])<=23*n, "changed decisions")
        else:
            check(r["differing_decisions"]=="", "unexpected decision count")
    check(len(targets)==1, "different label counts")
    def series(a,k):
        return [float(by[s,a][k]) for s in SEEDS]
    def gap(a,b,k):
        return [x-y for x,y in zip(series(a,k), series(b,k))]
    names = ["arm","micro","seed_sd","macro","exact_pct","common_micro","common_gap_to_centralized",
             "gap_to_centralized","gap_to_adaptive","sd_gap_to_adaptive","wins_vs_adaptive",
             "ties_vs_adaptive","losses_vs_adaptive","clips","max_sum_error"]
    summary = []
    for a in ARMS:
        d = gap(a,"adaptive","micro")
        vals = [mean(series(a,"micro")),stdev(series(a,"micro")),mean(series(a,"macro")),
                100*mean(series(a,"exact"))/n,mean(series(a,"common_micro")),
                mean(gap(a,"centralized","common_micro")),mean(gap(a,"centralized","micro")),
                mean(d),stdev(d)]
        summary.append([a,*[f"{x:.7f}" for x in vals],sum(x>0 for x in d),sum(x==0 for x in d),
                        sum(x<0 for x in d),int(sum(series(a,"clips"))),max(series(a,"sum_error"))])
    write(folder / "fresh-summary.csv", names, summary, create)
    print("PASS 280 fits on", n, "reserved movies,", sum(int(r["encrypted_steps"]) for r in rows),
          "encrypted rounds,", sum(float(r["sum_error"])>=1e-5 for r in rows),"flags")
    print("Retention",100*mean(series("adaptive","micro"))/mean(series("centralized","micro")),
          "changed decisions",int(sum(series("adaptive","differing_decisions"))),"of",n*23*20)
    print("Threshold disagreements against clear",
          sum(by[s,"adaptive"]["threshold"]!=by[s,"adaptive_clear"]["threshold"] for s in SEEDS))


if __name__ == "__main__":
    if len(sys.argv)==3:
        source, target = map(Path, sys.argv[1:])
        combine(source, target)
        audit(target, True)
    elif len(sys.argv)==1:
        audit(ROOT)
    else:
        sys.exit("Use no arguments for audit, or source and fresh output directories to combine.")
