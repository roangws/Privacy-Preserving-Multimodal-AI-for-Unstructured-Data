"""Descriptive checks on the primary paired difference. No retraining or selection."""
import argparse
import csv
import gzip
import json
import random
from statistics import mean, quantiles
from verify import SIZES, VIEWS, check, summarize


def influence(data, task, rng):
    folds = list(range(1,len(SIZES[task])+1))
    seeds = sorted({s for t,f,s in data if t == task})
    def effect(seed, fold):
        models = data[task,fold,seed]["results"]
        return (models["adaptive"]["scores"]["intact"]["value"] -
                models["equal"]["scores"]["intact"]["value"])
    paired = [mean(effect(s,f) for f in folds) for s in seeds]
    drop_one = [mean(paired[:i]+paired[i+1:]) for i in range(len(paired))]
    drop_fold = [mean(effect(s,f) for s in seeds for f in folds if f != j)
                 for j in folds] if len(folds)>1 else []
    resamples = [sum(rng.choices(paired,k=len(paired)))/len(paired) for _ in range(20000)]
    q = quantiles(resamples, n=1000, method="inclusive")
    yield [task, "adaptive_minus_equal", "leave_one_seed_out", min(drop_one), max(drop_one)]
    if drop_fold:
        yield [task, "adaptive_minus_equal", "leave_one_rotation_out", min(drop_fold), max(drop_fold)]
    yield [task, "adaptive_minus_equal", "bootstrap_95", q[24], q[974]]
    rows = [data[task,f,s] for f in folds for s in seeds]
    for arm in ("equal","adaptive","warm_adaptive","initial"):
        models = [x["results"][arm] for x in rows]
        yield [task, arm, "constant_prediction_fraction", mean(int(m["distinct"]==1) for m in models), ""]
        for view in VIEWS[1:]:
            values = [m["scores"]["intact"]["value"]-m["scores"][view]["value"] for m in models]
            yield [task, arm, "intact_minus_"+view, mean(values), ""]


def main():
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--blocks", type=int, choices=range(1,7), required=True)
    args = p.parse_args()
    records = []
    for n in range(1,args.blocks+1):
        with gzip.open(args.folder/f"block-{n}.jsonl.gz", "rt") as f:
            records.extend(json.loads(x) for x in f)
    summarize(records,args.blocks)
    data = {(r["task"],r["fold"],r["seed"]): r for r in records}
    rng = random.Random(1001843)
    with (args.folder/"influence.csv").open("w",newline="") as out:
        w = csv.writer(out,lineterminator="\n")
        w.writerow(["task","arm","check","estimate_or_lower","upper"])
        for task in SIZES:
            for row in influence(data,task,rng):
                w.writerow([round(value,8) if isinstance(value,float) else value for value in row])
                if row[1] == "adaptive_minus_equal":
                    print(*row)


if __name__ == "__main__":
    main()
