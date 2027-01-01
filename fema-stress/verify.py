"""Audit aggregate records independently of training. Python standard library only."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev

SUMMARY_HEADER = "task left right seeds mean_left mean_right difference lower95 upper95 wins ties losses".split()
ARMS = "equal adaptive smooth pooled initial warm_equal warm_adaptive skew_equal skew_adaptive omit_equal omit_adaptive".split()
VIEWS = "intact zero_a zero_b shift_a shift_b shift_both".split()
SIZES = {"movie": [[11000, 2000, 2519]], "sound": [[4229, 1410, 1410]]*3+
         [[4230, 1409, 1410], [4230, 1410, 1409]]}
CRIT = {10: 2.26215716, 20: 2.09302405, 30: 2.04522964, 40: 2.02269092, 50: 2.00957524, 60: 2.00099538}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def near(a, b):
    check(abs(a-b) < 1e-9, f"{a} != {b}")


def score(row, task, n):
    if task == "movie":
        check(set(row) == {"tp","fp","fn","value"}, "movie fields")
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        check(min(tp, fp, fn) >= 0 and tp+fn == 6277 and tp+fp+fn <= 23*n, "counts")
        value = 200*tp/(2*tp+fp+fn)
    else:
        check(set(row) == {"correct","value"} and 0 <= row["correct"] <= n, "sound fields")
        value = 100*row["correct"]/n
    near(value, row["value"])
    return value


def audit(row):
    check(set(row) == set("task fold seed sizes groups constant constant_threshold results".split()), "row fields")
    task, fold = row["task"], row["fold"]
    check(row["sizes"] == SIZES[task][fold-1], "split")
    train, cal, test = row["sizes"]
    edges = [train*i*(i+1)//110 for i in range(11)]
    check(row["groups"] == [b-a for a,b in zip(edges,edges[1:])], "client sizes")
    permitted = [i/100 for i in range(10,51,5)] if task == "movie" else [None]
    check(row["constant_threshold"] in permitted, "prevalence")
    scores = {"constant": score(row["constant"], task, test)}
    check(set(row["results"]) == set(ARMS), "arm set")
    for arm, rec in row["results"].items():
        fields = "multiplier steps clients encrypted_steps upload reply max_error seconds events scores distinct rank2 auc threshold"
        check(set(rec) == set(fields.split()), "arm fields")
        n = 4 if arm.startswith("warm") else 24
        encrypted = arm not in ("pooled", "initial")
        check(rec["steps"] == n and rec["encrypted_steps"] == n*encrypted, "steps")
        check(rec["clients"] == (10 if encrypted else 1), "clients")
        check(0 <= rec["max_error"] < .00001 and 0 < rec["seconds"] < 420, "numerics")
        for key in ("upload", "reply"):
            check((rec[key] > 0 if encrypted else rec[key] == 0), "transport")
        check(1 <= rec["distinct"] <= test and rec["threshold"] in permitted, "prediction")
        check(set(rec["scores"]) == set(VIEWS), "controls")
        for view in VIEWS:
            scores[arm+"."+view] = score(rec["scores"][view], task, test)
        scores[arm] = scores[arm+".intact"]
        check(0 <= rec["rank2"] <= 2*train*test, "rank")
        near(rec["auc"], 50*rec["rank2"]/(train*test))
        scores[arm+".auc"] = rec["auc"]
        m = 10*math.sqrt(n/24) if arm != "initial" else 0
        near(rec["multiplier"], m)
        events = rec["events"]
        check(len(events) == (n if m else 0), "event count")
        total = 0
        for step, (j, clients, w, a, b, h, cost) in enumerate(events, 1):
            check(j == step and clients == rec["clients"] and .35 <= w <= .65, "event identity")
            if j == 1 or arm.endswith("equal") or arm == "pooled":
                near(w, .5)
            if j > 1 and arm == "smooth":
                check(abs(w-.8*events[j-2][2]-.1) <= .030000001, "smoothing limit")
            for sd, fraction in zip((a,b,h), (w,1-w,.5)):
                near(sd, .5*m*math.sqrt(1.5/fraction))
            near(cost, .125*(1/a**2+1/b**2+1/h**2))
            total += cost
        near(total, .12 if m else 0)
    return scores


def contrasts():
    yield from [("adaptive","equal"), ("smooth","equal"), ("smooth","adaptive"),
                ("pooled","equal"), ("warm_adaptive","initial"), ("warm_equal","initial"),
                ("warm_adaptive","warm_equal"), ("skew_adaptive","skew_equal"),
                ("omit_adaptive","omit_equal"), ("adaptive.auc","equal.auc")]
    for arm in ("equal", "adaptive"):
        yield "skew_"+arm, arm
        yield "omit_"+arm, "skew_"+arm
    for arm in ARMS:
        yield arm, "constant"
        for view in VIEWS[1:]:
            yield arm, arm+"."+view


def summarize(records, blocks):
    expected = {(task, fold, base+i) for task, base in [("movie",101001), ("sound",102001)]
                for i in range(blocks*10) for fold in range(1,len(SIZES[task])+1)}
    data = {}
    constants = {}
    for row in records:
        key = row["task"], row["fold"], row["seed"]
        check(key in expected and key not in data, "extra or duplicate")
        values = audit(row)
        near(constants.setdefault(key[:2], values["constant"]), values["constant"])
        data[key] = values
    check(set(data) == expected, "missing pairs")
    output = []
    for task in SIZES:
        seeds = sorted({s for t, _, s in data if t == task})
        for left, right in contrasts():
            def series(name):
                return [mean(data[task, f, seed][name] for f in range(1,len(SIZES[task])+1)) for seed in seeds]
            x, y = series(left), series(right)
            delta = [a-b for a,b in zip(x,y)]
            mu = mean(delta)
            half = CRIT[len(delta)]*stdev(delta)/math.sqrt(len(delta))
            wins, losses = sum(d > 1e-10 for d in delta), sum(d < -1e-10 for d in delta)
            output.append([task, left, right, len(delta), *[round(z,7) for z in
                          (mean(x), mean(y), mu, mu-half, mu+half)], wins, len(delta)-wins-losses, losses])
    return output


def verify_summary(stream, rows):
    reader = csv.reader(stream)
    check(next(reader, None) == SUMMARY_HEADER, "summary header mismatch")
    check(list(reader) == [list(map(str, row)) for row in rows], "summary mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--blocks", type=int, required=True, choices=range(1,7))
    ap.add_argument("--from-runs", type=Path, help="Validate private jobs before exporting aggregate blocks")
    args = ap.parse_args()
    records = []
    exports = []
    for i in range(1, args.blocks+1):
        path = args.folder/f"block-{i}.jsonl.gz"
        if args.from_runs:
            items = [json.loads(f.read_text()) for f in sorted((args.from_runs/str(i)).glob("*.json"))]
            payload = "".join(json.dumps(x, separators=(",",":"), allow_nan=False)+"\n" for x in items).encode()
            exports.append((path, payload))
        else:
            with gzip.open(path, "rt") as f:
                items = [json.loads(line) for line in f]
        check(len(items) == 60 and all((x["seed"]-1)%1000//10 == i-1 for x in items), "block")
        records.extend(items)
    rows = summarize(records, args.blocks)
    summary = args.folder/"summary.csv"
    if args.from_runs:
        args.folder.mkdir(exist_ok=True, parents=True)
        for path, payload in exports:
            if path.exists():
                check(gzip.decompress(path.read_bytes()) == payload, "previously released evidence differs")
            else:
                path.write_bytes(gzip.compress(payload, mtime=0))
        with summary.open("w",newline="") as f:
            writer = csv.writer(f,lineterminator="\n")
            writer.writerow(SUMMARY_HEADER)
            writer.writerows(rows)
    with summary.open(newline="") as f:
        verify_summary(f, rows)
    fits = [a for row in records for a in row["results"].values()]
    print("Verified", len(records), "units,", len(fits), "conditions,", sum(a["encrypted_steps"] for a in fits),
          "encrypted steps, max error", max(a["max_error"] for a in fits))
    for row in rows:
        if row[1:3] == ["adaptive","equal"]:
            print(*row)


if __name__ == "__main__":
    main()
