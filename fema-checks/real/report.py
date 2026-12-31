"""Recompute the real-feature summaries from aggregate files only."""
import csv
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

ROOT = Path(__file__).resolve().parent
ARMS = ["centralized", "uniform", "fixed", "adaptive_clear", "adaptive", "uneven_weighted", "uneven_equal"]
SEEDS = {"small": [8911, 8912], "large": list(range(9011, 9016))}
FIELDS = """study fold seed arm threshold tp fp fn exact n micro macro seconds steps encrypted_steps
upload_bytes reply_bytes sum_error pooled_error unweighted_error logit_error differing_decisions
plot_masked poster_masked both_masked""".split()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def score_check(r, n):
    for k in ("tp", "fp", "fn", "exact", "n"):
        require(0 <= int(r[k]) == float(r[k]) <= n*23, "invalid count")
    require(int(r["n"]) == n and int(r["exact"]) <= n, "sample size")
    t, p, m = (int(r[k]) for k in ("tp", "fp", "fn"))
    require(t+p+m <= n*23, "too many decisions")
    require(math.isclose(float(r["micro"]), 200*t/max(1, 2*t+p+m), rel_tol=1e-12), "micro-F1")
    require(0 <= float(r["macro"]) <= 100, "macro-F1")


def summarize(study, folder=ROOT):
    with (folder / f"{study}.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, "columns")
        records = list(reader)
    info = json.loads((folder / f"{study}.json").read_text())
    require(len(info) == 5, "missing fold manifests")
    seeds = SEEDS[study]
    arms = ARMS + (["label_sorted"] if study == "large" else [])
    folds = range(1, 6)
    index = {(int(r["fold"]), int(r["seed"]), r["arm"]): r for r in records}
    expected = {(f, s, a) for f in folds for s in seeds for a in arms}
    require(len(records) == len(index) and set(index) == expected, "incorrect grid")
    n = info[0]["accepted"] // 5
    require(n == 600 if study == "small" else 0 < n <= 2000, "unexpected sample")
    for f, meta in enumerate(info, 1):
        require(meta["study"] == study and meta["fold"] == f and meta["no_exact_overlap"] is True,
                "manifest mismatch")
        require(meta["fit_rows"] == 3*n and meta["test_rows"] == meta["validation_rows"] == n,
                "partition counts")
        require(meta["accepted"] == 5*n and meta["scanned"] == 5*n + meta["preceding_rows"]
                + sum(meta["skipped"].values()) + meta["truncated"], "selection counts")
        require(meta["preceding_rows"] == (3000 if study == "large" else 0), "sample overlap")
        score_check(meta["constant"], n)
    ref = info[0]["reference"]
    require(ref["coordinates"] == 3895 and 0 <= ref["forward_max"] < 1e-10 and
            0 <= ref["derivative_max"] < 1e-7 and ref["incorrect_axis_max"] > 1e-8 and
            info[0]["missing_client_rejected"] is True, "reference check")
    for (fold, seed, arm), r in index.items():
        require(r["study"] == study and None not in r, "unexpected columns or sample")
        score_check(r, n)
        base = info[fold-1]["constant"]
        require(int(r["tp"])+int(r["fn"]) == base["tp"] + base["fn"], "reference label count")
        require(all(math.isfinite(float(v)) and float(v) >= 0 for k, v in r.items()
                    if k not in ("arm", "study") and v != ""), "nonfinite field")
        encrypted = arm not in ("centralized", "adaptive_clear")
        require(int(r["steps"]) == 24 and int(r["encrypted_steps"]) == 24 * encrypted, "rounds")
        require(float(r["seconds"]) > 0 and float(r["threshold"]) in {i/100 for i in range(10,51,5)},
                "time or threshold")
        up, reply = int(r["upload_bytes"]), int(r["reply_bytes"])
        require(up > reply > 0 if encrypted else up == reply == 0, "byte counts")
        require(float(r["pooled_error"]) < 1e-10, "client weighting")
        if arm == "adaptive":
            require(0 <= int(r["differing_decisions"]) <= n*23 and float(r["logit_error"]) >= 0,
                    "matched outputs")
        if arm in ("adaptive", "centralized"):
            require(all(0 <= float(r[k]) <= 100 for k in ("plot_masked","poster_masked","both_masked")),
                    "missing modality")
    data = {}
    for a in arms:
        for metric in ("micro", "macro", "exact"):
            def val(row):
                return float(row[metric]) * (100 / n if metric == "exact" else 1)
            data[a, metric] = [mean(val(index[f,s,a]) for s in seeds) for f in folds]
    for metric in ("micro", "macro", "exact"):
        data["constant", metric] = [float(i["constant"][metric]) * (100/n if metric=="exact" else 1)
                                    for i in info]
    for arm in ("centralized", "adaptive"):
        for masked in ("plot_masked", "poster_masked", "both_masked"):
            data[arm, masked] = [mean(float(index[f,s,arm][masked]) for s in seeds) for f in folds]
    for left, right in [("adaptive", "centralized"), ("adaptive", "uniform"), ("adaptive", "fixed"),
                        ("adaptive", "adaptive_clear"), ("uneven_weighted", "uneven_equal"),
                        ("uneven_weighted", "adaptive"), ("label_sorted", "adaptive")]:
        if left in arms:
            data[left + "_minus_" + right, "micro_gap"] = [
                x-y for x,y in zip(data[left,"micro"], data[right,"micro"])]
    buf = StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["condition", "metric", "mean", "fold_sd", "fold1", "fold2", "fold3", "fold4", "fold5"])
    for (name, metric), series in data.items():
        w.writerow([name, metric, *[f"{v:.6f}" for v in (mean(series), stdev(series), *series)]])
    a = [index[f,s,"adaptive"] for f in folds for s in seeds]
    clear = [index[f,s,"adaptive_clear"] for f in folds for s in seeds]
    summary = dict(movies=5*n, fits=len(index), encrypted_rounds=sum(int(r["encrypted_steps"]) for r in records),
                   retention=100*mean(data["adaptive","micro"])/mean(data["centralized","micro"]),
                   max_sum_error=max(float(r["sum_error"]) for r in records),
                   flagged_fits=sum(float(r["sum_error"])>=1e-5 for r in records),
                   max_logit_error=max(float(r["logit_error"]) for r in a),
                   differing_decisions=sum(int(r["differing_decisions"]) for r in a),
                   compared_decisions=n*23*len(a), threshold_disagreements=sum(
                    x["threshold"]!=y["threshold"] for x,y in zip(a,clear)),
                   median_paired_time_ratio=median(float(x["seconds"])/float(y["seconds"]) for x,y in zip(a,clear)),
                   median_adaptive_seconds=median(float(r["seconds"]) for r in a),
                   median_clear_seconds=median(float(r["seconds"]) for r in clear),
                   median_upload_bytes_per_round=median(int(r["upload_bytes"])/24 for r in a),
                   median_reply_bytes_per_round=median(int(r["reply_bytes"])/24 for r in a))
    return buf.getvalue(), summary


if __name__ == "__main__":
    for study in SEEDS:
        if not (ROOT / f"{study}.csv").is_file():
            continue
        table, totals = summarize(study)
        target = ROOT / f"{study}-summary.csv"
        if sys.argv[1:] == ["--export"]:
            target.write_text(table)
        require(table == target.read_text(), "saved summary changed")
        print(study, json.dumps(totals, sort_keys=True))
