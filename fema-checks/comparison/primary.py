"""Prospective task-level utility summary. No predictions or training data are read."""
import csv
from fractions import Fraction
import json
from pathlib import Path
import re
import statistics
import sys

from paired import DATASETS, require, timestamp

PLAN = "dataset fold seed protocol_hash scorer_hash fit_hash validation_hash test_hash test_count".split()
RUN = PLAN + "condition selection_time first_test_access_time score_points record_hash".split()
CONDITIONS = ("centralized", "FEMA")


def key(row, fields):
    require(set(row) == set(fields), "Incorrect fields")
    for k in fields:
        value = row[k]
        require(isinstance(value, str) and value and value == value.strip(), "Missing or invalid " + k)
        if k.endswith("_hash"):
            require(re.fullmatch("[0-9a-f]{64}", value), "Invalid hash for " + k)
    require(row["dataset"] in DATASETS, "Unexpected task")
    require(row["fold"] in {"1", "2", "3", "4", "5"}, "Unexpected fold")
    require(re.fullmatch("0|[1-9][0-9]*", row["seed"]), "Invalid seed")
    require(re.fullmatch("[1-9][0-9]*", row["test_count"]), "Invalid count")
    require(len({row["fit_hash"], row["validation_hash"], row["test_hash"]}) == 3,
            "A split digest is repeated within a fold")
    return row["dataset"], row["fold"], row["seed"]


def summarize(plan, runs):
    if not plan and not runs:
        return {"records": 0, "status": "No primary records supplied. No scores computed."}
    expected = {}
    for row in plan:
        idx = key(row, PLAN)
        require(idx not in expected, "Repeated plan entry")
        expected[idx] = row
    require(bool(expected), "Independent plan missing")
    seen, artifacts = {}, set()
    for row in runs:
        idx = key(row, RUN)
        require(idx in expected and all(row[k] == expected[idx][k] for k in PLAN),
                "Run differs from planned sample, scorer or protocol")
        pair_key = idx + (row["condition"],)
        require(row["condition"] in CONDITIONS and pair_key not in seen, "Invalid or duplicate condition")
        require(row["record_hash"] not in artifacts, "Repeated run record")
        artifacts.add(row["record_hash"])
        score = row["score_points"]
        require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", score) and 0 <= Fraction(score) <= 100,
                "Invalid 0–100 score")
        seen[pair_key] = row
    require(len(seen) == 2 * len(expected), "Incomplete comparison, including possible missing pairs")
    results = {}
    for dataset in DATASETS:
        rows = [r for r in plan if r["dataset"] == dataset]
        if not rows:
            results[dataset] = "No plan or records. No estimate."
            continue
        require(len({(r["protocol_hash"], r["scorer_hash"]) for r in rows}) == 1,
                "Multiple protocols or scorers for one task")
        seeds = {r["seed"] for r in rows}
        tests, folds = set(), []
        for fold in "12345":
            planned = [r for r in rows if r["fold"] == fold]
            require({r["seed"] for r in planned} == seeds, "Incomplete five-fold plan")
            require(len({tuple(r[k] for k in PLAN[5:]) for r in planned}) == 1,
                    "Inconsistent fold membership across initializations")
            test = planned[0]["test_hash"]
            require(test not in tests, "Repeated test manifest")
            tests.add(test)
            entries = [seen[dataset, fold, seed, c] for seed in seeds for c in CONDITIONS]
            require(max(timestamp(r["selection_time"]) for r in entries) <
                    min(timestamp(r["first_test_access_time"]) for r in entries),
                    "Fold evaluated before all choices were fixed")
            means = [statistics.mean(Fraction(r["score_points"]) for r in entries
                                     if r["condition"] == c) for c in CONDITIONS]
            folds.append(means)
        baseline, fema = (statistics.mean(scores) for scores in zip(*folds))
        gaps = [f - b for b, f in folds]
        results[dataset] = {
            "pairs_per_fold": len(seeds),
            "centralized_by_fold": [float(b) for b, _ in folds],
            "fema_by_fold": [float(f) for _, f in folds],
            "gap_points_by_fold": [float(gap) for gap in gaps],
            "gap_sample_sd_across_folds": statistics.stdev(gaps),
            "centralized_mean": float(baseline), "fema_mean": float(fema),
            "gap_points": float(fema - baseline),
            "retention_percent": float(100 * fema / baseline) if baseline else None,
        }
    return {"records": len(runs), "tasks": results,
            "status": "Conditional metadata summary. Membership, scores, privacy and costs require independent review."}


def read(path, fields):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == fields, "Incorrect header")
        return list(rows)


def test():
    from hashlib import sha256

    def digest(item):
        return sha256(str(item).encode()).hexdigest()

    plan, runs = [], []
    for f in range(1, 6):
        for seed in (1, 3):
            row = dict(dataset="MM-IMDb", fold=str(f), seed=str(seed), protocol_hash=digest("plan"),
                       scorer_hash=digest("score"), test_count="4",
                       **{k: digest((f, k)) for k in ("fit_hash", "validation_hash", "test_hash")})
            plan.append(row)
            for c in CONDITIONS:
                score = 10 * f + (seed if c == "FEMA" else 0)
                runs.append(dict(row, condition=c, selection_time="2001-01-01T00:00:00Z",
                                 first_test_access_time="2001-01-01T00:00:01Z",
                                 score_points=str(score), record_hash=digest((f, seed, c))))
    require("tasks" not in summarize([], []), "Empty inputs produced scores")
    result = summarize(plan, runs[::-1])["tasks"]["MM-IMDb"]
    require((result["centralized_mean"], result["fema_mean"], result["gap_points"],
             result["retention_percent"]) == (30, 32, 2, 320 / 3), "Wrong ratio or point gap")
    require(result["gap_points_by_fold"] == [2] * 5, "Incorrect fold differences")
    zero = [dict(r, score_points="0") if r["condition"] == "centralized" else r for r in runs]
    require(summarize(plan, zero)["tasks"]["MM-IMDb"]["retention_percent"] is None,
            "Zero baseline must leave retention undefined")
    mixed = [dict(r, score_points=str(11 * int(r["fold"]))) if r["condition"] == "FEMA" else r
             for r in runs]
    varying = summarize(plan, mixed)["tasks"]["MM-IMDb"]
    require(varying["gap_points_by_fold"] == [1, 2, 3, 4, 5] and
            varying["gap_sample_sd_across_folds"] == 2.5**0.5, "Wrong fold spread")
    invalid = [(plan, runs[2:]), (plan, runs[1:]), (plan, runs + runs[:1]),
               (plan[2:], runs[4:]), (plan + plan[:1], runs), ([], runs), (plan, [])]
    for field, value in [
        ("test_hash", digest("other")), ("test_count", "3"), ("scorer_hash", digest("different")),
        ("protocol_hash", digest("wrong")), ("condition", "uniform"), ("score_points", "101"),
        ("score_points", "nan"), ("record_hash", runs[1]["record_hash"]),
        ("selection_time", "2001-01-01T00:00:01Z"), ("first_test_access_time", "2000-12-31T23:59:00Z")
    ]:
        invalid.append((plan, [dict(runs[0], **{field: value})] + runs[1:]))
    for field in ("scorer_hash", "protocol_hash", "test_hash"):
        def changed(records):
            return [dict(r, **{field: plan[0][field] if field == "test_hash" else digest("change")})
                    if r["fold"] == "2" else r for r in records]
        invalid.append((changed(plan), changed(runs)))
    for i, (p, r) in enumerate(invalid):
        try:
            summarize(p, r)
        except ValueError:
            continue
        raise AssertionError(f"Invalid example accepted at index {i}")
    print(f"PASS primary comparison, ratios, fold spread, zero denominator and {len(invalid)} rejections")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        test()
    elif len(sys.argv) == 3:
        print(json.dumps(summarize(read(sys.argv[1], PLAN), read(sys.argv[2], RUN)),
                         indent=2, allow_nan=False))
    else:
        sys.exit("Use --test or supply a plan and a separate results CSV.")
