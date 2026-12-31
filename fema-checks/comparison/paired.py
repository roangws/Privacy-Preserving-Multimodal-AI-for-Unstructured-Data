"""Check a prospective five-fold FEMA allocation comparison. No test access."""
import csv
import datetime as dt
import json
import math
import re
import statistics
import sys

DATASETS = ("MM-IMDb", "VGGSound", "IEMOCAP")
CONDITIONS = ("adaptive", "uniform")
FIELDS = """
dataset version task protected_unit fold seed condition architecture_hash protocol_hash
scorer_hash train_manifest_hash validation_manifest_hash test_manifest_hash client_partition_hash
selection_time first_test_access_time validation_budget metric threshold_rule score_points
rounds participation clip_rule allocation_rule noise_rule adjacency epsilon delta
accountant_report_hash encryption_path key_roles upload_bytes download_bytes seconds record_hash
""".split()
# A single specified analysis plan per task. Its digests exclude run-specific settings.
COMMON = """
version task protected_unit architecture_hash protocol_hash scorer_hash metric threshold_rule
validation_budget adjacency noise_rule encryption_path key_roles
""".split()
FOLD = "train_manifest_hash validation_manifest_hash test_manifest_hash client_partition_hash".split()
MATCH = "rounds participation clip_rule epsilon delta".split()
PLACEHOLDERS = {"unknown", "n/a", "tbd", "none", "null", "missing", "na", "?"}


def require(truth, message):
    if not truth:
        raise ValueError(message)


def timestamp(text):
    require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?"
                         r"(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)", text)
            and not text.endswith("-00:00"), "Timestamp needs a known UTC offset")
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def check_row(row, label):
    require(set(row) == set(FIELDS) and all(
        isinstance(v, str) and v and v == v.strip() and v.casefold() not in PLACEHOLDERS
        for v in row.values()), label + " incomplete fields or surrounding whitespace")
    for field in FIELDS:
        if field.endswith("_hash"):
            require(re.fullmatch(r"[0-9a-f]{64}", row[field]), label + " invalid " + field)
    require(len({row[k] for k in FOLD[:3]}) == 3, label + " duplicate split digest")
    require(row["dataset"] in DATASETS and row["condition"] in CONDITIONS,
            label + " unexpected dataset or condition")
    require(row["fold"] in "1 2 3 4 5".split(), label + " invalid fold")
    for field in ("rounds", "seed", "validation_budget", "upload_bytes", "download_bytes"):
        require(re.fullmatch(r"0|[1-9][0-9]*", row[field]), label + " invalid " + field)
    require(int(row["rounds"]) > 0, label + " invalid rounds")
    require(row["encryption_path"].casefold() not in
            {"clear", "false", "off", "numeric", "disabled", "plaintext", "unencrypted", "no"},
            label + " encrypted FEMA path required")
    require(0 <= float(row["score_points"]) <= 100, label + " invalid score")
    require(0 < float(row["epsilon"]) < math.inf and 0 <= float(row["delta"]) < 1,
            label + " invalid privacy fields")
    require(0 < float(row["seconds"]) < math.inf, label + " missing duration")
    require(timestamp(row["selection_time"]) < timestamp(row["first_test_access_time"]),
            label + " selection must precede test access")


def consistent(rows, fields, label):
    for field in fields:
        require(len({r[field] for r in rows}) == 1, label + " inconsistent " + field)


def summarize(dataset, rows, index):
    consistent(rows, COMMON, dataset)
    rules = {}
    for policy in CONDITIONS:
        same = [r for r in rows if r["condition"] == policy]
        consistent(same, ["allocation_rule"], dataset + " " + policy)
        rules[policy] = same[0]["allocation_rule"].casefold()
    require(rules["adaptive"] != rules["uniform"], "Identical allocation rule descriptions")
    seeds = sorted({int(r["seed"]) for r in rows})
    tests = set()
    fold_means, within_sd = [], []
    for fold in range(1, 6):
        label = f"{dataset} fold {fold}"
        block = [r for r in rows if int(r["fold"]) == fold]
        require(len(block) == 2 * len(seeds), label + " incomplete paired grid")
        consistent(block, FOLD, label)
        test = block[0]["test_manifest_hash"]
        require(test not in tests, label + " repeated test manifest")
        tests.add(test)
        last_choice = max(timestamp(r["selection_time"]) for r in block)
        first_access = min(timestamp(r["first_test_access_time"]) for r in block)
        require(last_choice < first_access, label + " choices overlap held-out access")
        differences = []
        for seed in seeds:
            a, u = [index[(dataset, fold, seed, policy)] for policy in CONDITIONS]
            consistent([a, u], MATCH, f"{label} seed {seed}")
            differences.append(float(a["score_points"]) - float(u["score_points"]))
        fold_means.append(statistics.mean(differences))
        within_sd.append(statistics.stdev(differences) if len(seeds) > 1 else None)
    return {"paired_differences_by_fold": fold_means, "mean_points": statistics.mean(fold_means),
            "fold_sample_sd": statistics.stdev(fold_means), "pairs_per_fold": len(seeds),
            "paired_seed_sample_sd_by_fold": within_sd}


def inspect(rows):
    rows = list(rows)
    if not rows:
        return {"status": "No original records supplied. No scores computed.", "records": 0}
    index, hashes = {}, set()
    for line, row in enumerate(rows, 2):
        label = f"row {line}"
        check_row(row, label)
        require(row["record_hash"] not in hashes, label + " duplicate evidence")
        hashes.add(row["record_hash"])
        key = (row["dataset"], int(row["fold"]), int(row["seed"]), row["condition"])
        require(key not in index, label + " duplicated condition")
        index[key] = row
    report = {}
    for dataset in DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        report[dataset] = (summarize(dataset, subset, index) if subset else "No data. No estimate.")
    return {"status": "Metadata consistency only. Verify files, groups, chronology and accounting independently.",
            "records": len(rows), "tasks": report}


def test():
    from hashlib import sha256
    from random import Random

    def digest(s):
        return sha256(str(s).encode()).hexdigest()

    fixture = []
    for f in range(1, 6):
        for seed in (1, 2):
            for policy in CONDITIONS:
                row = {k: digest(k) if k.endswith("_hash") else "fixture" for k in FIELDS}
                row.update({k: digest((f, k)) for k in FOLD})
                gap = f + (1 if seed == 2 else -1)
                row.update(dataset=DATASETS[0], fold=str(f), seed=str(seed), condition=policy,
                           allocation_rule=policy, selection_time="2000-01-01T00:00:00Z",
                           first_test_access_time="1999-12-31T16:01:00-08:00", validation_budget="3",
                           score_points=str(40 + (gap if policy == "adaptive" else 0)),
                           rounds="2", epsilon="1", delta="0.00001", upload_bytes="10",
                           download_bytes="10", seconds="1", record_hash=digest((f, seed, policy)))
                fixture.append(row)
    assert inspect([])["records"] == 0 and "tasks" not in inspect([])
    for ds in DATASETS:
        shuffled = [dict(row, dataset=ds) for row in fixture]
        Random(123).shuffle(shuffled)
        out = inspect(shuffled)["tasks"][ds]
        assert out["paired_differences_by_fold"] == [1, 2, 3, 4, 5]
        assert out["mean_points"] == 3 and math.isclose(out["fold_sample_sd"], math.sqrt(2.5))
        assert all(math.isclose(s, math.sqrt(2)) for s in out["paired_seed_sample_sd_by_fold"])
    single = inspect(r for r in fixture if r["seed"] == "1")["tasks"][DATASETS[0]]
    assert single["paired_seed_sample_sd_by_fold"] == [None] * 5
    bad = [fixture[1:], fixture + [fixture[0]], fixture[4:], fixture[::2],
           fixture + [dict(fixture[0], record_hash=digest("extra"))]]
    for field, value in [
        ("epsilon", "2"), ("delta", "1"), ("metric", "other"), ("encryption_path", "numeric"),
        ("score_points", "nan"), ("dataset", "other"), ("upload_bytes", "-1"),
        ("rounds", "2.2"), ("seed", "01"), ("seconds", "inf"), ("record_hash", "bad"),
        ("selection_time", "2000-01-01T00:01:00Z"), ("selection_time", "2000-01-01T00:00:00"),
        ("first_test_access_time", "2000-01-01T00:01:00-00:00"), ("noise_rule", "unknown"),
        ("validation_manifest_hash", fixture[0]["train_manifest_hash"]),
        ("encryption_path", " off "), ("test_manifest_hash", digest(7)),
    ]:
        bad.append([dict(fixture[0], **{field: value})] + fixture[1:])
    for field in COMMON + FOLD + ["allocation_rule"]:
        value = digest("changed") if field.endswith("_hash") else "4"
        bad.append([dict(r, **{field: value}) if i < 2 else r for i, r in enumerate(fixture)])
    bad.append([dict(r, test_manifest_hash=fixture[4]["test_manifest_hash"]) if i < 4 else r
                for i, r in enumerate(fixture)])
    # Each run separately passes, but one condition accessed the fold before its partners froze.
    bad.append([dict(fixture[0], selection_time="1999-12-31T23:58:00Z",
                     first_test_access_time="1999-12-31T23:59:00Z")] + fixture[1:])
    bad.append([dict(r, allocation_rule="same") for r in fixture])
    for i, rows in enumerate(bad):
        try:
            inspect(rows)
        except ValueError:
            continue
        raise AssertionError(f"Negative fixture {i} passed")
    print(f"PASS paired summaries, three task labels, single-seed handling and {len(bad)} rejection checks")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        if not __debug__:
            sys.exit("Enable assertions before running tests")
        test()
    elif len(sys.argv) == 2:
        with open(sys.argv[1], newline="", encoding="utf-8") as f:
            source = csv.DictReader(f)
            require(source.fieldnames == FIELDS, "Incorrect evidence header")
            print(json.dumps(inspect(source), indent=2, allow_nan=False))
    else:
        sys.exit("Usage: python3 tools/paired.py --test | evidence.csv")
