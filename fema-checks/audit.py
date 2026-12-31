"""Rebuild the public CSV views from saved diagnostics and in-memory tests."""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

from verify import load, summarize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def require(value, label):
    if not value:
        raise ValueError(label)


def execute(folder, *args):
    result = subprocess.run([sys.executable, "-B", *args], cwd=ROOT / folder,
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(result.stderr + result.stdout)
    return (result.stdout + result.stderr).strip()


def table(columns, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns.split())
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def views():
    records = load(ROOT / "measurements.jsonl")
    require(summarize(records) == (ROOT / "RESULTS.md").read_text(), "Aggregation report mismatch")
    require("Ran 6 tests" in execute(".", "-m", "unittest", "-q", "test_verify.py"),
            "Unexpected aggregation test count")
    require("PASS" in execute("accounting", "verify.py"), "Accounting verification")
    require("PASS" in execute("evaluation", "run.py", "--verify"), "Scoring verification")
    integrated = ast.literal_eval(execute("integration", "verify_integration.py"))
    require(integrated["rounds"] == 144 and integrated["decision_differences"] == 0,
            "Unexpected integration result in archived data")
    require("OK" in execute("integration", "test_verify.py"), "Integration controls")
    real = execute("real", "report.py")
    require("small " in real and "large " in real, "Both real samples required")
    print("PASS real-feature summaries for both samples")
    replay = execute("real", "audit_replay.py")
    require("PASS 175 fits" in replay, "Replay audit")
    print(replay)
    fresh = execute("real", "audit_fresh.py")
    require("PASS 280 fits" in fresh, "Reserved sample")
    print(fresh)
    screen = execute("real", "audit_similarity.py")
    require("PASS 528 similarity rows" in screen, "Feature similarity screen")
    print(screen)
    require("2541 count controls and 15 deletion bounds" in execute("real","bounds.py"),
            "Fixed prediction sensitivity")
    print("PASS fixed prediction sensitivity")
    projection = execute("real", "audit_projection.py")
    require("PASS 22 synthetic projections" in projection, "Synthetic preprocessing controls")
    print(projection)
    selection = execute("real", "audit_selection.py")
    require("PASS 3625 synthetic selections and 32625 candidate scores" in selection, "Threshold audit")
    print(selection)
    ledger = execute("real", "reconcile.py")
    require("725 fits, 9120 recorded steps, 1800 inferred steps, 14 rejections" in ledger,
            "Fit reconciliation")
    print(ledger)
    stability = execute("real", "stability.py")
    require("12 paired contrasts, 8 overlapping streams, 11 rejections" in stability,
            "Paired sensitivity")
    print(stability)
    timing = execute("real", "audit_timing.py")
    require("80 synthetic timing pairs, 4 crossed conditions, 15 rejections" in timing,
            "Fixed-work timing")
    print(timing)
    sound = execute("sound", "audit_sound.py")
    require("135 fits, 30105 class rows, 11 rejections" in sound, "VGGSound checks")
    print(sound)
    crema = execute("crema", "verify_summary.py")
    require("PASS 105 confusion matrices, all 7 summaries and 35 fold differences" in crema,
            "CREMA-D aggregate checks")
    print(crema)
    frequency = execute("sound", "class_check.py")
    require("223 omissions, 3 frequency groups" in frequency, "class checks")
    print(frequency)
    rebuilt = execute("rebuild", "audit_rebuild.py")
    require("180 fits, 3360 Gaussian steps, 20 rejections" in rebuilt, "rebuild")
    print(rebuilt)
    initialized = execute("rebuild", "audit_start.py")
    require("100 calibration comparisons, 240 Gaussian steps, 5 rejections" in initialized, "initial model")
    print(initialized)
    ranks = execute("rebuild", "rank_pairs.py")
    require("38 rank and utility contrasts, 10 rejections" in ranks, "pairwise ranking")
    print(ranks)
    payloads = execute("rebuild", "payload.py")
    require("140 encrypted fits, 2560 steps, 40 schedule pairs, 7 rejections" in payloads, "payload directions")
    print(payloads)
    future = execute("rebuild","release_check.py")
    require("prospective schedule only, 10 roles, 26 rejections" in future,"prospective plan")
    print(future)
    with (ROOT/"rebuild/projection-check.csv").open(newline="") as stream:
        roles=list(csv.DictReader(stream))
    require(len(roles)==6, "replacement layouts")
    for i,row in enumerate(roles):
        sizes=(int(row["fitting"]),int(row["calibration"]),int(row["evaluation"]))
        expected=(11000,2000,2519) if not i else (4229+int(i>=4),1410-int(i==4),1410-int(i==5))
        require((row["task"],int(row["layout"]),sizes)==("sound" if i else "movie",i or 1,expected),
                "replacement split")
        require([int(row[k]) for k in ("substitutions","unrelated_clients","calibration_affected",
                                       "evaluation_affected")]==[10,0,10,0], "replacement results")
        require(0<float(row["largest_client_change"])<=float(row["limit"])==.5 and
                abs(float(row["largest_client_change"])-float(row["largest_pooled_change"]))<1e-9,
                "gradient sum bound")
    print("PASS recorded synthetic replacement controls across 6 layouts")
    fixture = execute("sound", "iemocap_fixture.py")
    require("5 rotations, 12 rejections" in fixture, "Synthetic session checks")
    with (ROOT / 'sound/iemocap-checks.csv').open() as stream:
        records_session = list(csv.reader(stream))
        require(len(records_session) == 2 and records_session[1] == "360 300 60 5 12 1 9 120".split(),
                "Synthetic session test record")
    print(fixture)
    primary = execute("comparison", "primary.py", "--test")
    paired = execute("comparison", "paired.py", "--test")
    require("20 rejections" in primary and "44 rejection checks" in paired, "Comparison checks")
    print(primary)
    print(paired)
    metrics = json.loads((ROOT / "evaluation/diagnostics.json").read_text())
    account = json.loads((ROOT / "accounting/diagnostics.json").read_text())
    fields = "seed length blocks input_bytes upload_bytes reply_bytes clear_sum_ns coordinator_ns encrypted_path_ns max_abs relative_l2"
    exports = {"aggregation.csv": table(fields, ([r[k] for k in fields.split()] for r in records[1:]))}
    curves = []
    for name, result in account["curves"].items():
        for order, full, partial in zip(account["orders"], result["complete"], result["omission_control"]):
            curves.append([name, order, full, partial, full - partial])
    exports["accounting.csv"] = table("schedule order complete_bound omitted_query_bound difference", curves)
    scores = []
    for task, keys in [("multilabel", ["exact_match", "entry_agreement", "micro_f1"]),
                       ("single_label", ["top_one", "mean_recall"])]:
        for metric in keys:
            numerator, denominator = map(int, metrics[task][metric].split("/"))
            scores.append([task, metric, numerator, denominator, numerator / denominator])
    exports["scores.csv"] = table("fixture metric reduced_numerator reduced_denominator fraction", scores)
    rejected = sum(r["invalid_traces_rejected"] for r in account["curves"].values())
    exports["checks.csv"] = table("scope check count unit result source", [
        ["synthetic", "integration", integrated["rounds"], "rounds within numerical tolerance", "pass", "integration/rounds.csv"],
        ["synthetic", "primary_comparison", 20, "invalid inputs rejected", "pass", "comparison/primary.py"],
        ["synthetic", "allocation_comparison", 44, "invalid inputs rejected", "pass", "comparison/paired.py"],
        ["synthetic", "scoring", metrics["invalid_score_inputs_rejected"], "invalid inputs rejected", "pass", "evaluation/diagnostics.json"],
        ["synthetic", "partition", metrics["invalid_assignments_rejected"], "invalid inputs rejected", "pass", "evaluation/diagnostics.json"],
        ["synthetic", "release_accounting", len(curves), "schedule-order combinations", "pass", "accounting/diagnostics.json"],
        ["synthetic", "release_validation", rejected, "invalid traces rejected", "pass", "accounting/diagnostics.json"],
        ["synthetic", "encrypted_addition", len(records)-1, "measured sums within tolerance", "pass", "measurements.jsonl"],
        ["synthetic", "addition_verifier", 6, "unit tests", "pass", "test_verify.py"],
    ])
    return exports


def manifest():
    # Ignore any local reruns or data outside the reviewed set.
    included = """
README.md
fema-checks/LOG.md
fema-checks/PROTOCOL.md
fema-checks/README.md
fema-checks/RESULTS.md
fema-checks/accounting/PROTOCOL.md
fema-checks/accounting/README.md
fema-checks/accounting/check.py
fema-checks/accounting/diagnostics.json
fema-checks/accounting/requirements.txt
fema-checks/accounting/verify.py
fema-checks/aggregate.py
fema-checks/audit.py
fema-checks/comparison/README.md
fema-checks/comparison/paired.py
fema-checks/comparison/primary.py
fema-checks/data/README.md
fema-checks/data/accounting.csv
fema-checks/data/aggregation.csv
fema-checks/data/checks.csv
fema-checks/data/scores.csv
fema-checks/evaluation/PROTOCOL.md
fema-checks/evaluation/README.md
fema-checks/evaluation/checks.py
fema-checks/evaluation/diagnostics.json
fema-checks/evaluation/run.py
fema-checks/integration/PROTOCOL.md
fema-checks/integration/README.md
fema-checks/integration/requirements.txt
fema-checks/integration/rounds.csv
fema-checks/integration/run.py
fema-checks/integration/test_verify.py
fema-checks/integration/verify_integration.py
fema-checks/measurements.jsonl
fema-checks/real/ATTRIBUTION.md
fema-checks/real/FRESH.md
fema-checks/real/SIMILARITY.md
fema-checks/real/SCREEN.md
fema-checks/real/BOUNDS.md
fema-checks/real/bounds.py
fema-checks/real/bounds.csv
fema-checks/real/similarity.py
fema-checks/real/audit_similarity.py
fema-checks/real/similarity.csv
fema-checks/real/similarity-summary.csv
fema-checks/real/RESERVED.md
fema-checks/real/audit_fresh.py
fema-checks/real/fresh.py
fema-checks/real/fresh.json
fema-checks/real/fresh.csv
fema-checks/real/fresh-summary.csv
fema-checks/real/REPLAY.md
fema-checks/real/audit_replay.py
fema-checks/real/attribution.py
fema-checks/real/replay.csv
fema-checks/real/genres.csv
fema-checks/real/genre-summary.csv
fema-checks/real/contrasts.csv
fema-checks/real/resampled.csv
fema-checks/real/PROTOCOL.md
fema-checks/real/PROJECTION.md
fema-checks/real/RECONCILIATION.md
fema-checks/real/STABILITY.md
fema-checks/real/TIMING.md
fema-checks/real/timing.py
fema-checks/real/audit_timing.py
fema-checks/real/timing.csv
fema-checks/real/timing-summary.csv
fema-checks/real/stability.csv
fema-checks/real/stability.py
fema-checks/real/reconcile.py
fema-checks/real/reconciliation.csv
fema-checks/real/SELECTION.md
fema-checks/real/SELECTION-RESULTS.md
fema-checks/real/selection.py
fema-checks/real/selection.csv
fema-checks/real/audit_selection.py
fema-checks/real/OBSERVERS.md
fema-checks/real/projection.py
fema-checks/real/projection.csv
fema-checks/real/audit_projection.py
fema-checks/real/REPLICATION.md
fema-checks/real/STRESS.md
fema-checks/real/requirements.txt
fema-checks/real/README.md
fema-checks/real/study.py
fema-checks/real/combine.py
fema-checks/real/report.py
fema-checks/real/small.csv
fema-checks/real/small.json
fema-checks/real/small-summary.csv
fema-checks/real/large.csv
fema-checks/real/large.json
fema-checks/real/large-summary.csv
fema-checks/requirements.txt
fema-checks/rebuild/PROTOCOL.md
fema-checks/rebuild/RELEASE.md
fema-checks/rebuild/release_check.py
fema-checks/rebuild/release-plan.csv
fema-checks/rebuild/PAYLOAD.md
fema-checks/rebuild/payload.py
fema-checks/rebuild/payload.csv
fema-checks/rebuild/PROJECTION.md
fema-checks/rebuild/projection_check.py
fema-checks/rebuild/projection-check.csv
fema-checks/rebuild/RANKS.md
fema-checks/rebuild/rank_pairs.py
fema-checks/rebuild/rank-pairs.csv
fema-checks/rebuild/README.md
fema-checks/rebuild/START.md
fema-checks/rebuild/audit_start.py
fema-checks/rebuild/start-events.csv
fema-checks/rebuild/start-fits.csv
fema-checks/rebuild/start-summary.csv
fema-checks/rebuild/audit_rebuild.py
fema-checks/rebuild/events.csv
fema-checks/rebuild/fits.csv
fema-checks/rebuild/rdp_check.py
fema-checks/rebuild/run.py
fema-checks/rebuild/summary.csv
fema-checks/crema/README.md
fema-checks/crema/audit.py
fema-checks/crema/check_rotations.py
fema-checks/crema/features.py
fema-checks/crema/fetch.py
fema-checks/crema/fit.py
fema-checks/crema/inventory.py
fema-checks/crema/out/fits.csv
fema-checks/crema/out/fold-0.json
fema-checks/crema/out/fold-1.json
fema-checks/crema/out/fold-2.json
fema-checks/crema/out/fold-3.json
fema-checks/crema/out/fold-4.json
fema-checks/crema/out/summary.csv
fema-checks/crema/verify_summary.py
fema-checks/sound/PLAN.md
fema-checks/sound/CLASS-CHECK.md
fema-checks/sound/class_check.py
fema-checks/sound/class-check.csv
fema-checks/sound/iemocap_fixture.py
fema-checks/sound/iemocap-checks.csv
fema-checks/sound/README.md
fema-checks/sound/prepare.py
fema-checks/sound/train.py
fema-checks/sound/audit_sound.py
fema-checks/sound/fits.csv
fema-checks/sound/summary.csv
fema-checks/sound/support.csv
fema-checks/sound/selection.json
fema-checks/test_verify.py
fema-checks/verify.py
""".split()
    files = [ROOT.parent / name for name in included]
    lines = []
    for path in sorted(files):
        require(not path.is_symlink(), "Symlinks are excluded")
        name = path.relative_to(ROOT.parent).as_posix()
        lines.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + name + "\n")
    return "".join(lines).encode("utf-8")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--export"]):
        sys.exit("Use no arguments to verify or --export to rebuild the four views and checksums")
    write = bool(sys.argv[1:])
    checksum = ROOT / "SHA256SUMS"
    if not write:
        require(manifest() == checksum.read_bytes(), "Manifest or file mismatch")
    for name, payload in views().items():
        path = DATA / name
        if write:
            path.write_bytes(payload)
        require(path.read_bytes() == payload, "Inconsistent export " + name)
    if write:
        checksum.write_bytes(manifest())
    print("PASS multi-round integration, aggregation, saved accounting curves, scoring, source groups, comparisons and CSV views")
