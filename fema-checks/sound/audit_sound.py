"""Offline audit and assembly of aggregate VGGSound counts. See PLAN.md."""
from pathlib import Path
import argparse
import csv
from fractions import Fraction
import io
import itertools
import json
import math
import statistics

ROOT = Path(__file__).resolve().parent
ARMS = "centralized split clipped adaptive_clear adaptive uniform fixed audio_only video_only".split()
FOLDS = range(1, 6)
SEEDS = range(84001, 84004)
GRID = set(itertools.product(FOLDS, SEEDS, ARMS))
FIELDS = ("arm top1 macro pooled_top1 adaptive_minus_arm paired_fold_sd "
          "gap1 gap2 gap3 gap4 gap5 clip_count changed decisions encrypted_steps max_error").split()


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row["fold"]), int(row["seed"]), row["arm"]


def validate(rows, details, selection):
    fits = {key(r):r for r in rows}
    require(len(rows) == len(fits) and set(fits) == GRID, "grid")
    require(selection["training_clips"] == 9258 and selection["source_videos"] == 7576 and
            selection["excluded_cross_split_clips"] == 0, "training sources")
    require(selection["retained"] == 7049 and selection["classes"] == 223 and
            selection["source_videos"] - sum(selection[k] for k in
              ("duplicate_sources", "conflicting_sources", "rare_sources")) == 7049, "filter")
    support, scores, hits = {}, {}, {}
    require(len(details) == len(GRID) * 223, "support coverage")
    for r in details:
        k = key(r)
        j, n, correct = (int(r[x]) for x in ("column", "support", "correct"))
        require(k in GRID and 1 <= j <= 223 and n >= 2 and 0 <= correct <= n, "class counts")
        require(support.setdefault((k[0], j), n) == n, "paired class support")
        require(j not in hits.setdefault(k, {}), "duplicate class")
        hits[k][j] = correct
    for j in range(1, 224):
        vals = [support[f, j] for f in FOLDS]
        require(max(vals)-min(vals) <= 1 and sum(vals) >= 10, "stratification")
    require(sum(support.values()) == 7049, "out-of-fold count")
    for k, r in fits.items():
        f, s, arm = k
        n = sum(support[f, j] for j in hits[k])
        correct = sum(hits[k].values())
        require(n == int(r["n"]) == selection[f"fold_{f}"] and correct == int(r["correct"]), "totals")
        top = Fraction(100 * correct, n)
        macro = statistics.mean(Fraction(100*c, support[f, j]) for j, c in hits[k].items())
        require(abs(float(top)-float(r["top1"])) < 1e-9 and
                abs(float(macro)-float(r["macro"])) < 1e-9, "metrics")
        scores[k] = top, macro
        require(int(r["steps"]) == 24 and 0 <= int(r["clipped"]) <= 720 and
                0 < float(r["seconds"]) < 240, "work")
        u, d = int(r["upload_bytes"]), int(r["reply_bytes"])
        err, count = float(r["sum_error"]), int(r["encrypted_steps"])
        if arm in ARMS[4:]:
            require(count == 24 and u > d > 0 and 0 <= err < 1e-5, "encrypted path")
            require(9.5 < u / d < 10.5 and d > 24*2*300000, "three blocks")
        else:
            require(count == u == d == err == 0, "clear path")
        if arm == "adaptive":
            delta = sum(abs(v-hits[f, s, "adaptive_clear"][j]) for j,v in hits[k].items())
            require(delta <= int(r["changed"]) <= n, "disagreement")
        else:
            require(r["changed"] == "", "unexpected disagreement")
    return scores


def render(rows, details, selection):
    scores = validate(rows, details, selection)
    mean = statistics.mean
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    for a in ARMS:
        subset = [r for r in rows if r["arm"] == a]
        def series(arm, i):
            return [mean(scores[f,s,arm][i] for s in SEEDS) for f in FOLDS]
        gaps = [v-w for v,w in zip(series("adaptive", 0), series(a, 0))]
        n = sum(int(r["n"]) for r in subset)
        pooled = 100 * sum(int(r["correct"]) for r in subset) / n
        vals = [mean(series(a, 0)), mean(series(a, 1)), pooled, mean(gaps),
                statistics.stdev(gaps), *gaps]
        changed = sum(int(r["changed"]) for r in subset) if a == "adaptive" else ""
        writer.writerow([a, *[f"{float(v):.8f}" for v in vals], sum(int(r["clipped"]) for r in subset),
                         changed, n, sum(int(r["encrypted_steps"]) for r in subset),
                         max(float(r["sum_error"]) for r in subset)])
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assemble", type=Path)
    args = parser.parse_args()
    folder = args.assemble or ROOT
    selection = json.loads((folder/"selection.json").read_text())
    if args.assemble:
        for tag in ("fits", "support"):
            all_rows = [r for f in FOLDS for r in read(folder/f"{tag}-{f}.csv")]
            with (folder/f"{tag}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(all_rows)
    rows, details = (read(folder/f"{tag}.csv") for tag in ("fits", "support"))
    output = render(rows, details, selection)
    require(output == render(rows[::-1], details[::-1], selection), "row order")
    invalid = [(rows[:-1], details), (rows+rows[:1], details), (rows, details[:-1]),
               (rows, details[1:]+details[1:2])]
    for k, v in (("top1","nan"),("seed","1"),("macro","-1"),("n","1"),
                 ("encrypted_steps","24"),("steps","0"),("sum_error","1")):
        invalid.append(([dict(rows[0], **{k:v})]+rows[1:], details))
    for rr, dd in invalid:
        try:
            validate(rr, dd, selection)
        except ValueError:
            continue
        raise ValueError("negative control")
    if args.assemble:
        with (folder/"summary.csv").open("x") as stream:
            stream.write(output)
    require((folder/"summary.csv").read_bytes() == output.encode(), "summary")
    print(f"PASS VGGSound {len(rows)} fits, {len(details)} class rows, {len(invalid)} rejections")


if __name__ == "__main__":
    main()
