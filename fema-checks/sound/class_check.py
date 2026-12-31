"""Fixed-prediction sensitivity to sound class frequency and scoring weights."""
from fractions import Fraction as Q
from statistics import mean
import csv
import io
import json
import sys

from audit_sound import ROOT, FOLDS, SEEDS, read, require, validate

CLASSES = range(1, 224)
ARMS = ("adaptive", "centralized", "uniform", "fixed", "audio_only", "video_only")


def calculate():
    details = read(ROOT / "support.csv")
    original = validate(read(ROOT / "fits.csv"), details, json.loads((ROOT / "selection.json").read_text()))
    reference = {r["arm"]: r for r in read(ROOT / "summary.csv")}
    n, hits, fit_hits = {}, {}, {}
    for r in details:
        f, j, a = int(r["fold"]), int(r["column"]), r["arm"]
        n[f, j] = int(r["support"])
        fit_hits[f, int(r["seed"]), j, a] = int(r["correct"])
        hits[f, j, a] = hits.get((f, j, a), 0) + int(r["correct"])
    size = {j: sum(n[f, j] for f in FOLDS) for j in CLASSES}
    groups = {"all": list(CLASSES), "10-19": [], "20-39": [], "40+": []}
    for j, k in size.items():
        groups["10-19" if k < 20 else "20-39" if k < 40 else "40+"].append(j)
    require(sum(size.values()) == 7049 and min(size.values()) >= 10, "eligibility")
    require(sorted(groups["10-19"] + groups["20-39"] + groups["40+"]) == list(CLASSES), "coverage")
    total = {f: sum(n[f, j] for j in CLASSES) for f in FOLDS}
    require(all(total[f] == 1410 - int(f == 5) for f in FOLDS), "split counts")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("group classes sources arm top1 macro adaptive_minus_top1 adaptive_minus_macro "
                     "class_wins class_ties class_losses top1_pair_wins top1_pair_ties top1_pair_losses omit_top1_min omit_top1_max "
                     "omit_macro_min omit_macro_max").split())

    def points(x):
        return f"{float(x):.8f}"

    def correct(f, j, arm):
        return Q(hits[f, j, arm], len(SEEDS))

    def recall(j, arm):
        return mean(100 * correct(f, j, arm) / n[f, j] for f in FOLDS)

    class_scores = {(j, arm): recall(j, arm) for j in CLASSES for arm in ARMS}
    for name, ids in groups.items():
        require(bool(ids), "empty stratum")
        supports = {f: sum(n[f, j] for j in ids) for f in FOLDS}
        require(sum(supports.values()) == sum(size[j] for j in ids), "stratum count")
        sums = {(f, a): sum(correct(f, j, a) for j in ids) for f in FOLDS for a in ARMS}
        top = {a: mean(100 * sums[f, a] / supports[f] for f in FOLDS) for a in ARMS}
        for a in ARMS:
            macro = mean(class_scores[j, a] for j in ids)
            diff = {j: class_scores[j, "adaptive"] - class_scores[j, a] for j in ids}
            gap = top["adaptive"] - top[a]
            wins = sum(v > 0 for v in diff.values())
            ties = sum(v == 0 for v in diff.values())
            # Post hoc direction check. Denominators match within every pair.
            paired = [sum(fit_hits[f, s, j, "adaptive"] - fit_hits[f, s, j, a] for j in ids)
                      for f in FOLDS for s in SEEDS]
            pair_counts = (sum(v > 0 for v in paired), paired.count(0), sum(v < 0 for v in paired))
            omit = [""] * 4
            if name == "all":
                for metric, value, idx in [("top1", top[a], 0), ("macro", macro, 1)]:
                    check = mean(original[f, s, a][idx] for f in FOLDS for s in SEEDS)
                    require(value == check and reference[a][metric] == points(value), "full score")
                reduced = [mean(100 * (sums[f, "adaptive"] - sums[f, a]
                                       - correct(f, j, "adaptive") + correct(f, j, a))
                                / (supports[f] - n[f, j]) for f in FOLDS) for j in ids]
                recall_sum = sum(diff.values())
                reduced_macro = [(recall_sum - diff[j]) / (len(ids)-1) for j in ids]
                require(mean(reduced_macro) == mean(diff.values()), "omission identity")
                omit = list(map(points, (min(reduced), max(reduced), min(reduced_macro), max(reduced_macro))))
            writer.writerow([name, len(ids), sum(supports.values()), a, points(top[a]), points(macro),
                             points(gap), points(mean(diff.values())), wins, ties, len(ids)-wins-ties, *pair_counts, *omit])
    return out.getvalue().encode()


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--write"]), "expected no arguments or --write")
    path = ROOT / "class-check.csv"
    data = calculate()
    if sys.argv[1:]:
        with path.open("xb") as stream:
            stream.write(data)
    require(data == path.read_bytes(), "class results")
    print("PASS 223 omissions, 3 frequency groups, 5 paired contrasts and 2 scoring rules")
