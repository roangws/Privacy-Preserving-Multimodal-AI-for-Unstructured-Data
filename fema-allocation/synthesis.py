"""Reconstruct the two FEMA sound tables offline. No source media or training."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def one(data, **filters):
    result, = [r for r in data if all(r[k] == v for k, v in filters.items())]
    return result


def require(ok, label):
    if not ok:
        raise ValueError(label)


def noise_table():
    scores = rows("sound-noise/results/accuracy.csv")
    pairs = rows("sound-noise/results/contrasts.csv")
    prior = rows("results/contrasts.csv")
    values = {r["arm"]: float(r["mean_accuracy_pct"]) for r in scores if r["view"] == "external"}
    for rule in ("adaptive", "corrected"):
        r = one(prior, task="sound", view="external", left="10-clean-" + rule, right="10-clean-equal")
        require(int(r["starts"]) == 20 and float(r["low95"]) < 0 < float(r["high95"]), rule)
        for key, field in [(rule, "mean_left"), ("equal", "mean_right")]:
            if key in values:
                require(abs(values[key] - float(r[field])) < 1e-6, key)
            values[key] = float(r[field])
    for left, right in [("adaptive", "equal"), ("encrypted_zero", "adaptive"),
                        ("clipped", "encrypted_zero"), ("central", "clipped")]:
        r = one(pairs, view="external", left=left, right=right)
        require(abs(values[left] - values[right] - float(r["difference_pp"])) < 2e-6, left)
        require(sum(int(r[k]) for k in ("wins", "ties", "losses")) == 20, "paired starts")
    table = [["condition", "mean_accuracy_pct"]]
    for key, title in [
        ("equal", "Equal allocation"), ("adaptive", "Adaptive allocation"),
        ("corrected", "Corrected allocation"), ("constant", "Most frequent calibration label"),
        ("encrypted_zero", "Clipped, encrypted, no noise"), ("clipped", "Clipped, direct, no noise"),
        ("central", "Unclipped, direct, no noise")
    ]:
        table.append([title, f"{values[key]:.3f}"])
    return table


def frozen_table():
    data = json.loads((ROOT / "fusion/counts.json").read_text())
    selection = json.loads((ROOT / "selection.json").read_text())
    n = data["test"]
    require(n == selection["retained"] == selection["test_sources"] - selection["unsupported"] == 548,
            "test sources")
    require(data["represented"] == selection["represented_classes"] == 202 and data["outputs"] == 223,
            "class coverage")
    tests = rows("fusion/paired.csv")
    comparison = rows("distributed/paired.csv")
    table = [["rule", "correct", "accuracy_pct", "holm_p_vs_video"]]
    for key, title in [
        ("audio", "Audio alone"), ("video", "Video alone"), ("equal", "Equal mixture"),
        ("private", "Learned mixture"), ("confidence", "Confidence rule"),
        ("dominant", "90% video"), ("joint", "Joint vector")
    ]:
        count = data["scores"][key]["correct"]
        p = ""
        if key in data["pairs"]["video"]:
            r = one(tests, method=key, reference="video")
            require(count == int(r["correct"]) == data["scores"]["video"]["correct"]
                    + int(r["gains"]) - int(r["losses"]), key)
            p = f"{float(r['p_holm']):.4f}"
        else:
            r = one(comparison, readout="fusion" if key == "private" else key)
            require(count == int(r["correct"]), key)
        table.append([title, count, f"{100 * count / n:.2f}", p])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also replay allocation and covariance with NumPy")
    parser.add_argument("--export", action="store_true", help="create missing table files without replacing any")
    args = parser.parse_args()
    commands = [["sound-noise/replay.py"], ["sound-ladder/replay.py", "--through", "zero"],
                ["head-only/replay.py"], ["fusion/replay.py"]]
    if args.full:
        commands.extend([["replay.py", "results"], ["distributed/replay.py"]])
    for command in commands:
        subprocess.run([sys.executable, "-B", *command], cwd=ROOT, check=True)
    costs = rows("distributed/accounting.csv")
    for i in range(1, 6):
        group = [r for r in costs if r["rotation"] == str(i)]
        subtotal = sum(float(r["rho"]) for r in group if r["term"] != "subtotal_upper")
        require(math.isclose(subtotal, float(one(group, term="subtotal_upper")["rho"]), abs_tol=1e-8),
                "historical subtotal")
    for name, table in [("sound-controls.csv", noise_table()), ("frozen-scores.csv", frozen_table())]:
        output = io.StringIO()
        csv.writer(output, lineterminator="\n").writerows(table)
        target = ROOT / name
        if args.export and not target.exists():
            with target.open("x", newline="", encoding="utf-8") as f:
                f.write(output.getvalue())
        require(target.read_text(encoding="utf-8") == output.getvalue(), name)
    print("PASS both sound tables, paired contrasts, coverage and conditional subtotals")


if __name__ == "__main__":
    main()
