"""Execute deterministic synthetic fixtures and verify the recorded report."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys

from checks import multilabel, single_label, partitions


def check(ok, name):
    if not ok:
        raise AssertionError(name)


def reject(function, args, expected):
    try:
        function(*args)
    except ValueError as error:
        check(str(error) == expected, f"Wrong rejection reason for {expected}")
        return 1
    raise AssertionError(f"Accepted invalid input for {expected}")


def scores():
    truth = [[1, 1, 0], [0, 1, 0], [1, 0, 1], [0, 0, 1]]
    decisions = [[1, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]
    multi = multilabel(truth, decisions)
    check(multi == dict(exact_match=F(2, 4), entry_agreement=F(9, 12), micro_f1=F(8, 11),
                        tp=4, fp=1, fn=2), "Multilabel hand counts")
    check(multilabel(truth[::-1], decisions[::-1]) == multi, "Multilabel order")
    perfect = multilabel(truth, truth)
    check(all(perfect[k] == 1 for k in ("exact_match", "entry_agreement", "micro_f1")),
          "Perfect multilabel predictions")
    check(multilabel([[0]], [[0]])["micro_f1"] is None, "Undefined micro-F1")
    actual, chosen, vocab = "AAAABBC", "AAAABAA", "ABC"
    single = single_label(actual, chosen, vocab)
    check(single == dict(top_one=F(5, 7), mean_recall=F(1, 2)), "Class hand counts")
    check(single_label(actual[::-1], chosen[::-1], vocab) == single, "Class order")
    check(all(s == 1 for s in single_label(actual, actual, vocab).values()), "Perfect classes")
    check(single_label("AA", "AA", vocab)["mean_recall"] is None, "Absent class")
    invalid = [
        (multilabel, ([], []), "Missing rows"),
        (multilabel, (truth, decisions[:-1]), "Missing rows"),
        (multilabel, ([[]], [[]]), "No labels"),
        (multilabel, (truth, decisions[:-1] + [[1]]), "Expected equal-width binary rows"),
        (multilabel, ([[2]], [[1]]), "Expected equal-width binary rows"),
        (multilabel, ([[0]], [[0.5]]), "Expected equal-width binary rows"),
        (single_label, ("", "", vocab), "Missing rows"),
        (single_label, (actual, chosen[:-1], vocab), "Missing rows"),
        (single_label, (actual, chosen, "AB"), "Unknown class"),
        (single_label, ("A", "D", vocab), "Unknown class"),
        (single_label, (actual, chosen, "ABCC"), "Invalid vocabulary"),
        (single_label, (actual, chosen, ""), "Invalid vocabulary"),
    ]
    return {"multilabel": multi, "single_label": single,
            "invalid_score_inputs_rejected": sum(reject(*case) for case in invalid)}


def groups():
    inventory = {f"r{i}": f"g{i // 2}" for i in range(20)}
    plan = []
    for fold in range(1, 6):
        for i, row in enumerate(inventory):
            offset = (i // 4 - (fold - 1)) % 5
            plan.append((fold, row, {0: "test", 1: "validation"}.get(offset, "fit")))
    counts = partitions(inventory, plan)
    check(counts == dict(folds=5, rows=20, sources=10, test_appearances=20), "Rotation counts")
    check(partitions(inventory, reversed(plan)) == counts, "Assignment order")
    # Swap two rows across all rotations. Row-level exclusivity and coverage survive.
    swap = {"r0": "r4", "r4": "r0"}
    leaked = [(f, swap.get(r, r), role) for f, r, role in plan]
    row_only = partitions({r: r for r in inventory}, leaked)
    check(row_only["test_appearances"] == 20, "Row-only control")
    repeated = plan[:80] + [(5, r, role) for f, r, role in plan if f == 1]
    empty = [(f, r, "fit" if role == "validation" else role) for f, r, role in plan]
    invalid = [
        (leaked, "Source split between roles"),
        (leaked[::-1], "Source split between roles"),
        (plan[1:], "Incomplete fold"),
        (plan[:80], "Incomplete fold"),
        (plan + plan[:1], "Unknown or repeated row"),
        (plan + [(1, "extra", "test")], "Unknown or repeated row"),
        (plan + [(6, "r0", "fit")], "Unexpected fold or role"),
        (plan + [(1, "r0", "other")], "Unexpected fold or role"),
        (empty, "Empty partition"),
        (repeated, "Incorrect test coverage"),
    ]
    return {"rotation": counts, "row_only_missed_split_source": True,
            "invalid_assignments_rejected": sum(reject(partitions, (inventory, a), reason)
                                                for a, reason in invalid)}


def render():
    result = {"scope": "synthetic scoring and partition checks only", **scores(), **groups()}
    return json.dumps(result, default=str, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    report = render()
    if sys.argv[1:] == ["--verify"]:
        check(report == Path(__file__).with_name("diagnostics.json").read_text(), "Saved report")
        print("PASS hand counts, controls, source groups and saved diagnostics")
    elif sys.argv[1:]:
        sys.exit("Use no arguments or --verify")
    else:
        print(report, end="")
