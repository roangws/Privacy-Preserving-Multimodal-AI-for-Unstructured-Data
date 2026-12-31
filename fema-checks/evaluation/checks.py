"""Exact metric and five-fold source-partition checks. No external data access."""
from collections import Counter
from fractions import Fraction


def require(test, message):
    if not test:
        raise ValueError(message)


def multilabel(truth, decisions):
    require(len(truth) > 0 and len(truth) == len(decisions), "Missing rows")
    width = len(truth[0])
    require(width > 0, "No labels")
    pairs = list(zip(truth, decisions))
    for pair in pairs:
        for row in pair:
            require(len(row) == width and all(type(v) is int and v in (0, 1) for v in row),
                    "Expected equal-width binary rows")
    counts = Counter((y, p) for row, pred in pairs for y, p in zip(row, pred))
    tp, fp, fn = counts[1, 1], counts[0, 1], counts[1, 0]
    denominator = 2 * tp + fp + fn
    exact = sum(tuple(row) == tuple(pred) for row, pred in pairs)
    return {"exact_match": Fraction(exact, len(truth)),
            "entry_agreement": Fraction(tp + counts[0, 0], width * len(truth)),
            "micro_f1": Fraction(2 * tp, denominator) if denominator else None,
            "tp": tp, "fp": fp, "fn": fn}


def single_label(truth, decisions, classes):
    require(len(truth) > 0 and len(truth) == len(decisions), "Missing rows")
    require(len(classes) > 0 and len(set(classes)) == len(classes), "Invalid vocabulary")
    support = Counter(truth)
    require(set(support).union(decisions) <= set(classes), "Unknown class")
    hits = Counter(y for y, p in zip(truth, decisions) if y == p)
    recall = None
    if all(support[c] for c in classes):
        recall = sum(Fraction(hits[c], support[c]) for c in classes) / len(classes)
    return {"top_one": Fraction(sum(hits.values()), len(truth)), "mean_recall": recall}


def partitions(inventory, assignments):
    """Check (fold, row_id, role) triples against a fixed row_id -> source map."""
    require(bool(inventory) and all(isinstance(v, str) and v and v == v.strip()
                                   for pair in inventory.items() for v in pair),
            "Expected nonempty row and source identifiers")
    seen = {fold: set() for fold in range(1, 6)}
    source_roles = {fold: {} for fold in seen}
    test_count = Counter()
    roles = {"fit", "validation", "test"}
    for fold, row, role in assignments:
        require(type(fold) is int and fold in seen and role in roles, "Unexpected fold or role")
        require(row in inventory and row not in seen[fold], "Unknown or repeated row")
        seen[fold].add(row)
        source = inventory[row]
        require(source_roles[fold].setdefault(source, role) == role, "Source split between roles")
        if role == "test":
            test_count[row] += 1
    for fold in seen:
        require(seen[fold] == set(inventory), "Incomplete fold")
        require(set(source_roles[fold].values()) == roles, "Empty partition")
    require(all(test_count[r] == 1 for r in inventory), "Incorrect test coverage")
    return {"folds": len(seen), "rows": len(inventory), "sources": len(set(inventory.values())),
            "test_appearances": sum(test_count.values())}
