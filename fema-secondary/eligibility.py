"""Rebuild label counts and same-label swap eligibility from authorized caches.

Run with Python 3.12 and NumPy. This script reads the caches without writing
examples, model inputs, labels or identifiers. It does not fit a model.
"""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluation_groups(movie, sound):
    # Reconstruct the retained movie rows in the original order. Exact byte
    # matches are excluded before a row can update any of the three sets.
    with np.load(movie, allow_pickle=False) as source:
        ids, plots, posters, targets = (
            source[k][:15552] for k in ("imdb_ids", "features", "vgg_features", "genres")
        )
        require(targets.shape == (15552, 23), "movie target layout")
        require(np.isin(targets, (0, 1)).all(), "movie label domain")
        for matrix in (plots, posters):
            require(np.isfinite(matrix).all() and matrix.any(axis=1).all(), "invalid feature")
        kept = []
        seen = [set(), set(), set()]
        for i in np.random.default_rng(481628).permutation(15552):
            keys = [a[i].tobytes() for a in (ids, plots, posters)]
            if any(k in bucket for k, bucket in zip(keys, seen, strict=True)):
                continue
            for k, bucket in zip(keys, seen, strict=True):
                bucket.add(k)
            kept.append(i)
        require(len(kept) == 15519, "movie cohort")
        yield "movie", 1, np.split(targets[kept], [11000, 13000])

    with np.load(sound, allow_pickle=False) as source:
        y, folds = source["y"], source["folds"]
        require(y.shape == folds.shape == (7049,), "sound layout")
        require(len(set(source["source"])) == 7049, "sound sources")
        require(set(y) == set(range(223)) and set(folds) == set(range(5)), "sound domains")
        for i in range(5):
            test = folds == i
            cal = folds == (i + 1) % 5
            yield "sound", i + 1, (y[~(test | cal)], y[cal], y[test])


def verify(groups):
    reference = {}
    with (HERE.parent / "fema-comparison/labels.csv").open() as f:
        for row in csv.DictReader(f):
            if row["task"] == "emotion":
                continue
            key = row["task"], int(row["fold"]), row["role"], int(row["label"])
            require(key not in reference, "duplicate label row")
            reference[key] = int(row["examples"]), int(row["positive"])
    require(len(reference) == 3414, "incomplete label table")
    eligible = {}
    for task, fold, sets in groups:
        for role, y in zip(("fit", "calibration", "evaluation"), sets, strict=True):
            counts = y.sum(0) if task == "movie" else np.bincount(y, minlength=223)
            for i, count in enumerate(counts, 1):
                expected = reference.pop((task, fold, role, i), None)
                require(expected == (len(y), int(count)), "role or class count mismatch")
        test = sets[2]
        # Use full vectors for multi-label movies. A shared individual genre
        # does not imply that the pair carries the same target.
        freq = Counter(tuple(np.atleast_1d(row)) for row in test)
        count = sum(n for n in freq.values() if n > 1)
        eligible[task, fold] = count
        print(task, fold, "test", len(test), "eligible", count, "excluded", len(test) - count)

    require(not reference and len(eligible) == 6, "missing evaluation group")
    runs = set()
    with gzip.open(HERE / "results/records.jsonl.gz", "rt") as src:
        for row in map(json.loads, src):
            key = row["task"], row["fold"]
            require(key in eligible and row["eligible"] == eligible[key], "swap denominator")
            unit = key, row["seed"]
            require(unit not in runs, "duplicate run")
            runs.add(unit)
    require(Counter(k for k, _ in runs) == {k: 10 for k in eligible}, "incomplete runs")
    print("PASS 3,414 label counts and 60 swap denominators")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie_cache", type=Path)
    parser.add_argument("sound_cache", type=Path)
    args = parser.parse_args()
    verify(evaluation_groups(args.movie_cache, args.sound_cache))
