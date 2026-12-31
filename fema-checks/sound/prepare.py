"""Prepare a private source-disjoint input file from the two pinned, public inputs."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import zlib
import numpy as np


def check(value, problem):
    if not value:
        raise ValueError(problem)


def digest(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "input hash")


def vector(record, field):
    check(record["split"] == "train" and field in ("eg2_audio", "eg2_video"), "modality")
    compressed = base64.b64decode(record[field]["$binary"]["base64"], validate=True)
    value = np.load(io.BytesIO(zlib.decompress(compressed)), allow_pickle=False)
    check(value.shape == (768,) and value.dtype == np.float32 and
          np.isfinite(value).all() and np.any(value), "feature")
    return value


def prepare(samples, labels, dest):
    digest(samples, "d4276518a13fa4041a25e27482794a9fe0754fe647b1ab5db2a5ec1d4ce42fc9")
    digest(labels, "c1816c00a237afa4994e873e88f56bac206cbb285fddb05c564184b9c3d6e6ce")
    official = defaultdict(list)
    outside = set()
    with labels.open(newline="") as f:
        for key, start, name, split in csv.reader(f):
            if split != "train":
                outside.add(key)
            else:
                official[key, int(start)].append(name)
    by_source = defaultdict(list)
    counts = Counter()
    for r in json.loads(samples.read_bytes())["samples"]:
        if r["split"] != "train":
            continue
        counts["training_clips"] += 1
        key, start = r["youtube_id"], r["start_sec"]
        name = r["ground_truth"]["label"]
        check(official[key, start] == [name], "ambiguous or mismatched training clip")
        if key in outside:
            counts["excluded_cross_split_clips"] += 1
            continue
        by_source[key].append((start, name, vector(r, "eg2_audio"), vector(r, "eg2_video")))
    counts["source_videos"] = len(by_source)
    grouped = defaultdict(list)
    seen_a, seen_v = set(), set()
    for key, records in sorted(by_source.items()):
        if len({r[1] for r in records}) > 1:
            counts["conflicting_sources"] += 1
            continue
        _, label, a, v = min(records, key=lambda t: t[0])
        ha, hv = a.tobytes(), v.tobytes()
        if ha in seen_a or hv in seen_v:
            counts["duplicate_sources"] += 1
            continue
        seen_a.add(ha)
        seen_v.add(hv)
        grouped[label].append((key, a, v))
    rng = np.random.default_rng(81723)
    data = []
    names = []
    for label, items in sorted(grouped.items()):
        if len(items) < 10:
            counts["rare_sources"] += len(items)
            continue
        for i in rng.permutation(len(items)):
            key, a, v = items[i]
            data.append((key, a, v, len(names), len(data) % 5))
        names.append(label)
    counts.update(classes=len(names), retained=len(data), before_support_filter=len(grouped))
    check(len(names) >= 100 and len(data) >= 4000, "coverage")
    keys, a, v, y, folds = map(np.asarray, zip(*data))
    check(len(set(keys)) == len(keys) and set(keys).isdisjoint(outside), "source isolation")
    for x in (a, v):
        check(len({r.tobytes() for r in x}) == len(keys), "repeated vector")
    for f in range(5):
        support = np.bincount(y[folds == f], minlength=len(names))
        check(support.min() >= 2, "class coverage")
        counts["fold_" + str(f+1)] = int(support.sum())
    for name in ("excluded_cross_split_clips", "duplicate_sources", "conflicting_sources"):
        counts.setdefault(name, 0)
    with dest.open("xb") as out:
        np.savez(out, audio=a, video=v, y=y, folds=folds, names=names, source=keys)
    print(json.dumps(dict(counts), sort_keys=True, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("samples", "labels", "destination"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    prepare(args.samples, args.labels, args.destination)
