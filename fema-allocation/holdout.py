"""Select only official test sources from the pinned VGGSound shard, in private storage."""
import argparse, base64, csv, hashlib, io, json, zlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def check(ok, name):
    if not ok:
        raise ValueError(name)


def vector(r, field):
    raw = base64.b64decode(r[field]["$binary"]["base64"], validate=True)
    v = np.load(io.BytesIO(zlib.decompress(raw)), allow_pickle=False)
    check(v.shape == (768,) and v.dtype == np.float32 and np.isfinite(v).all() and v.any(), "feature")
    return v


def build(samples, labels, cache, dest):
    check(hashlib.sha256(samples.read_bytes()).hexdigest() == "d4276518a13fa4041a25e27482794a9fe0754fe647b1ab5db2a5ec1d4ce42fc9", "sample hash")
    check(hashlib.sha256(labels.read_bytes()).hexdigest() == "c1816c00a237afa4994e873e88f56bac206cbb285fddb05c564184b9c3d6e6ce", "label hash")
    official, excluded = defaultdict(list), set()
    with labels.open(newline="") as file:
        for key, sec, name, split in csv.reader(file):
            if split == "test":
                official[key, int(sec)].append(name)
            else:
                excluded.add(key)
    with np.load(cache, allow_pickle=False) as z:
        names = z["names"].tolist()
        check(len(names) == 223 and len(z["source"]) == 7049, "reference")
        excluded.update(z["source"])
        seen = [{v.tobytes() for v in z[k]} for k in ("audio", "video")]
    sources = defaultdict(list)
    records = json.loads(samples.read_bytes())["samples"]
    excluded.update(r["youtube_id"] for r in records if r["split"] != "test")
    count = Counter()
    for r in records:
        if r["split"] == "test":
            count["test_clips"] += 1
            sources[r["youtube_id"]].append(r)
    count["test_sources"] = len(sources)
    check(count["test_clips"] == 742, "change in test split")
    kept = []
    for key, group in sorted(sources.items()):
        if key in excluded:
            count["cross_split"] += 1
            continue
        group.sort(key=lambda r: r["start_sec"])
        label = group[0]["ground_truth"]["label"]
        if any(r["ground_truth"]["label"] != label or official[key, r["start_sec"]] != [label] for r in group):
            count["mismatch"] += 1
            continue
        if label not in names:
            count["unsupported"] += 1
            continue
        try:
            a, b = [vector(group[0], k) for k in ("eg2_audio", "eg2_video")]
        except (KeyError, ValueError, zlib.error):
            count["invalid"] += 1
            continue
        if a.tobytes() in seen[0] or b.tobytes() in seen[1]:
            count["duplicate_vector"] += 1
            continue
        seen[0].add(a.tobytes())
        seen[1].add(b.tobytes())
        kept.append((key, a, b, names.index(label)))
    check(kept and len(kept) + sum(count[k] for k in ("cross_split","mismatch","unsupported","invalid","duplicate_vector")) == len(sources), "coverage")
    keys, a, b, y = map(np.asarray, zip(*kept))
    check(set(keys).isdisjoint(excluded) and len(set(keys)) == len(keys), "source leakage")
    count.update(retained=len(y), represented_classes=len(set(y)))
    with dest.open("xb") as stream:
        np.savez(stream, audio=a, video=b, y=y, source=keys)
    print(json.dumps(dict(count), sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("samples", "labels", "cache", "dest"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
