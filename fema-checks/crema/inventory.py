"""Build the private inventory from the exact upstream revision and README exclusions."""

import collections
import hashlib
import json
import pathlib
import re
import subprocess as sp

import numpy as np

P = pathlib.Path
REV = "1658cd342dff90010aa843eaeebd53610a08b1dc"


def git(*args):
    return sp.check_output(["git", "-C", "source", *args]).decode().strip()


def main():
    assert __debug__ and git("rev-parse", "HEAD") == REV
    bad = set(re.findall(r"^- (\w+)\.flv - ", git("show", "HEAD:README.md"), re.M))
    assert len(bad) == 4, "Upstream video exclusion list"
    pairs = collections.defaultdict(dict)
    for row in git("lfs", "ls-files", "--long", "HEAD").splitlines():
        sha, flag, name = row.split(maxsplit=2)
        if name.startswith(("AudioWAV/", "VideoFlash/")):
            k = P(name).stem
            pairs[k][P(name).suffix[1:]] = [name, sha]
    assert len(pairs) == 7442 and all(set(v) == {"wav", "flv"} for v in pairs.values())
    bysha = collections.defaultdict(list)
    for k, items in pairs.items():
        for name, sha in items.values():
            bysha[sha].append(k)
    collisions = [lst for lst in bysha.values() if len(lst) > 1]
    assert len(collisions) == 3 and all(
        len(g) == 2
        and len({x.split("_")[0] for x in g}) == 1
        and len({x.split("_")[2] for x in g}) == 2
        for g in collisions
    )
    excluded = bad.union(*collisions)
    assert len(excluded) == 10 and excluded <= pairs.keys()
    actors = sorted({k.split("_")[0] for k in pairs})
    np.random.default_rng(94120).shuffle(actors)
    group = {a: i % 5 for i, a in enumerate(actors)}
    assert len(group) == 91
    rows = [
        dict(key=k, files=pairs[k], fold=group[k.split("_")[0]], label=k.split("_")[2])
        for k in sorted(set(pairs) - excluded)
    ]
    for i in range(5):
        part = [r for r in rows if r["fold"] == i]
        print(
            i,
            len(part),
            len({r["key"].split("_")[0] for r in part}),
            dict(collections.Counter(r["label"] for r in part)),
        )
        assert len(set(r["label"] for r in part)) == 6
    P("manifest.json").write_text(json.dumps(rows, sort_keys=True))
    print(
        "eligible",
        len(rows),
        "actors",
        len(group),
        "manifest",
        hashlib.sha256(P("manifest.json").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
