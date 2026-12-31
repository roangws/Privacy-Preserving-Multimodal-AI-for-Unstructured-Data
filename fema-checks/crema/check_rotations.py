"""Read only the private cache. Verify assignments and aggregate eligibility counts."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def check():
    manifest = json.loads(Path("manifest.json").read_text())
    assert len(manifest) == 7432
    groups = [set() for _ in range(5)]
    classes = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
    stems = [row["key"] for row in manifest]
    assert stems == sorted(set(stems))
    actors = sorted({s.split("_")[0] for s in stems})
    assert len(actors) == 91
    for j, actor in enumerate(np.random.default_rng(94120).permutation(actors)):
        groups[j % 5].add(actor)
    seen = set()
    for row in manifest:
        actor, phrase, label, degree = row["key"].split("_")
        assert (
            label == row["label"] and label in classes and actor in groups[row["fold"]]
        )
        for ext, folder in [("wav", "AudioWAV"), ("flv", "VideoFlash")]:
            name, digest = row["files"][ext]
            assert name == folder + "/" + row["key"] + "." + ext and digest not in seen
            seen.add(digest)
    print(
        "PASS 7432 stems, 14864 distinct source hashes, 91 actors, independent group assignment"
    )
    if not Path("features.npz").exists():
        print("Metadata stage only. Recheck after feature extraction.")
        return
    assert (
        "features " + hashlib.sha256(Path("features.npz").read_bytes()).hexdigest()
        in Path("prepare.log").read_text()
    )
    excluded = json.loads(Path("excluded.json").read_text())
    expected = [i for i in range(len(stems)) if str(i) not in excluded]
    with np.load("features.npz", allow_pickle=False) as z:
        assert z["idx"].tolist() == expected
        assert (
            len(expected) + len(excluded) == len(stems) and len(expected) >= 0.95 * 7442
        )
        print("Additional exclusions", dict(Counter(excluded.values())))
        source_rows = [manifest[i] for i in expected]
        actor = np.array([int(r["key"].split("_")[0]) for r in source_rows])
        folds = np.array([r["fold"] for r in source_rows])
        y = np.array([classes.index(r["label"]) for r in source_rows])
        assert (
            np.array_equal(actor, z["actors"])
            and np.array_equal(folds, z["fold"])
            and np.array_equal(y, z["y"])
        )
        for k, width in [("audio", 192), ("video", 288)]:
            a = z[k]
            assert a.shape == (len(y), width) and np.isfinite(a).all()
            print(k, "exact repeated feature rows", len(y) - len(np.unique(a, axis=0)))
        exposure = np.zeros((3, len(y)), dtype=int)
        for i in range(5):
            roles = [
                (folds != i) & (folds != (i + 1) % 5),
                folds == (i + 1) % 5,
                folds == i,
            ]
            sets = [set(actor[m]) for m in roles]
            assert sum(map(len, sets)) == len(set(actor)) >= 90
            assert all(set(y[m]) == set(range(6)) for m in roles)
            exposure += np.vstack(roles)
            print(
                "fold",
                i,
                "actor counts",
                list(map(len, sets)),
                "clip counts",
                [int(m.sum()) for m in roles],
                "test class counts",
                np.bincount(y[roles[2]]).tolist(),
            )
        assert np.all(exposure == np.array([[3], [1], [1]]))
        print(
            "PASS each retained clip appears in 3 training, 1 calibration and 1 evaluation group"
        )


if __name__ == "__main__":
    check()
