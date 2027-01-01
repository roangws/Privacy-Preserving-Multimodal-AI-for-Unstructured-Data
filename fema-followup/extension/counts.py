"""Release only label counts. Read the verified private caches using the original selection rules."""

import os, sys, csv
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["FEMA_REPO"]) / "fema-checks/rebuild"))
import run as r
from run import np


def main():
    (_, _, y), meta = r.st.sample("fresh")
    assert meta["accepted"] == 15519
    rows = []
    for role, idx in [
        ("fit", slice(11000)),
        ("calibration", slice(11000, 13000)),
        ("evaluation", slice(13000, None)),
    ]:
        v = y[idx].numpy()
        for j, c in enumerate(v.sum(0), 1):
            rows.append(["movie", 1, role, j, len(v), int(c)])
    with np.load(sys.argv[1], allow_pickle=False) as cache:
        fold = cache["folds"]
        assert len(fold) == 7049 and len(cache["names"]) == 223
        for i in range(5):
            for role, index in [
                ("fit", (fold != i) & (fold != (i + 1) % 5)),
                ("calibration", fold == (i + 1) % 5),
                ("evaluation", fold == i),
            ]:
                labels = cache["y"][index]
                for j, c in enumerate(np.bincount(labels, minlength=223), 1):
                    rows.append(["sound", i + 1, role, j, len(labels), int(c)])
    import json

    totals = []
    for i in range(5):
        fits = json.loads(
            (
                Path(os.environ["FEMA_REPO"]) / f"fema-checks/crema/out/fold-{i}.json"
            ).read_text()
        )
        counts = {tuple(map(sum, x["cm"])) for x in fits}
        assert len(counts) == 1
        totals.append(np.array(counts.pop()))
    for i in range(5):
        for role, group in [
            ("evaluation", totals[i]),
            ("calibration", totals[(i + 1) % 5]),
            ("fit", sum(totals) - totals[i] - totals[(i + 1) % 5]),
        ]:
            for name, c in zip("ANG DIS FEA HAP NEU SAD".split(), group, strict=True):
                rows.append(["emotion", i + 1, role, name, int(group.sum()), int(c)])
    with open("labels.csv", "x") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["task", "fold", "role", "label", "examples", "positive"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
