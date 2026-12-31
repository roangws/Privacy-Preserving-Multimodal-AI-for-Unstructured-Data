"""One fixed evaluation on the remaining eligible MM-IMDb training movies."""
import csv
import json
import time
import torch
import study as st
from study import require

ARMS = ("centralized split clipped adaptive_clear adaptive uniform fixed reverse "
        "half double tight_clean tight plot_only poster_only").split()


def inputs(arrays, selection, arm):
    x, y, truth = (v[selection] for v in arrays)
    return (x*0 if arm == "poster_only" else x, y*0 if arm == "plot_only" else y, truth)


def run(study, data, info, block, server, folder, deadline):
    require(study == "fresh" and info["scanned"] == 15552 and info["accepted"] >= 15000, "cohort")
    torch.manual_seed(54811)
    fit = slice(0, 11000)
    valid = slice(11000, 13000)
    evaluation = slice(13000, None)
    arrays = [st.project(v, fit) for v in data[:2]] + [data[2]]
    require(all(torch.isfinite(v).all().item() for v in arrays), "features")
    frozen = {}
    seeds = range(21001+4*block, 21005+4*block)
    for seed in seeds:
        torch.manual_seed(seed)
        base = st.Fusion()
        for arm in ARMS:
            bound = 0.005 if arm in ("tight", "tight_clean") else 0.25
            scale = {"half": 0.001, "double": 0.004}.get(arm, 0.002)
            policy = "clipped" if arm == "tight_clean" else arm if arm in ARMS[:8] else "adaptive"
            diag = dict(shares=[], over=[0, 0, 0])
            net, stats = st.fit(base, policy, inputs(arrays, fit, arm), seed, 0, server,
                                deadline, diag, bound=bound, scale=scale)
            with torch.no_grad():
                a, b, target = inputs(arrays, valid, arm)
                v = net(a, b).sigmoid()
                require(torch.isfinite(v).all().item(), "validation")
                _, threshold = max((st.scores(v >= j/100, target)["micro"], j/100)
                                   for j in range(10, 51, 5))
            frozen[seed,arm] = net, threshold, stats, sum(diag["over"])
        print("Frozen seed", seed, "seconds left", round(deadline-time.monotonic(),1), flush=True)
    require(len(frozen) == 56, "grid")
    rows = []
    with torch.no_grad():
        for seed in seeds:
            common = frozen[seed, "centralized"][1]
            for arm in ARMS:
                net, threshold, stats, over = frozen[seed,arm]
                a, b, truth = inputs(arrays, evaluation, arm)
                logits = net(a, b)
                require(torch.isfinite(logits).all().item(), "logits")
                v = logits.sigmoid()
                pred = v >= threshold
                if arm == "adaptive_clear":
                    clear = pred
                mismatch = int((pred != clear).sum()) if arm == "adaptive" else ""
                rows.append(dict(seed=seed, arm=arm, threshold=threshold, **st.scores(pred, truth),
                                 common_threshold=common, common_micro=st.scores(v >= common, truth)["micro"],
                                 clips=over if arm not in ("split","centralized") else 0,
                                 sum_error=stats["sum_error"], encrypted_steps=stats["encrypted_steps"],
                                 differing_decisions=mismatch))
    with (folder / f"fresh-{block+1}.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (folder / f"fresh-{block+1}.json").open("x") as f:
        print(json.dumps(info, sort_keys=True, indent=2), file=f)
    print("Finished", block+1, len(rows), flush=True)


if __name__ == "__main__":
    st.main(run, choices=("fresh",))
