"""Replay and paired stratified bootstrap. Movie-level scores exist only in RAM."""
import csv
import time
import numpy as np
import torch
import study as st
from study import require

ARMS = ("centralized", "split", "clipped", "adaptive_clear", "adaptive", "uniform", "fixed")


def bootstrap(counts, fold, deadline):
    # Movie x (seed, arm, [twice TP, denominator]). Use common multiplicities.
    matrix = np.stack(counts, axis=1).reshape(2000, -1).astype(np.float64)
    rng = np.random.default_rng(135000+fold)
    result = []
    for _ in range(50):
        require(time.monotonic() < deadline, "bootstrap timeout")
        ids = rng.integers(2000, size=(100, 2000))
        freq = np.stack([np.bincount(idx, minlength=2000) for idx in ids])
        totals = (freq @ matrix).reshape(100, 5, 7, 2)
        require(np.array_equal(totals[0].ravel(), matrix[ids[0]].sum(axis=0)), "resample")
        result.append((100 * totals[..., 0] / np.maximum(1, totals[..., 1])).mean(axis=1))
    return np.vstack(result)


def replay(study, data, info, fold, server, output, deadline):
    require(study == "large" and info["accepted"] == 10000, "sample")
    parts = torch.arange(10000).chunk(5)
    evaluation, valid = parts[fold], parts[(fold+1) % 5]
    fit = torch.cat([p for j, p in enumerate(parts) if j not in (fold, (fold+1) % 5)])
    require(torch.cat([fit, valid, evaluation]).unique().numel() == 10000, "crossing")
    torch.manual_seed(49200+fold)
    arrays = [st.project(v, fit) for v in data[:2]] + [data[2]]
    train = tuple(a[fit] for a in arrays)
    frozen = []
    for seed in st.SEEDS["large"]:
        torch.manual_seed(seed)
        base = st.Fusion()
        for arm in ARMS:
            diag = dict(shares=[], over=[0, 0, 0])
            net, stats = st.fit(base, arm, train, seed, fold, server, deadline, diag)
            with torch.no_grad():
                val = net(arrays[0][valid], arrays[1][valid]).sigmoid()
                require(torch.isfinite(val).all().item(), "validation")
                _, threshold = max((st.scores(val >= (j/100), arrays[2][valid])["micro"], j/100)
                                   for j in range(10, 51, 5))
            frozen.append((seed, arm, net, threshold, stats, diag))
        print("Frozen", fold+1, seed, flush=True)
    counts, rows, labels = [], [], []
    with torch.no_grad():
        target = arrays[2][evaluation]
        truth = target.numpy().astype(bool)
        for seed, arm, net, threshold, stats, diag in frozen:
            logits = net(arrays[0][evaluation], arrays[1][evaluation])
            require(torch.isfinite(logits).all().item(), "logits")
            pred = logits.sigmoid() >= threshold
            ref = st.scores(pred, target)
            hit = pred.numpy()
            tp = np.logical_and(hit, truth)
            stacks = np.stack([tp, hit & ~truth, truth & ~hit], axis=2)
            per_label = stacks.sum(axis=0)
            den = per_label @ np.array([2, 1, 1])
            micro = 200*per_label[:, 0].sum()/max(1, den.sum())
            macro = (200*per_label[:, 0]/np.maximum(1, den)).mean()
            require(abs(micro-ref["micro"]) < 1e-10 and abs(macro-ref["macro"]) < 1e-10, "scoring")
            counts.append(np.column_stack([2*tp.sum(1), hit.sum(1)+truth.sum(1)]))
            for j, values in enumerate(per_label):
                labels.append([fold+1, seed, arm, j+1, *values])
            shares = diag["shares"] if arm.startswith("adaptive") else []
            rows.append([fold+1, seed, arm, threshold, micro, macro, *diag["over"],
                         min(shares, default=""), max(shares, default=""), stats["sum_error"]])
    draws = bootstrap(counts, fold, deadline)
    require(draws.shape == (5000, 7) and np.isfinite(draws).all(), "draws")
    for key, fields, records in [
            ("replay", "fold seed arm threshold micro macro plot_over poster_over head_over share_min share_max sum_error", rows),
            ("genres", "fold seed arm column tp fp fn", labels)]:
        with (output / f"{key}-{fold+1}.csv").open("x", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(fields.split())
            w.writerows(records)
    with (output / f"draws-{fold+1}.npy").open("xb") as out:
        np.save(out, draws, allow_pickle=False)
    print("Done", fold+1, len(rows), len(labels), draws.shape, flush=True)


if __name__ == "__main__":
    st.main(replay)
