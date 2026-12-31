"""MM-IMDb internal feasibility and replication. Only local upstream training rows."""
import argparse
import copy
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
import tenseal as ts

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aggregate import coordinator, receive, require

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
SEEDS = {"small": (8911, 8912), "large": tuple(range(9011, 9016))}
SIZES = (1568, 1568, 759)
STEPS = 24


def sample(study):
    manifest = json.loads((HERE.parents[1] / "local-pilot/input-checks.json").read_text())
    arrays = {}
    with np.load(os.environ["FEMA_TRAIN_DEV"], allow_pickle=False) as cache:
        for name, meta in manifest.items():
            a = cache[name]
            require(list(a.shape) == meta["shape"] and
                    hashlib.sha256(a.tobytes()).hexdigest() == meta["sha256"], "cache mismatch")
            arrays[name] = a[:15552].copy()
    names = ("imdb_ids", "features", "vgg_features")
    selected = []
    seen = [set() for _ in names]
    exclusions = dict(invalid=0, id_repeat=0, plot_repeat=0, poster_repeat=0)
    target = {"small": 3000, "large": 13000, "fresh": 15552}[study]
    first = None
    for i in np.random.default_rng(481628).permutation(15552):
        if any(not np.isfinite(arrays[n][i]).all() or not arrays[n][i].any() for n in names[1:]):
            exclusions["invalid"] += 1
            continue
        keys = [hashlib.sha256(arrays[n][i].tobytes()).digest() for n in names]
        dup = next((k for k in range(3) if keys[k] in seen[k]), None)
        if dup is not None:
            exclusions[("id_repeat", "plot_repeat", "poster_repeat")[dup]] += 1
            continue
        for bucket, value in zip(seen, keys):
            bucket.add(value)
        selected.append(i)
        if len(selected) == 3000:
            first = [s.copy() for s in seen]
        if len(selected) == target:
            break
    require(first is not None, "insufficient rows")
    offset = 3000 if study == "large" else 0
    usable = ((len(selected) - offset) // 100) * 100
    if study == "fresh":
        usable = len(selected)
        require(usable >= 15000, "too few new movies")
    ids = selected[offset:offset + usable]
    require(len(ids) >= 100 and len(set(ids)) == len(ids), "invalid sample")
    for j, n in enumerate(names):
        u = {hashlib.sha256(arrays[n][i].tobytes()).digest() for i in ids}
        require(len(u) == usable and (not offset or u.isdisjoint(first[j])), "overlap")
    labels = arrays["genres"][ids]
    require(labels.shape == (usable, 23) and set(np.unique(labels)) == {0, 1}, "genre encoding")
    info = dict(study=study, accepted=usable, scanned=len(selected)+sum(exclusions.values()),
                skipped=exclusions, preceding_rows=offset, truncated=len(selected)-offset-usable,
                no_exact_overlap=True)
    print("Verified selection", info, flush=True)
    return [torch.from_numpy(arrays[n][ids]).double() for n in (*names[1:], "genres")], info


def project(x, fit):
    centered = x - x[fit].mean(0)
    _, _, v = torch.pca_lowrank(centered[fit], q=56, center=False, niter=3)
    scores = centered @ v[:, :48]
    return scores / scores[fit].std(0).clamp_min(1e-6)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(48, 32)
        self.b = nn.Linear(48, 32)
        self.head = nn.Linear(32, 23)

    def forward(self, x, y):
        a = self.a(x).tanh().view(-1, 2, 16)
        b = self.b(y).tanh().view(-1, 2, 16)
        z = a @ b.transpose(1, 2) / 4
        left = (z.softmax(-1) @ b).mean(1)
        right = (z.transpose(1, 2).softmax(-1) @ a).mean(1)
        return self.head(torch.cat((left, right), dim=1))


def gradient(net, batch):
    loss = nn.functional.binary_cross_entropy_with_logits(net(*batch[:2]), batch[2])
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(net.parameters()))])


def independent(net, batch):
    """NumPy reference with explicit contractions, independent of torch autograd."""
    x, y, labels = [v[:4].numpy() for v in batch]
    values = nn.utils.parameters_to_vector(net.parameters()).detach().numpy().copy()

    def softmax(z, axis):
        u = np.exp(z - z.max(axis, keepdims=True))
        return u / u.sum(axis, keepdims=True)

    def reference(v, axis=2):
        def encode(arr, start):
            w = v[start:start+1536].reshape(32, 48)
            h = np.einsum("ij,bj->bi", w, arr) + v[start+1536:start+1568]
            return np.tanh(h.reshape(4, 2, 16))
        a, b = encode(x, 0), encode(y, 1568)
        z = np.einsum("bid,bjd->bij", a, b) / np.sqrt(16)
        left = np.einsum("bij,bjd->bd", softmax(z, axis), b) / 2
        right = np.einsum("bji,bid->bd", softmax(z.transpose(0, 2, 1), axis), a) / 2
        head = v[3136:-23].reshape(23, 32)
        return np.hstack([left, right]) @ head.T + v[-23:]

    def objective(v):
        z = reference(v)
        return np.mean(np.logaddexp(0, z) - labels * z)

    base = reference(values)
    forward = np.max(np.abs(base - net(*[v[:4] for v in batch[:2]]).detach().numpy()))
    wrong = np.max(np.abs(base - reference(values, axis=1)))
    expected = gradient(net, [v[:4] for v in batch]).numpy()
    numerical = np.empty_like(expected)
    for i in range(len(values)):
        keep = values[i]
        values[i] = keep + 1e-5
        plus = objective(values)
        values[i] = keep - 1e-5
        minus = objective(values)
        values[i] = keep
        numerical[i] = (plus - minus) / 2e-5
    err = np.abs(numerical - expected).max()
    print("Reference checks", len(values), forward, wrong, err, flush=True)
    require(len(values) == 3895 and forward < 1e-10 and err < 1e-7 and wrong > 1e-8,
            "independent check failed")
    return dict(coordinates=len(values), forward_max=float(forward), derivative_max=float(err),
                incorrect_axis_max=float(wrong))


def clients(batch, arm):
    n = len(batch[2])
    if arm == "label_sorted":
        indices = sorted(range(n), key=batch[2].tolist().__getitem__)
        batch = [v[indices] for v in batch]
    sizes = [n // 10] * 10
    if arm in ("uneven_weighted", "uneven_equal"):
        quotas = np.arange(1, 20, 2) * n
        sizes = quotas // 100
        sizes[np.argsort(-(quotas % 100), kind="stable")[:n-sizes.sum()]] += 1
        sizes = sizes.tolist()
    require(min(sizes) > 0 and sum(sizes) == n, "bad partition")
    batches = list(zip(*(v.split(sizes) for v in batch)))
    w = torch.tensor(sizes, dtype=torch.float64) / n
    return batches, w


def encrypt(messages, ctx, key, conn):
    require(len(messages) == 10, "expected ten contributions")
    packets = [ts.ckks_vector(ctx, v.numpy()).serialize() for v in messages]
    conn.send(packets)
    blob, _ = receive(conn)
    update = torch.tensor(ts.ckks_vector_from(ctx, blob).decrypt(key))
    require(update.shape == (3895,) and torch.isfinite(update).all().item(), "invalid sum")
    return update, sum(map(len, packets)), len(blob)


def fit(base, arm, train, seed, fold, server, deadline, diagnostics=None,
        bound=0.25, scale=0.002):
    model = copy.deepcopy(base)
    batches, weights = clients(train, arm)
    rng = torch.Generator().manual_seed(700000 + 100 * fold + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    encrypted = arm not in ("centralized", "adaptive_clear", "split", "clipped")
    upload = reply = 0
    worst = 0.0
    share = {"fixed": 0.6, "reverse": 0.4}.get(arm, 0.5)
    pooled_error = wrong_weight = 0.0
    if arm == "uneven_weighted":
        central = gradient(model, train)
        local = torch.stack([gradient(model, b) for b in batches])
        pooled_error = (weights @ local - central).abs().max().item()
        wrong_weight = (local.mean(0) - central).abs().max().item()
        require(pooled_error < 1e-10, "uneven gradient control")
    if arm == "uneven_equal":
        weights = torch.full_like(weights, 0.1)
    start = time.perf_counter()
    for step in range(STEPS):
        require(time.monotonic() < deadline, "worker deadline")
        if arm == "centralized":
            update = gradient(model, train)
        else:
            grads = torch.stack([gradient(model, b) for b in batches])
            noise = torch.randn(grads.shape, generator=rng)
            blocks = []
            if diagnostics is not None:
                diagnostics["shares"].append(share)
            parts = zip(grads.split(SIZES, 1), noise.split(SIZES, 1), (share, 1-share, 0.5))
            for j, (g, z, w) in enumerate(parts):
                if diagnostics is not None:
                    diagnostics["over"][j] += int((g.norm(dim=1) > bound).sum())
                bounded = g * (bound / g.norm(dim=1, keepdim=True).clamp_min(bound))
                if arm == "split":
                    blocks.append(g)
                elif arm == "clipped":
                    blocks.append(bounded)
                else:
                    blocks.append(bounded + scale * math.sqrt(0.5 / w) * z)
            messages = torch.cat(blocks, dim=1) * weights[:, None]
            require(torch.isfinite(messages).all().item(), "nonfinite gradient")
            update = messages.sum(0)
            if encrypted:
                decoded, up, down = encrypt(messages, *server)
                upload += up
                reply += down
                worst = max(worst, (decoded - update).abs().max().item())
                update = decoded
            if arm not in ("uniform", "fixed", "reverse", "split", "clipped"):
                a, b, _ = (v.norm().item() for v in update.split(SIZES))
                share = 0.5 + 0.15 * (a - b) / (a + b + 1e-12)
        optimizer.zero_grad(set_to_none=True)
        for tensor, g in zip(model.parameters(), update.split([v.numel() for v in model.parameters()])):
            tensor.grad = g.view_as(tensor)
        optimizer.step()
    stats = dict(seconds=time.perf_counter()-start, steps=STEPS, encrypted_steps=STEPS if encrypted else 0,
                 upload_bytes=upload, reply_bytes=reply, sum_error=worst, pooled_error=pooled_error,
                 unweighted_error=wrong_weight)
    return model.eval(), stats


def scores(pred, y):
    truth = y.bool()
    tp = (pred & truth).sum(0)
    fp = (pred & ~truth).sum(0)
    fn = (~pred & truth).sum(0)
    den = 2*tp+fp+fn
    return dict(tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()),
                exact=int((pred == truth).all(1).sum()), n=len(y),
                micro=200*int(tp.sum()) / max(1, int(den.sum())),
                macro=float((200.0*tp/den.clamp_min(1)).mean()))


def fold_run(study, data, info, fold, server, output, deadline):
    start = time.monotonic()
    splits = torch.arange(len(data[2])).chunk(5)
    test, valid = splits[fold], splits[(fold+1) % 5]
    fit_ids = torch.cat([splits[j] for j in range(5) if j not in (fold, (fold+1) % 5)])
    require(len(set(torch.cat([fit_ids, valid, test]).tolist())) == len(data[2]), "split")
    torch.manual_seed(49200+fold)
    x, y = [project(v, fit_ids) for v in data[:2]]
    arrays = (x, y, data[2])
    train = tuple(a[fit_ids] for a in arrays)
    validation = tuple(a[valid] for a in arrays)
    frozen = []
    metadata = dict(info, fold=fold+1, fit_rows=len(fit_ids), validation_rows=len(valid), test_rows=len(test))
    if fold == 0:
        torch.manual_seed(SEEDS[study][0])
        metadata["reference"] = independent(Fusion(), train)
        try:
            encrypt(torch.zeros((9, 3895)), *server)
        except ValueError as error:
            require(str(error) == "expected ten contributions", "bad rejection")
            metadata["missing_client_rejected"] = True
        else:
            raise AssertionError("missing client accepted")
    for index, seed in enumerate(SEEDS[study]):
        torch.manual_seed(seed)
        base = Fusion()
        arms = ["centralized", "uniform", "fixed", "adaptive_clear", "adaptive",
                "uneven_weighted", "uneven_equal"]
        if index % 2:
            arms[3:5] = reversed(arms[3:5])
        if study == "large":
            arms.append("label_sorted")
        for arm in arms:
            model, stats = fit(base, arm, train, seed, fold, server, deadline)
            with torch.no_grad():
                prob = model(*validation[:2]).sigmoid()
                require(torch.isfinite(prob).all().item(), "validation")
                _, threshold = max((scores(prob >= (j/100), validation[2])["micro"], j/100)
                                   for j in range(10, 51, 5))
            frozen.append((seed, arm, model, threshold, stats))
        print("Fitted", study, fold+1, seed, "elapsed", round(time.monotonic()-start, 2), flush=True)
    rows = []
    with torch.no_grad():
        a, b, target = (v[test] for v in arrays)
        metadata["constant"] = scores((train[2].mean(0) >= 0.20).expand_as(target), target)
        outputs = {}
        for seed, arm, model, threshold, stats in frozen:
            logits = model(a, b)
            require(torch.isfinite(logits).all().item(), "nonfinite logits")
            pred = logits.sigmoid() >= threshold
            outputs[seed, arm] = logits, pred
            row = dict(study=study, fold=fold+1, seed=seed, arm=arm, threshold=threshold,
                       **scores(pred, target), **stats, logit_error="", differing_decisions="",
                       plot_masked="", poster_masked="", both_masked="")
            if arm in ("centralized", "adaptive"):
                for name, m, n in [("plot_masked", a*0, b), ("poster_masked", a, b*0),
                                   ("both_masked", a*0, b*0)]:
                    row[name] = scores(model(m, n).sigmoid() >= threshold, target)["micro"]
            rows.append(row)
        for row in rows:
            if row["arm"] == "adaptive":
                clear, encrypted = (outputs[row["seed"], k] for k in ("adaptive_clear", "adaptive"))
                row["logit_error"] = (clear[0]-encrypted[0]).abs().max().item()
                row["differing_decisions"] = int((clear[1] != encrypted[1]).sum())
    prefix = output / f"{study}-{fold+1}"
    with prefix.with_suffix(".csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with prefix.with_suffix(".json").open("x") as f:
        print(json.dumps(metadata, allow_nan=False, sort_keys=True, indent=2), file=f)
    print("Completed", study, fold+1, "fits", len(rows), "seconds", round(time.monotonic()-start, 2),
          "tolerance flags", sum(row["sum_error"] >= 1e-5 for row in rows), flush=True)


def main(runner=fold_run, choices=SEEDS):
    deadline = time.monotonic()+235
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=choices)
    p.add_argument("destination", type=Path)
    p.add_argument("folds", type=int, nargs="+", choices=range(1, 6))
    args = p.parse_args()
    require((torch.__version__.split("+")[0], np.__version__, ts.__version__) ==
            ("2.16.0", "2.6.0", "0.3.18"), "version")
    data, info = sample(args.study)
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60,40,40,60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    require(not ctx.is_private(), "private context")
    public = ctx.serialize(save_public_key=True, save_secret_key=False,
                           save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=coordinator, args=(child, public), daemon=True)
    proc.start()
    child.close()
    try:
        require(receive(parent) == "ready", "worker unavailable")
        for fold in args.folds:
            runner(args.study, data, info, fold-1, (ctx, key, parent), args.destination, deadline)
        parent.send(None)
        proc.join(5)
        require(proc.exitcode == 0, "coordinator failure")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        parent.close()


if __name__ == "__main__":
    main()
