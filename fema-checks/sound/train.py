"""Train a single compact VGGSound fold from a private cache. No media inputs."""
import argparse
import copy
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.pop("FEMA_TRAIN_DEV", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
import study as st
from study import np, torch, nn, ts, require

ARMS = ("centralized", "split", "clipped", "adaptive_clear", "adaptive", "uniform",
        "fixed", "audio_only", "video_only")
CLEAR = set(ARMS[:4])
WIDTH = 4096
STEPS = 24


def aggregate(values, server):
    context, key, conn = server
    require(values.ndim == 2 and values.shape[0] == 10, "clients")
    decoded = []
    upload = reply = 0
    for part in values.split(WIDTH, 1):
        payload = [ts.ckks_vector(context, x.contiguous().numpy()).serialize() for x in part]
        conn.send(payload)
        result, _ = st.receive(conn)
        decoded.extend(ts.ckks_vector_from(context, result).decrypt(key))
        upload += sum(map(len, payload))
        reply += len(result)
    value = torch.tensor(decoded)
    require(value.numel() == values.shape[1] and torch.isfinite(value).all().item(), "packing")
    return value, upload, reply


def transform(x, y, arm):
    return (torch.zeros_like(x) if arm == "video_only" else x,
            torch.zeros_like(y) if arm == "audio_only" else y)


def gradient(model, batch):
    x, y, t = batch
    loss = nn.functional.cross_entropy(model(x, y), t)
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(model.parameters()))])


def fit(base, arm, train, server, seed, deadline):
    model = copy.deepcopy(base)
    x, y = transform(*train[:2], arm)
    full = x, y, train[2]
    clients = list(zip(*(v.tensor_split(10) for v in full)))
    sizes = [len(c[2]) for c in clients]
    require(min(sizes) > 0 and max(sizes)-min(sizes) <= 1, "client balance")
    weights = torch.tensor(sizes, dtype=x.dtype)[:, None] / len(x)
    blocks = [sum(p.numel() for p in module.parameters())
              for module in (model.a, model.b, model.head)]
    require(blocks == [1568, 1568, model.head.out_features * 33], "gradient blocks")
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=.02)
    share = .60 if arm == "fixed" else .50
    error = 0.0
    clipped = traffic = reply = encrypted = 0
    start = time.perf_counter()
    for _ in range(STEPS):
        require(time.monotonic() < deadline, "deadline")
        if arm == "centralized":
            update = gradient(model, full)
        else:
            g = torch.stack([gradient(model, c) for c in clients])
            noise = torch.randn(g.shape, generator=gen)
            parts = []
            for h, z, w in zip(g.split(blocks, 1), noise.split(blocks, 1), (share, 1-share, .5)):
                if arm != "split":
                    norms = h.norm(dim=1, keepdim=True)
                    clipped += int((norms > .25).sum())
                    h = h * (.25 / norms.clamp_min(.25))
                    if arm != "clipped":
                        h = h + .002 * (.5/w)**.5 * z
                parts.append(h)
            messages = torch.cat(parts, dim=1) * weights
            update = messages.sum(0)
            if arm not in CLEAR:
                decoded, sent, received = aggregate(messages, server)
                err = (decoded - update).abs().max().item()
                require(err < 1e-5, "summation error")
                update = decoded
                error = max(error, err)
                traffic += sent
                reply += received
                encrypted += 1
            if arm in ("adaptive", "adaptive_clear", "audio_only", "video_only"):
                a, b, _ = (v.norm().item() for v in update.split(blocks))
                share = .5 + .15*(a-b)/(a+b+1e-12)
        require(torch.isfinite(update).all().item(), "nonfinite update")
        opt.zero_grad(set_to_none=True)
        for param, g in zip(model.parameters(), update.split([v.numel() for v in model.parameters()])):
            param.grad = g.view_as(param)
        opt.step()
    return model.eval(), dict(steps=STEPS, encrypted_steps=encrypted, clipped=clipped,
                              upload_bytes=traffic, reply_bytes=reply, sum_error=error,
                              seconds=time.perf_counter()-start)


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data, fold, server, deadline, folder):
    with np.load(data, allow_pickle=False) as bundle:
        folds, keys = bundle["folds"], bundle["source"]
        require(set(folds) == set(range(5)) and len(set(keys)) == len(keys), "source grouping")
        train = torch.tensor(np.flatnonzero(folds != fold))
        evaluation = torch.tensor(np.flatnonzero(folds == fold))
        require(set(keys[train.numpy()]).isdisjoint(keys[evaluation.numpy()]), "split overlap")
        k = len(bundle["names"])
        require(k == 223 and len(keys) == 7049, "frozen cohort")
        torch.manual_seed(82000 + fold)
        audio, video = [st.project(torch.from_numpy(bundle[n]).double(), train)
                        for n in ("audio", "video")]
        truth = torch.from_numpy(bundle["y"]).long()
    train = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(83000+fold))]
    inputs = audio[train], video[train], truth[train]
    require(torch.bincount(inputs[2], minlength=k).min() > 0, "fitting coverage")
    frozen = []
    for i in (1, 2, 3):
        torch.manual_seed(84000+i)
        base = st.Fusion()
        base.head = nn.Linear(32, k)
        for arm in ARMS:
            net, info = fit(base, arm, inputs, server, 85000+100*fold+i, deadline)
            frozen.append((84000+i, arm, net, info))
        print("Completed initialization", i, flush=True)
    require(len(frozen) == 27, "incomplete fits")
    targets = truth[evaluation]
    support = torch.bincount(targets, minlength=k)
    require(support.min() >= 2, "evaluation coverage")
    rows, labels, predictions = [], [], {}
    with torch.no_grad():
        for seed, arm, net, info in frozen:
            logits = net(*transform(audio[evaluation], video[evaluation], arm))
            require(torch.isfinite(logits).all().item(), "logits")
            pred = logits.argmax(dim=1)
            predictions[seed, arm] = pred
            correct = torch.bincount(targets[pred == targets], minlength=k)
            difference = ""
            if arm == "adaptive":
                difference = int((pred != predictions[seed, "adaptive_clear"]).sum())
            rows.append(dict(fold=fold+1, seed=seed, arm=arm, n=len(targets),
                             correct=int(correct.sum()), top1=100*int(correct.sum())/len(targets),
                             macro=100*(correct/support).mean().item(), changed=difference, **info))
            for j in range(k):
                labels.append(dict(fold=fold+1, seed=seed, arm=arm, column=j+1,
                                   support=int(support[j]), correct=int(correct[j])))
    save(folder / f"fits-{fold+1}.csv", rows)
    save(folder / f"support-{fold+1}.csv", labels)
    print("Finished", fold+1, len(rows), "fits", flush=True)


def main():
    deadline = time.monotonic()+230
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    require((torch.__version__.split("+")[0], np.__version__, ts.__version__) ==
            ("2.16.0", "2.6.0", "0.3.18"), "versions")
    context = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                         coeff_mod_bit_sizes=[60, 40, 40, 60], n_threads=1)
    context.global_scale = 2**40
    key = context.secret_key()
    context.make_context_public()
    require(not context.is_private(), "public context")
    public = context.serialize(save_public_key=True, save_secret_key=False,
                               save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    proc = spawn.Process(target=st.coordinator, args=(child, public), daemon=True)
    proc.start()
    child.close()
    try:
        require(st.receive(parent) == "ready", "addition process")
        run(args.cache, args.fold-1, (context, key, parent), deadline, args.folder)
        parent.send(None)
        proc.join(5)
        require(proc.exitcode == 0, "process exit")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        parent.close()


if __name__ == "__main__":
    main()
