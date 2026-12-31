"""Rebuild the fixed training comparisons. See PROTOCOL.md for the scope of each result."""
import argparse
import copy
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "sound"))
if "FEMA_TRAIN_DEV" in os.environ:
    train_file = os.environ["FEMA_TRAIN_DEV"]
import train as sound
from train import torch, np, ts, nn, st, require
if 'train_file' in globals():
    os.environ["FEMA_TRAIN_DEV"] = train_file

C = 0.25
ARMS = ("central", "clipped", "pooled10", "clear10", "uniform10", "fixed10",
        "adaptive10", "uniform4", "adaptive4")
STEPS = 24


def fresh_normal(shape):
    """Finite precision Box-Muller simulation. No published or reusable noise stream."""
    count = math.prod(shape)
    pairs = (count + 1) // 2
    words = np.frombuffer(os.urandom(pairs * 16), dtype=np.uint64).reshape(2, pairs)
    u, v = ((words >> 12).astype(np.float64) + 0.5) * (2.0 ** -52)
    radius, theta = np.sqrt(-2 * np.log(u)), 2 * math.pi * v
    vals = np.concatenate([radius * np.cos(theta), radius * np.sin(theta)])[:count]
    return torch.from_numpy(vals.reshape(shape))


def losses(logits, y):
    if y.ndim == 1:
        return nn.functional.cross_entropy(logits, y, reduction="none")
    return nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(1)


def clipped_blocks(model, data, bound, clients):
    """Compute layer gradient norms without materializing per-record parameter matrices."""
    x, y, target = data
    layers = model.a, model.b, model.head
    outputs, args = [], []

    def capture(module, inp, out):
        args.append(inp[0].detach())
        outputs.append(out)

    handles = [layer.register_forward_hook(capture) for layer in layers]
    try:
        value = losses(model(x, y), target).sum()
    finally:
        for handle in handles:
            handle.remove()
    grads = torch.autograd.grad(value, outputs)
    blocks = []
    for inp, grad in zip(args, grads, strict=True):
        norm = grad.norm(dim=1) * (inp.square().sum(1) + 1).sqrt()
        multiplier = bound / norm.clamp_min(bound)
        require(bool((norm * multiplier <= bound + 1e-11).all()), "norm check")
        update = grad * multiplier[:, None]
        rows = []
        for u, z in zip(update.tensor_split(clients), inp.tensor_split(clients), strict=True):
            rows.append(torch.cat([(u.T @ z).flatten(), u.sum(0)]))
        blocks.append(torch.stack(rows))
    return blocks


def check_derivatives(model, data):
    small = tuple(v[:12] for v in data)
    for bound in (C, .001):
        blocks = clipped_blocks(model, small, bound, 10)
        reference = []
        for i in range(12):
            result = model(small[0][i:i+1], small[1][i:i+1])
            grad = torch.autograd.grad(losses(result, small[2][i:i+1]).sum(), tuple(model.parameters()))
            items = [torch.cat([grad[k].flatten(), grad[k+1].flatten()]) for k in (0, 2, 4)]
            reference.append(torch.cat([g * (bound / g.norm().clamp_min(bound)) for g in items]))
        direct = torch.stack([z.sum(0) for z in torch.stack(reference).tensor_split(10)])
        require((direct-torch.cat(blocks, 1)).abs().max().item() < 1e-10, "gradient reference")
        altered = [v.clone() for v in small]
        altered[0][0] *= -3
        altered[1][0] *= 5
        changed = clipped_blocks(model, altered, bound, 10)
        for left, right in zip(blocks, changed):
            require((left[1:]-right[1:]).abs().max().item() < 1e-12 and
                    (left[0]-right[0]).norm().item() <= 2*bound+1e-10, "neighbor check")


def ranking(fit, held):
    """Twice the number of correctly ordered pairs, including half credit for ties."""
    ref = np.sort(held.detach().numpy())
    a = fit.detach().numpy()
    require(np.isfinite(a).all() and np.isfinite(ref).all(), "loss finite")
    return int(2*len(a)*len(ref) - np.searchsorted(ref, a, "right").sum()
               - np.searchsorted(ref, a, "left").sum())


def sanity():
    a, b = torch.tensor([0., 1., 1., 5.]), torch.tensor([1., 1., 2.])
    expected = sum(2*int(x < y)+int(x == y) for x in a for y in b)
    require(ranking(a, b) == expected and ranking(a, a) == 16, "rank control")
    test = fresh_normal((4, 50001))
    require(abs(float(test.mean())) < .02 and abs(float(test.std())-1) < .02, "Gaussian check")


def train(base, data, arm, server, deadline, *, fine_tune=False):
    model = copy.deepcopy(base)
    opt = torch.optim.Adam(model.parameters(), lr=.002 if fine_tune else .02)
    m = 4 if arm.endswith("4") else 10 if arm.endswith("10") else 0
    steps = 4 if fine_tune else STEPS
    if fine_tune:
        require(arm in ("central", "pooled10", "uniform10", "adaptive10"), "fine-tune plan")
        m *= math.sqrt(steps / STEPS)
    clients = 1 if arm in ("central", "pooled10") else 10
    share = .60 if arm == "fixed10" else .50
    packed = arm in ARMS[4:]
    error = upload = reply = 0
    events = []
    n = len(data[0])
    for step in range(1, steps+1):
        require(time.monotonic() < deadline, "worker deadline")
        if arm == "central":
            grad = torch.autograd.grad(losses(model(*data[:2]), data[2]).mean(), tuple(model.parameters()))
            update = torch.cat([g.flatten() for g in grad])
        else:
            layers = clipped_blocks(model, data, C, clients)
            if m:
                scales = [2*C*m*math.sqrt(1.5/w) for w in (share, 1-share, .5)]
                for part, sd in zip(layers, scales, strict=True):
                    part.add_(fresh_normal(part.shape), alpha=sd)
                cost = sum((2*C/sd)**2/2 for sd in scales)
                require(abs(cost-.5/m**2) < 1e-12, "event accounting")
                events.append((step, clients, share, *scales, cost))
            messages = torch.cat(layers, 1) / n
            update = messages.sum(0)
            if packed:
                decoded, sent, received = sound.aggregate(messages, server)
                diff = (update-decoded).abs().max().item()
                require(diff < 1e-5, "sum accuracy")
                error = max(error, diff)
                upload += sent
                reply += received
                update = decoded
            if arm in ("clear10", "adaptive10", "adaptive4"):
                a, b, _ = [z.norm().item() for z in update.split([g.shape[1] for g in layers])]
                share = .5 + .15*(a-b)/(a+b+1e-12)
        require(torch.isfinite(update).all().item(), "nonfinite")
        opt.zero_grad(set_to_none=True)
        for p, g in zip(model.parameters(), update.split([p.numel() for p in model.parameters()]), strict=True):
            p.grad = g.view_as(p)
        opt.step()
    return model.eval(), dict(multiplier=m, steps=steps, clients=clients,
                              encrypted_steps=steps if packed else 0, upload=upload, reply=reply,
                              max_error=error), events


def prepare(args):
    i = args.job-1
    if args.task == "movie":
        arrays, meta = st.sample("fresh")
        require(meta["accepted"] == 15519, "movie cohort")
        train, cal, test = torch.arange(11000), torch.arange(11000, 13000), torch.arange(13000, 15519)
        fold, seeds = 0, (92001+i,)
    else:
        with np.load(args.cache, allow_pickle=False) as source:
            f = source["folds"]
            require(len(set(source["source"])) == len(f) == 7049 and set(f)==set(range(5)), "sound")
            require(len(source["names"]) == 223, "class count")
            arrays = [torch.from_numpy(source[name]).double() for name in ("audio", "video")]
            arrays.append(torch.from_numpy(source["y"]).long())
            train, cal, test = (torch.tensor(np.flatnonzero(z)) for z in
                                ((f!=i) & (f!=(i+1)%5), f==(i+1)%5, f==i))
        fold, seeds = i, (93001, 93002, 93003)
    all_ids = torch.cat([train, cal, test])
    require(torch.equal(all_ids.sort().values, torch.arange(len(arrays[0]))), "partition")
    torch.manual_seed(91500+fold)
    arrays = [st.project(x, cal) for x in arrays[:2]] + arrays[2:]
    require(all(torch.isfinite(x).all().item() for x in arrays), "finite data")
    train = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(91000+fold))]
    return fold+1, seeds, [tuple(z[k] for z in arrays) for k in (train, cal, test)]


def run(args, server, deadline):
    sanity()
    fold, seeds, (trainset, cal, test) = prepare(args)
    pending, audit = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        base = st.Fusion()
        if args.task == "sound":
            base.head = nn.Linear(32, 223)
        check_derivatives(base, trainset)
        active, validation = ARMS, cal
        if args.warm:
            init_set = cal
            if args.task == "movie":
                init_set = tuple(x[:1500] for x in cal)
                validation = tuple(x[1500:] for x in cal)
                require(len(validation[2]) == 500, "threshold sample")
            base, _, _ = train(base, init_set, "central", server, deadline)
            active = ("initial", "central", "pooled10", "uniform10", "adaptive10")
        for arm in active:
            if arm == "initial":
                model, events = base, []
                info = dict(multiplier=0, steps=0, clients=0, encrypted_steps=0, upload=0, reply=0,
                            max_error=0)
            else:
                model, info, events = train(base, trainset, arm, server, deadline, fine_tune=args.warm)
            threshold = ""
            with torch.no_grad():
                if args.task == "movie":
                    score = model(*validation[:2]).sigmoid()
                    _, threshold = max((st.scores(score >= j/100, validation[2])["micro"], j/100)
                                       for j in range(10, 51, 5))
            key = dict(task=args.task, fold=fold, seed=seed, arm=arm)
            for event in events:
                audit.append(dict(**key, **dict(zip("step clients share sd_a sd_b sd_head rho".split(),
                                                    event, strict=True))))
            pending.append((key, model, threshold, info))
            print("Frozen", seed, arm, flush=True)
    rows = []
    with torch.no_grad():
        for key, model, threshold, info in pending:
            logits, target = model(*test[:2]), test[2]
            a, b = losses(model(*trainset[:2]), trainset[2]), losses(logits, target)
            wins = ranking(a, b)
            tp = fp = fn = correct = ""
            if args.task == "movie":
                scores = st.scores(logits.sigmoid() >= threshold, target)
                tp, fp, fn = (scores[k] for k in ("tp","fp","fn"))
                primary, macro = scores["micro"], scores["macro"]
            else:
                pred = logits.argmax(1)
                hits = torch.bincount(target[pred == target], minlength=223)
                support = torch.bincount(target, minlength=223)
                require(support.min().item()>=2, "coverage")
                correct = int(hits.sum())
                primary, macro = 100*correct/len(b), 100*float((hits/support).mean())
            rows.append(dict(**key, fit=len(a), calibration=len(cal[2]), evaluation=len(b),
                             threshold=threshold, tp=tp, fp=fp, fn=fn, correct=correct,
                             primary=primary, macro=macro, rank2=wins, auc=50*wins/(len(a)*len(b)), **info))
    for tag, data in (("events",audit), ("fits",rows)):
        sound.save(args.out/f"{tag}-{args.task}-{args.job}.csv",data)
    print("Completed",len(rows),"fits and",len(audit),"accounting events",flush=True)


def main():
    deadline = time.monotonic()+230
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["movie", "sound"])
    ap.add_argument("job", type=int, choices=range(1,6))
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--warm", action="store_true", help="Use START.md design and a fresh output directory")
    args = ap.parse_args()
    require((torch.__version__.split("+")[0],np.__version__,ts.__version__) ==
            ("2.16.0","2.6.0","0.3.18"), "versions")
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60,40,40,60], n_threads=1)
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    require(not ctx.is_private(), "public only")
    blob = ctx.serialize(save_public_key=True, save_secret_key=False,
                         save_galois_keys=False, save_relin_keys=False)
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    process = spawn.Process(target=st.coordinator, args=(child,blob), daemon=True)
    process.start()
    child.close()
    try:
        require(st.receive(parent)=="ready", "addition worker")
        run(args,(ctx,key,parent),deadline)
        parent.send(None)
        process.join(5)
        require(process.exitcode==0, "addition process")
    finally:
        if process.is_alive():
            process.terminate()
            process.join(3)
        parent.close()


if __name__ == "__main__":
    main()
