"""Fixed extension of the FEMA record-level protocol. Run from the repository root."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "fema-checks/rebuild"), str(ROOT / "fema-comparison")]
import run as r
from run import torch as t, nn, require
import matched

ARMS = ("equal", "adaptive", "smooth", "pooled", "initial", "warm_equal",
        "warm_adaptive", "skew_equal", "skew_adaptive", "omit_equal", "omit_adaptive")


def skew_clients(data):
    y = data[2]
    key = y if y.ndim == 1 else t.where(y.bool(), t.arange(y.shape[1]), y.shape[1]).min(1).values
    ordered = key.argsort(stable=True)
    edges = [len(key)*i*(i+1)//110 for i in range(11)]
    groups = [tuple(x[ordered[a:b]] for x in data) for a, b in zip(edges, edges[1:])]
    require(sum(len(g[2]) for g in groups) == len(key) and edges[1] > 0, "client coverage")
    return groups


def custom_fit(base, data, groups, arm, server, deadline):
    model = copy.deepcopy(base)
    opt = t.optim.Adam(model.parameters(), lr=.02)
    events = []
    share = .5
    err = sent = received = 0
    for step in range(24):
        require(time.monotonic() < deadline, "deadline")
        if arm == "smooth":
            layers = r.clipped_blocks(model, data, .25, 10)
            count = len(data[2])
        else:
            omit = {step % 10, (step+5) % 10} if arm.startswith("omit") else set()
            count = sum(len(g[2]) for i, g in enumerate(groups) if i not in omit)
            raw = [r.clipped_blocks(model, g, .25, 1) for g in groups]
            layers = [t.cat(parts) for parts in zip(*raw, strict=True)]
            for layer in layers:
                for i in omit:
                    layer[i].zero_()
        scales = [5*math.sqrt(1.5/w) for w in (share, 1-share, .5)]
        for layer, sd in zip(layers, scales, strict=True):
            layer.add_(r.fresh_normal(layer.shape), alpha=sd)
        rho = sum((.5/sd)**2/2 for sd in scales)
        events.append((step+1, 10, share, *scales, rho))
        messages = t.cat(layers, 1)/count
        update, up, down = r.sound.aggregate(messages, server)
        sent += up
        received += down
        delta = (update - messages.sum(0)).abs().max().item()
        require(delta < 1e-5, "sum accuracy")
        err = max(err, delta)
        a, b, _ = [v.norm().item() for v in update.split([z.shape[1] for z in layers])]
        target = .5 + .15*(a-b)/(a+b+1e-12)
        if arm == "smooth":
            share = .8*share+.2*target
        elif arm.endswith("adaptive"):
            share = target
        opt.zero_grad(set_to_none=True)
        for p, g in zip(model.parameters(), update.split([p.numel() for p in model.parameters()]), strict=True):
            p.grad = g.view_as(p)
        opt.step()
    return model.eval(), dict(multiplier=10, steps=24, clients=10, encrypted_steps=24,
                              upload=sent, reply=received, max_error=err), events


def threshold(prob, y):
    return max((r.st.scores(prob >= j/100, y)["micro"], j/100) for j in range(10, 51, 5))[1]


def score(pred, y):
    if y.ndim == 1:
        correct = int((pred == y).sum())
        return dict(correct=correct, value=100*correct/len(y))
    out = r.st.scores(pred, y)
    return dict(tp=out["tp"], fp=out["fp"], fn=out["fn"], value=out["micro"])


@t.no_grad()
def evaluate(model, threshold_value, train, test):
    x, y, labels = test
    fit = r.losses(model(*train[:2]), train[2])
    conditions = dict(intact=(x, y), zero_a=(0*x, y), zero_b=(x, 0*y),
                      shift_a=(x.roll(1, 0), y), shift_b=(x, y.roll(1, 0)),
                      shift_both=(x.roll(1, 0), y.roll(1, 0)))
    scores = {}
    for name, inputs in conditions.items():
        logits = model(*inputs)
        require(bool(t.isfinite(logits).all()), "logits")
        pred = logits.argmax(1) if labels.ndim == 1 else logits.sigmoid() >= threshold_value
        scores[name] = score(pred, labels)
        if name == "intact":
            wins = r.ranking(fit, r.losses(logits, labels))
            distinct = len(pred.unique(dim=0))
    return dict(scores=scores, distinct=distinct, rank2=wins,
                auc=50*wins/(len(fit)*len(labels)), threshold=threshold_value)


def one(args, seed, sets, server):
    train, cal, test = sets
    movie = args.task == "movie"
    t.manual_seed(seed)
    base = r.st.Fusion()
    if not movie:
        base.head = nn.Linear(32, 223)
    r.check_derivatives(base, train)
    groups = skew_clients(train)
    init = tuple(x[:1500] for x in cal) if movie else cal
    valid = tuple(x[1500:] for x in cal) if movie else cal
    deadline = time.monotonic()+min(420, args.end-time.time())
    pending = {}
    for arm in ARMS:
        started = time.monotonic()
        if arm == "initial":
            warm, info, events = r.train(base, init, "central", server, deadline)
            model = warm
        elif arm in ("equal", "adaptive", "pooled", "warm_equal", "warm_adaptive"):
            later = arm.startswith("warm")
            rule = arm.removeprefix("warm_").replace("equal", "uniform")+"10"
            model, info, events = r.train(warm if later else base, train, rule, server, deadline, fine_tune=later)
        else:
            model, info, events = custom_fit(base, train, groups, arm, server, deadline)
        seconds = time.monotonic()-started
        rho = sum(e[-1] for e in events)
        require(abs(rho-(0 if arm == "initial" else .12)) < 1e-10, "step sum")
        require(all(.35 <= e[2] <= .65 and abs(e[-1]-.5/info["multiplier"]**2) < 1e-12
                    for e in events), "shares and costs")
        ref = valid if arm.startswith("warm") or arm == "initial" else cal
        with t.no_grad():
            th = threshold(model(*ref[:2]).sigmoid(), ref[2]) if movie else None
        pending[arm] = (model, th, dict(**info, seconds=seconds, events=events))
    if movie:
        freq = cal[2].double().mean(0)
        cutoff = threshold(freq.expand_as(cal[2]), cal[2])
        pred = (freq >= cutoff).expand_as(test[2])
    else:
        cutoff = None
        pred = cal[2].bincount().argmax().expand_as(test[2])
    results = {arm: dict(**info, **evaluate(model, th, train, test))
               for arm, (model, th, info) in pending.items()}
    return dict(task=args.task, fold=args.job, seed=seed, sizes=[len(s[2]) for s in sets],
                groups=[len(g[2]) for g in groups], constant=score(pred, test[2]),
                constant_threshold=cutoff, results=results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["movie", "sound"])
    ap.add_argument("job", type=int, choices=range(1, 6))
    ap.add_argument("block", type=int, choices=range(1, 7))
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--end", type=int, default=int(time.time())+7200)
    args = ap.parse_args()
    require(args.task != "movie" or args.job == 1, "movie split")
    require((t.__version__.split("+")[0],r.np.__version__,r.ts.__version__) ==
            ("2.16.0","2.6.0","0.3.18"), "versions")
    t.set_num_threads(1)
    r.sanity()
    _, _, sets = r.prepare(args)
    start = (101001 if args.task == "movie" else 102001)+10*(args.block-1)
    args.out.mkdir(parents=True, exist_ok=True)
    ctx, sk, pipe, proc = matched.start()
    try:
        for seed in range(start, start+10):
            path = args.out/f"{args.task}-{args.job}-{seed}.json"
            if path.exists():
                continue
            print("Starting", path.name, flush=True)
            row = one(args, seed, sets, (ctx, sk, pipe))
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False))
            tmp.replace(path)
            print("Complete", path.name, flush=True)
        pipe.send(None)
        proc.join(10)
        require(proc.exitcode == 0, "aggregation worker")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


if __name__ == "__main__":
    main()
