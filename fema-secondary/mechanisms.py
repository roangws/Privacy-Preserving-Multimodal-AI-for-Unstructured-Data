"""Secondary FEMA checks. See PLAN.md and the repository's record-level protocol."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fema-stress"))
from run_stress import t, nn, r, matched, require, threshold, score

ARMS = "equal adaptive placebo reverse early late quarter initial head encoders all".split()
WARM = ("head", "encoders", "all")


def masks(widths):
    splits = [t.randperm(w, generator=t.Generator().manual_seed(105000+i)).tensor_split(4)
              for i, w in enumerate(widths)]
    return list(zip(*splits, strict=True))


def selected_blocks(model, data, idx):
    """Compute per-record selected derivatives, then clip, then sum by client."""
    inputs, outputs = [], []

    def capture(module, inp, out):
        inputs.append(inp[0].detach())
        outputs.append(out)

    layers = model.a, model.b, model.head
    handles = [m.register_forward_hook(capture) for m in layers]
    try:
        loss = r.losses(model(*data[:2]), data[2]).sum()
    finally:
        for handle in handles:
            handle.remove()
    grad = t.autograd.grad(loss, outputs)
    blocks = []
    for src, dz, coords in zip(inputs, grad, idx, strict=True):
        width = src.size(1)
        boundary = width*dz.size(1)
        is_bias = coords >= boundary
        row = t.where(is_bias, coords-boundary, coords//width)
        col = t.where(is_bias, width, coords % width)
        extended = t.cat([src, t.ones(len(src), 1)], 1)
        clients = []
        for du, x in zip(dz.tensor_split(10), extended.tensor_split(10), strict=True):
            part = du.index_select(1, row)*x.index_select(1, col)
            part.mul_((.25/part.norm(dim=1).clamp_min(.25))[:, None])
            require(float(part.norm(dim=1).max()) <= .25000000001, "selected clipping")
            clients.append(part.sum(0))
        blocks.append(t.stack(clients))
    return blocks


def check_selected(model, data, schedule):
    small = tuple(x[:12] for x in data)
    refs = []
    for i in range(12):
        loss = r.losses(model(*[x[i:i+1] for x in small[:2]]), small[2][i:i+1]).sum()
        g = t.autograd.grad(loss, tuple(model.parameters()))
        refs.append([t.cat([g[j].flatten(),g[j+1].flatten()]) for j in (0,2,4)])
    for idx in schedule:
        for j, values in enumerate(selected_blocks(model, small, idx)):
            raw = t.stack([ref[j][idx[j]] for ref in refs])
            scaled = raw * (.25/raw.norm(dim=1).clamp_min(.25))[:, None]
            ref = t.stack([x.sum(0) for x in scaled.tensor_split(10)])
            require(float((ref-values).abs().max()) < 1e-10, "selected reference")


def fit(base, data, arm, server, deadline, widths, schedule):
    model = copy.deepcopy(base)
    layers = model.a, model.b, model.head
    active = {"head":[2], "encoders":[0,1]}.get(arm, [0,1,2])
    params = [p for j in active for p in layers[j].parameters()]
    steps = 4 if arm in WARM else 24
    opt = t.optim.Adam(params, lr=.002 if steps == 4 else .02)
    share = .5
    events = []
    for step in range(steps):
        require(time.monotonic() < deadline, "deadline")
        if arm == "quarter":
            idx = schedule[step % 4]
            blocks = selected_blocks(model, data, idx)
        elif arm == "placebo":
            blocks = [t.zeros(10, width) for width in widths]
        else:
            blocks = r.clipped_blocks(model, data, .25, 10)
        cost = .12/steps
        if arm in ("early","late"):
            high = (step < 12) == (arm == "early")
            cost = (.09 if high else .03)/12
        fractions = [share/1.5, (1-share)/1.5, 1/3] if len(active)==3 else [1/len(active)]*len(active)
        scales = [.5/math.sqrt(2*cost*f) for f in fractions]
        require(abs(sum(.125/(sd*sd) for sd in scales)-cost) < 1e-12, "step cost")
        for j, sd in zip(active, scales, strict=True):
            blocks[j].add_(r.fresh_normal(blocks[j].shape), alpha=sd)
        sizes = [blocks[j].size(1) for j in active]
        payload = t.cat([blocks[j] for j in active], 1)/len(data[2])
        update, up, down = r.sound.aggregate(payload, server)
        err = (payload.sum(0)-update).abs().max().item()
        require(err < .00001, "encrypted sum")
        events.append([step+1, share, cost, scales, sizes, up, down, err])
        chunks = update.split(sizes)
        if arm in ("adaptive", "reverse", "placebo"):
            a, b = (float(z.norm()) for z in chunks[:2])
            share = .5 + (-.15 if arm == "reverse" else .15)*(a-b)/(a+b+1e-12)
        if arm == "quarter":
            update = t.cat([t.zeros(width).scatter_(0, selected, values)
                            for width, selected, values in zip(widths, idx, chunks, strict=True)])
        opt.zero_grad(set_to_none=True)
        for p, g in zip(params, update.split([p.numel() for p in params]), strict=True):
            p.grad = g.view_as(p)
        opt.step()
    for j, before in enumerate((base.a, base.b, base.head)):
        if j not in active:
            require(all(t.equal(p, q) for p,q in zip(before.parameters(), layers[j].parameters(), strict=True)),
                    "frozen weights changed")
    require(abs(sum(e[2] for e in events)-.12) < 1e-10, "schedule")
    return model.eval(), events


def matching(y):
    _, group, counts = t.unique(y, dim=0, sorted=True, return_inverse=True, return_counts=True)
    ids, paired = [], []
    for j in t.where(counts > 1)[0]:
        members = t.where(group == j)[0]
        ids.append(members)
        paired.append(members.roll(-1))
    i, k = t.cat(ids), t.cat(paired)
    require(t.equal(i.sort().values, k.sort().values) and bool((i != k).all()), "swap")
    require(t.equal(y[i], y[k]) and len(i) == len(y)-int((counts == 1).sum()), "class match")
    return i, k


@t.no_grad()
def evaluate(model, th, test, ids, shifted):
    x, y, labels = test
    def stats(a, b, target):
        logits = model(a, b)
        require(bool(t.isfinite(logits).all()), "logits")
        pred = logits.argmax(1) if th is None else logits.sigmoid() >= th
        return dict(**score(pred,target), loss=float(r.losses(logits,target).mean()),
                    distinct=len(pred.unique(dim=0)))
    return dict(full=stats(x,y,labels), paired=stats(x[ids],y[ids],labels[ids]),
                swap=stats(x[ids],y[shifted],labels[ids]))


def one(args, seed, sets, server):
    train, cal, test = sets
    movie = args.task == "movie"
    t.manual_seed(seed)
    base = r.st.Fusion()
    if not movie:
        base.head = nn.Linear(32, 223)
    widths = [sum(p.numel() for p in layer.parameters()) for layer in (base.a, base.b, base.head)]
    schedule = masks(widths)
    r.check_derivatives(base, train)
    check_selected(base, train, schedule)
    init = tuple(x[:1500] for x in cal) if movie else cal
    valid = tuple(x[1500:] for x in cal) if movie else cal
    deadline = time.monotonic() + min(420, args.end-time.time())
    pending = {}
    for arm in ARMS:
        started = time.monotonic()
        if arm == "initial":
            warm, _, events = r.train(base, init, "central", server, deadline)
            model = warm
        else:
            model, events = fit(warm if arm in WARM else base, train, arm, server, deadline, widths, schedule)
        elapsed = time.monotonic()-started
        ref = valid if arm in WARM or arm == "initial" else cal
        with t.no_grad():
            th = threshold(model(*ref[:2]).sigmoid(), ref[2]) if movie else None
        pending[arm] = (model, th, events, elapsed)
    ids, shifted = matching(test[2])
    if movie:
        freq = cal[2].double().mean(0)
        cut = threshold(freq.expand_as(cal[2]), cal[2])
        pred = (freq >= cut).expand_as(test[2])
    else:
        pred = cal[2].bincount().argmax().expand_as(test[2])
    results = {arm:dict(threshold=th, seconds=elapsed, events=events,
                        **evaluate(model, th, test, ids, shifted))
               for arm,(model,th,events,elapsed) in pending.items()}
    return dict(task=args.task, fold=args.job, seed=seed, sizes=[len(z[2]) for z in sets],
                eligible=len(ids), constant=score(pred,test[2]), results=results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["movie","sound"])
    ap.add_argument("job", type=int, choices=range(1,6))
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--end",type=int,default=int(time.time())+7200)
    args = ap.parse_args()
    require(args.job==1 or args.task=="sound","movie split")
    require((t.__version__.split("+")[0],r.np.__version__,r.ts.__version__) ==
            ("2.16.0","2.6.0","0.3.18"),"versions")
    r.sanity()
    _,_,sets = r.prepare(args)
    start = 103001 if args.task=="movie" else 104001
    args.out.mkdir(parents=True,exist_ok=True)
    ctx, sk, pipe, proc = matched.start()
    try:
        for seed in range(start,start+10):
            file = args.out/f"{args.task}-{args.job}-{seed}.json"
            if file.exists():
                continue
            print("Start",file.name,flush=True)
            row = one(args,seed,sets,(ctx,sk,pipe))
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(file)
            print("Complete",file.name,flush=True)
        pipe.send(None)
        proc.join(10)
        require(proc.exitcode==0,"coordinator")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


if __name__ == "__main__":
    main()
