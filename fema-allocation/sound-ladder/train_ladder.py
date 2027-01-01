"""Two fixed extensions of the compact sound evaluation. No feature or model export."""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_grid import matched, nn, r, require, t, scales, next_share

LEVELS = ('zero', '0.25', '1', '2', '4', '6', '8', '10')


class Extended(r.st.Fusion):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(96, 32)
        self.b = nn.Linear(96, 32)
        self.head = nn.Linear(32, 223)
        self.offset = False

    def forward(self, x, y):
        logits = super().forward(x[:, :96], y)
        return logits + x[:, 96:] if self.offset else logits


def prepare(args):
    np = r.np
    i = args.fold-1
    with np.load(args.cache, allow_pickle=False) as z, np.load(args.external, allow_pickle=False) as h:
        f = z['folds']
        require(len(set(z['source'])) == len(f) == 7049 and len(z['names']) == 223, 'training')
        require(len(set(h['source'])) == len(h['y']) == 548 and
                set(h['source']).isdisjoint(z['source']) and len(set(h['y'])) == 202, 'test')
        cal = t.tensor(np.flatnonzero(f == (i+1)%5))
        fit = t.tensor(np.flatnonzero((f != i) & (f != (i+1)%5)))
        fit = fit[t.randperm(len(fit), generator=t.Generator().manual_seed(91000+i))]
        test = t.tensor(np.flatnonzero(f == i))
        ext = t.arange(7049, 7597)
        labels = t.from_numpy(np.concatenate([z['y'], h['y']])).long()
        require(t.equal(t.cat([cal, fit, test, ext]).sort().values, t.arange(7597)), 'split')
        t.manual_seed(91500+i)
        features, full = [], []
        for name in ('audio', 'video'):
            x = t.from_numpy(np.concatenate([z[name], h[name]])).double()
            x = x - x[cal].mean(0)
            full.append(nn.functional.normalize(x, dim=1))
            basis = t.pca_lowrank(x[cal], q=112, center=False, niter=3)[2][:, :96]
            u = x @ basis
            u /= u[cal].std(0).clamp_min(1e-6).sqrt()
            features.append(u / u[cal].var(0).mean().sqrt())
    vec = t.cat(full, 1) / math.sqrt(2)
    c = vec[cal]
    target = nn.functional.one_hot(labels[cal], 223).double()
    coef = t.linalg.solve(c @ c.T + t.eye(len(c)), target)
    bias = 12 * (vec @ (c.T @ coef))
    a, b = t.cat([features[0], bias], 1), features[1]
    require(t.isfinite(a).all() and t.isfinite(b).all(), 'features')
    return [(a[j], b[j], labels[j]) for j in (fit, cal, test, ext)]


def encrypted(base, data, m, rule, server, deadline):
    model = copy.deepcopy(base)
    optimizer = t.optim.Adam(model.parameters(), lr=.02)
    n = len(data[2])
    events = []
    share = .5
    for _ in range(24):
        require(time.monotonic() < deadline, 'fit deadline')
        parts = r.clipped_blocks(model, data, .25, 10)
        sizes = [p.shape[1] for p in parts]
        require(sizes == [3104, 3104, 7359], 'architecture')
        noise = scales(m, share)
        if m:
            require(abs(sum(.125/s**2 for s in noise)-.5/m**2) < 1e-12, 'budget')
            for layer, sd in zip(parts, noise, strict=True):
                layer.add_(r.fresh_normal(layer.shape), alpha=sd)
        values = t.cat(parts, 1) / n
        update, up, down = r.sound.aggregate(values, server)
        err = (update-values.sum(0)).abs().max().item()
        require(err < 1e-5 and min(up, down) > 0 and t.isfinite(update).all(), 'sum')
        energy = [v.square().sum().item() for v in update.split(sizes)[:2]]
        # Zero-noise events omit the signal energies.
        events.append([share, *noise, *(energy if m else [0., 0.]), err])
        share = next_share(rule, energy, [0., 0.], 0)
        optimizer.zero_grad(set_to_none=True)
        for param, grad in zip(model.parameters(), update.split([p.numel() for p in model.parameters()]), strict=True):
            param.grad = grad.view_as(param)
        optimizer.step()
    return model.eval(), events


@t.no_grad()
def evaluate(model, sets):
    counts = {}
    for name, j in [('fit', 0), ('internal', 2), ('external', 3)]:
        a, b, y = sets[j]
        if model == 'constant':
            pred = sets[1][2].bincount().argmax().expand_as(y)
        else:
            logits = a[:, 96:] if model == 'ridge' else model(a, b)
            require(logits.shape == (len(y), 223) and t.isfinite(logits).all(), 'logits')
            pred = logits.argmax(1)
        counts[name] = [int((pred == y).sum()), int(pred.unique().numel())]
    return counts


def main(args):
    require(__debug__ and (t.__version__.split('+')[0], r.np.__version__, r.ts.__version__) ==
            ('2.16.0', '2.6.0', '0.3.18'), 'environment')
    t.set_num_threads(1)
    r.sanity()
    sets = prepare(args)
    args.out.mkdir(exist_ok=True, parents=True)
    ctx, sk, pipe, proc = matched.start()
    try:
        for seed in args.seeds:
            require(106001 <= seed <= 106020, 'seed')
            path = args.out / f'{args.level}-{args.fold}-{seed}.json'
            if path.exists():
                continue
            t.manual_seed(seed)
            model = Extended()
            results = {}
            if args.level == 'zero':
                for name in ('constant', 'ridge'):
                    results[name] = dict(scores=evaluate(name, sets), events=[])
                require(results['constant']['scores']['external'] == [9, 1], 'class reference')
            for variant in ('wide', 'plus'):
                model.offset = variant == 'plus'
                r.check_derivatives(model, sets[0])
                rules = ('central', 'zero') if args.level == 'zero' else ('equal', 'adaptive')
                for rule in rules:
                    start = time.monotonic()
                    if rule == 'central':
                        fitted, info, events = r.train(model, sets[0], 'central', None, start+240)
                        require(info['steps'] == 24 and not events, 'central')
                    else:
                        m = 0 if rule == 'zero' else float(args.level)
                        fitted, events = encrypted(model, sets[0], m, 'equal' if not m else rule,
                                                   (ctx, sk, pipe), start+240)
                    name = variant+'_'+rule
                    results[name] = dict(scores=evaluate(fitted, sets), events=events)
                    print(path.stem, name, round(time.monotonic()-start, 3), flush=True)
            row = dict(level=args.level, fold=args.fold, seed=seed,
                       sizes=[len(x[2]) for x in sets], results=results)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(row, allow_nan=False)+'\n')
            tmp.replace(path)
        pipe.send(None)
        proc.join(15)
        require(proc.exitcode == 0, 'worker')
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('external', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('level', choices=LEVELS)
    ap.add_argument('fold', type=int, choices=range(1, 6))
    ap.add_argument('seeds', type=int, nargs='+')
    main(ap.parse_args())
