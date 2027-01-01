"""Local comparison with the single-task path of Dong et al. (2025), Algorithm 1."""

from pathlib import Path
import sys, argparse, time, csv, copy, math, os

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fema-checks/rebuild"))
import run as r
from run import torch as t, nn, np
from phe import paillier
import gmpy2


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.proj = [nn.Linear(8, 8) for _ in range(4)]
        self.ff = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
        self.ln1, self.ln2 = nn.LayerNorm(8), nn.LayerNorm(8)

    def forward(self, q, kv):
        def heads(x):
            return x.reshape(-1, 2, 2, 4).transpose(1, 2)

        a = heads(self.q(q)) @ heads(self.k(kv)).transpose(-1, -2) / 2
        out = (a.softmax(-1) @ heads(self.v(kv))).transpose(1, 2).reshape(-1, 2, 8)
        x = self.ln1(q + self.proj(out))
        return self.ln2(x + self.ff(x))


class Integration(nn.Module):
    def __init__(self):
        super().__init__()
        self.x, self.y = nn.Linear(48, 16), nn.Linear(48, 16)
        self.blocks = nn.ModuleList(Attention() for _ in range(7))

    def forward(self, x, y):
        z = t.cat([self.x(x), self.y(y)]).reshape(-1, 2, 8)
        for layer in self.blocks:
            a, b = z.chunk(2)
            z = layer(z, t.cat([b, a]))
        return z.chunk(2)


class Server(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = Attention()
        self.mapping = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))
        self.norm = nn.LayerNorm(8)

    def forward(self, x, y):
        z = t.cat([x, y])
        a, b = self.mapping(self.layer(z, z).mean(1)).chunk(2)
        return self.norm(a + b)


class Joint(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.local = Integration()
        self.server = Server()
        self.head = nn.Linear(8, n)

    def forward(self, x, y):
        return self.head(self.server(*self.local(x, y)))


# Use the public additive API of python-paillier. Bounded fixed-point packing,
# with explicit range checks before encoding and after each aggregate.
class Average:
    def __init__(self):
        self.pk, self.sk = paillier.generate_paillier_keypair(n_length=2048)

    def __call__(self, values):
        assert values.ndim == 2 and values.size(0) == 10
        q = (values * 2**22).round().long()
        assert q.abs().max() < 2**26
        means = []
        count = 0
        for block in (q + 2**26).split(63, 1):
            packed = [
                int.from_bytes(np.asarray(row, dtype="<u4").tobytes(), "little")
                for row in block.numpy()
            ]
            assert sum(packed) < self.pk.max_int
            encrypted = [self.pk.encrypt(x) for x in packed]
            total = sum(encrypted)
            result = self.sk.decrypt(total)
            assert result == sum(packed)
            restored = np.frombuffer(
                result.to_bytes(4 * block.size(1), "little"), dtype="<u4"
            ).astype(np.int64)
            assert np.array_equal(restored, block.sum(0).numpy())
            means.extend((restored - 10 * 2**26) / (10 * 2**22))
            count += 1
        return t.tensor(means, dtype=values.dtype), count


def splitfit(base, train, sd, avg):
    start = time.monotonic()
    server = copy.deepcopy(base.server)
    local = nn.ModuleList(copy.deepcopy(base.local) for _ in range(10))
    heads = nn.ModuleList(copy.deepcopy(base.head) for _ in range(10))
    groups = [*local, server, *heads]
    opt = t.optim.Adam([p for m in groups for p in m.parameters()], lr=0.02)
    data = list(zip(*(z.tensor_split(10) for z in train)))
    sizes = [len(x) for x, _, _ in data]
    events = []

    def perturb(x):
        return x + sd * r.fresh_normal(x.shape) if sd else x

    for step in range(1, 25):
        opt.zero_grad(set_to_none=True)
        pairs = [m(x, y) for m, (x, y, _) in zip(local, data)]
        z = [perturb(t.cat(cols)) for cols in zip(*pairs)]
        returned = perturb(server(*z)).split(sizes)
        loss = t.stack(
            [r.losses(h(w), y).mean() for h, w, (_, _, y) in zip(heads, returned, data)]
        ).mean()
        loss.backward()
        assert all(
            p.grad is not None and t.isfinite(p.grad).all()
            for m in groups
            for p in m.parameters()
        )
        opt.step()
        with t.no_grad():
            values = t.stack(
                [nn.utils.parameters_to_vector(h.parameters()) for h in heads]
            )
            ref = values.mean(0)
            result, nblocks = avg(values) if avg else (ref, 0)
            error = float((result - ref).abs().max())
            assert error <= 2**-23 + 1e-12
            for h in heads:
                nn.utils.vector_to_parameters(result.clone(), h.parameters())
            events.append(dict(step=step, blocks=nblocks, max_error=error))
        if step in (1, 12, 24):
            print("split", sd, step, round(time.monotonic() - start, 1), flush=True)

    def predict(data, training):
        x, y = data[:2]
        inds = t.arange(len(x))
        assignments = (
            inds.tensor_split(10) if training else [inds[j::10] for j in range(10)]
        )
        out = t.empty(len(x), heads[0].out_features)
        for m, h, idx in zip(local, heads, assignments):
            out[idx] = h(server(*m(x[idx], y[idx])))
        return out

    return predict, events


def score(args, seed, fold, arm, sets, model, events):
    fit, cal, test = sets
    with t.no_grad():
        threshold = tp = fp = fn = correct = ""
        if args.task == "movie":
            pred = model(cal, False).sigmoid()
            _, threshold = max(
                (r.st.scores(pred >= j / 100, cal[2])["micro"], j / 100)
                for j in range(10, 51, 5)
            )
        logits = model(test, False)
        train_loss = r.losses(model(fit, True), fit[2])
        test_loss = r.losses(logits, test[2])
        assert t.isfinite(train_loss).all() and t.isfinite(test_loss).all()
        rank2 = r.ranking(train_loss, test_loss)
        if args.task == "movie":
            s = r.st.scores(logits.sigmoid() >= threshold, test[2])
            tp, fp, fn, primary = [s[k] for k in ("tp", "fp", "fn", "micro")]
        else:
            correct = int((logits.argmax(1) == test[2]).sum())
            primary = 100 * correct / len(test_loss)
    return dict(
        task=args.task,
        fold=fold,
        seed=seed,
        arm=arm,
        fit=len(fit[2]),
        calibration=len(cal[2]),
        evaluation=len(test[2]),
        threshold=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        correct=correct,
        primary=primary,
        rank2=rank2,
        auc=50 * rank2 / len(train_loss) / len(test_loss),
        steps=len(events),
        blocks=sum(e["blocks"] for e in events),
        max_error=max(e["max_error"] for e in events),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["movie", "sound"])
    ap.add_argument("job", type=int, choices=range(1, 6))
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--matched", action="store_true")
    args = ap.parse_args()
    assert __debug__
    r.sanity()
    fold, seeds, sets = r.prepare(args)
    if args.matched:
        from matched import start, fit

        context = start()
    else:
        avg = Average()
    for seed in seeds:
        t.manual_seed(seed)
        base = Joint(23 if args.task == "movie" else 223)
        print("ready", seed, sum(p.numel() for p in base.parameters()), flush=True)
        for arm, sd in (
            [("matched", None)]
            if args.matched
            else [("split01", 0.1), ("split0", 0.0), ("split1", 1.0)]
        ):
            name = args.out / f"{args.task}-{fold}-{seed}-{arm}.csv"
            if name.exists():
                continue
            predictor, events = (
                fit(base, sets[0], context)
                if args.matched
                else splitfit(base, sets[0], sd, avg if sd == 0.1 else None)
            )
            row = score(args, seed, fold, arm, sets, predictor, events)
            for p, rows in [
                (name.with_name("events-" + name.name), events),
                (name, [row]),
            ]:
                with p.open("x") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)
            print("saved", name.name, flush=True)
    if args.matched:
        context[2].send(None)
        context[3].join(10)
        assert context[3].exitcode == 0


if __name__ == "__main__":
    main()
