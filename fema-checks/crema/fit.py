"""CREMA-D study. Reads a single checked feature cache. No other datasets."""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path as P

sys.path.insert(0, str(P(__file__).resolve().parents[1] / "rebuild"))
import run as r
from run import nn, np, sound, st, torch, ts

ARMS = (
    "central",
    "clipped",
    "clear10",
    "uniform10",
    "adaptive10",
    "audio_only",
    "video_only",
)
SEEDS = (94121, 94122, 94123)


def inputs(f, synthetic=False):
    if synthetic:
        gen = np.random.default_rng(19)
        groups = np.repeat(np.arange(5), 90)
        a, b = [gen.normal(size=(450, k)) for k in (192, 288)]
        y = np.tile(np.arange(6), 75)
    else:
        with np.load("features.npz", allow_pickle=False) as data:
            a, b, y, groups, idx, actors = (
                data[x] for x in ("audio", "video", "y", "fold", "idx", "actors")
            )
            nr = len(idx)
            assert nr >= 7442 * 0.95 and nr <= 7432 and (np.diff(idx) > 0).all()
            assert (
                len(set(actors)) >= 90 and a.shape == (nr, 192) and b.shape == (nr, 288)
            )
            assert len({(k, i) for k, i in zip(actors, groups)}) == len(set(actors))
            manifest = json.loads(P("manifest.json").read_text())
            assert all(
                (int(manifest[j]["key"][:4]), manifest[j]["fold"], manifest[j]["label"])
                == (actor, g, ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"][label])
                for j, actor, g, label in zip(idx, actors, groups, y, strict=True)
            )
    fit, cal, test = [
        torch.from_numpy(np.flatnonzero(m))
        for m in (
            (groups != f) & (groups != (f + 1) % 5),
            groups == (f + 1) % 5,
            groups == f,
        )
    ]
    assert len(torch.cat((fit, cal, test)).unique()) == len(groups)
    torch.manual_seed(91500 + f)
    x = [st.project(torch.from_numpy(t).double(), cal) for t in (a, b)] + [
        torch.from_numpy(y).long()
    ]
    assert all(torch.isfinite(t).all() for t in x)
    fit = fit[
        torch.randperm(len(fit), generator=torch.Generator().manual_seed(91000 + f))
    ]
    return [tuple(v[k] for v in x) for k in (fit, cal, test)]


def mask(data, arm):
    return (*sound.transform(*data[:2], arm), data[2])


def experiment(f, server, smoke):
    deadline = time.monotonic() + 1500
    r.sanity()
    train, cal, test = inputs(f, smoke)
    frozen = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        torch.manual_seed(seed)
        base = st.Fusion()
        base.head = nn.Linear(32, 6)
        r.check_derivatives(base, train)
        for arm in ARMS:
            code = "adaptive10" if arm.endswith("_only") else arm
            model, info, events = r.train(
                base, mask(train, arm), code, server, deadline
            )
            assert all(torch.isfinite(p).all() for p in model.parameters())
            frozen.append((arm, seed, model, info, events))
            print("frozen", f, seed, arm, flush=True)
    rows = []
    y = test[2]
    with torch.no_grad():
        for arm, seed, model, info, events in frozen:
            logits = model(*mask(test, arm)[:2])
            assert torch.isfinite(logits).all()
            pred = logits.argmax(1)
            cm = torch.bincount(6 * y + pred, minlength=36).reshape(6, 6)
            tp = cm.diag().double()
            rec = 100 * tp / cm.sum(1)
            macro = (200 * tp / (cm.sum(0) + cm.sum(1))).mean().item()
            acc = 100 * (y == pred).double().mean().item()
            rows.append(
                dict(
                    fold=f,
                    seed=seed,
                    arm=arm,
                    nfit=len(train[2]),
                    ncal=len(cal[2]),
                    ntest=len(y),
                    cm=cm.tolist(),
                    acc=acc,
                    macro=macro,
                    rec=rec.tolist(),
                    events=events,
                    **info,
                )
            )
    if smoke:
        print("PASS synthetic 7 conditions, 168 steps, 96 encrypted updates")
    else:
        target = P("out") / f"fold-{f}.json"
        assert not target.exists()
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, allow_nan=False))
        temp.rename(target)
        print("DONE", f, len(rows))


def main():
    f = int(sys.argv[1])
    smoke = len(sys.argv) == 3 and sys.argv[2] == "--fixture"
    assert 0 <= f < 5 and (
        smoke or (P("out").is_dir() and not (P("out") / f"fold-{f}.json").exists())
    )
    assert (torch.__version__.split("+")[0], np.__version__, ts.__version__) == (
        "2.16.0",
        "2.6.0",
        "0.3.18",
    )
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
        n_threads=1,
    )
    ctx.global_scale = 2**40
    key = ctx.secret_key()
    ctx.make_context_public()
    assert not ctx.is_private()
    blob = ctx.serialize(
        save_public_key=True,
        save_secret_key=False,
        save_galois_keys=False,
        save_relin_keys=False,
    )
    spawn = mp.get_context("spawn")
    parent, child = spawn.Pipe()
    server = spawn.Process(target=st.coordinator, args=(child, blob), daemon=True)
    server.start()
    child.close()
    try:
        assert st.receive(parent) == "ready"
        experiment(f, (ctx, key, parent), smoke)
        parent.send(None)
        server.join(6)
        assert server.exitcode == 0
    finally:
        if server.is_alive():
            server.terminate()
            server.join(4)
        parent.close()


if __name__ == "__main__":
    main()
