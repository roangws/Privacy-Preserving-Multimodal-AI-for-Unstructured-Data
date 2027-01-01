"""Post hoc allocation comparison. Set FEMA_REPO to the pinned public repository."""

import sys, os, copy, math, csv, time, argparse
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["FEMA_REPO"]) / "fema-checks/rebuild"))
import run as r
from run import torch, nn, ts, np, mp


def fit(base, train, arm, m, server):
    model = copy.deepcopy(base)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    n = len(train[2])
    share = 0.5
    radii = [r.C] * 3
    if arm == "split":
        joint = math.sqrt(3) * r.C
        radii = [joint * 0.5, joint * 0.5, joint * math.sqrt(0.5)]
    assert abs(sum(c * c for c in radii) - 3 * r.C**2) < 1e-12
    upload = reply = 0
    err = 0.0
    ledger = []
    for step in range(1, 25):
        if arm == "split":
            parts = [
                r.clipped_blocks(model, train, b, 10)[i] for i, b in enumerate(radii)
            ]
            scales = [2 * m * joint] * 3
        else:
            parts = r.clipped_blocks(model, train, r.C, 10)
            scales = [2 * r.C * m * math.sqrt(1.5 / w) for w in (share, 1 - share, 0.5)]
        rho = sum((2 * c / s) ** 2 / 2 for c, s in zip(radii, scales, strict=True))
        assert abs(rho - 0.5 / m**2) < 1e-12
        for part, s in zip(parts, scales, strict=True):
            part.add_(r.fresh_normal(part.shape), alpha=s)
        messages = torch.cat(parts, 1) / n
        dec, up, down = r.sound.aggregate(messages, server)
        upload += up
        reply += down
        delta = (dec - messages.sum(0)).abs().max().item()
        assert torch.isfinite(dec).all() and delta < 1e-5
        err = max(err, delta)
        ledger.append(
            dict(
                step=step,
                clip_a=radii[0],
                clip_b=radii[1],
                clip_head=radii[2],
                sd_a=scales[0],
                sd_b=scales[1],
                sd_head=scales[2],
                rho=rho,
                error=delta,
            )
        )
        if arm == "adaptive":
            a, b, _ = [v.norm().item() for v in dec.split([g.shape[1] for g in parts])]
            share = 0.5 + 0.15 * (a - b) / (a + b + 1e-12)
        opt.zero_grad(set_to_none=True)
        for p, g in zip(
            model.parameters(),
            dec.split([p.numel() for p in model.parameters()]),
            strict=True,
        ):
            p.grad = g.view_as(p)
        opt.step()
    return model.eval(), ledger, dict(upload=upload, reply=reply, max_error=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["movie", "sound"])
    ap.add_argument("job", type=int, choices=range(1, 6))
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path)
    args = ap.parse_args()
    assert __debug__ and args.out.is_dir()
    target = args.out / f"{args.task}-{args.job}.csv"
    assert not target.exists()
    r.sanity()
    fold, seeds, (train, cal, test) = r.prepare(args)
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
    proc = spawn.Process(target=r.st.coordinator, args=(child, blob), daemon=True)
    proc.start()
    child.close()
    pending = []
    events = []
    rows = []
    try:
        assert r.st.receive(parent) == "ready"
        for seed in seeds:
            torch.manual_seed(seed)
            base = r.st.Fusion()
            if args.task == "sound":
                base.head = nn.Linear(32, 223)
            r.check_derivatives(base, train)
            for arm, m in [
                ("uniform", 6),
                ("adaptive", 6),
                ("uniform", 8),
                ("adaptive", 8),
                ("split", 10),
            ]:
                cfg = dict(task=args.task, fold=fold, seed=seed, arm=arm, m=m)
                model, ledger, info = fit(base, train, arm, m, (ctx, key, parent))
                events.extend(dict(**cfg, **item) for item in ledger)
                th = ""
                if args.task == "movie":
                    with torch.no_grad():
                        score = model(*cal[:2]).sigmoid()
                        _, th = max(
                            (r.st.scores(score >= j / 100, cal[2])["micro"], j / 100)
                            for j in range(10, 51, 5)
                        )
                pending.append((model, cfg, th, info))
                print("frozen", cfg, flush=True)
        parent.send(None)
        proc.join(10)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(4)
        parent.close()
    with torch.no_grad():
        for model, cfg, th, info in pending:
            logits = model(*test[:2])
            y = test[2]
            assert torch.isfinite(logits).all()
            tp = fp = fn = correct = ""
            if args.task == "movie":
                s = r.st.scores(logits.sigmoid() >= th, y)
                tp, fp, fn, score = [s[k] for k in ("tp", "fp", "fn", "micro")]
            else:
                correct = int((logits.argmax(1) == y).sum())
                score = 100 * correct / len(y)
            rows.append(
                dict(
                    **cfg,
                    fit=len(train[2]),
                    calibration=len(cal[2]),
                    evaluation=len(y),
                    threshold=th,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    correct=correct,
                    primary=score,
                    **info,
                )
            )
    for path, data in [(args.out / ("events-" + target.name), events), (target, rows)]:
        with path.open("x") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
