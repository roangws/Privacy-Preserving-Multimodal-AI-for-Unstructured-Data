"""Follow-up controls for prevalence, model response to inputs and clipping geometry."""

from compare import (
    Average,
    Joint,
    splitfit,
    score,
    t,
    nn,
    r,
    Path,
    argparse,
    csv,
    math,
    time,
)
from matched import start, fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["movie", "sound"])
    ap.add_argument("job", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    movie = args.task == "movie"
    assert __debug__ and 1 <= args.job <= (10 if movie else 5)
    r.sanity()
    fold, _, sets = r.prepare(args)
    fitset, cal, test = sets
    seeds = [92100 + args.job] if movie else [93101, 93102, 93103]
    context = start()
    avg = Average()
    for seed in seeds:
        t.manual_seed(seed)
        alt = Joint(23 if movie else 223)
        t.manual_seed(seed)
        compact = r.st.Fusion()
        if not movie:
            compact.head = nn.Linear(32, 223)
        for arm in ["split01", "matched", "joint", "adaptive10"]:
            name = args.out / f"{args.task}-{fold}-{seed}-{arm}.csv"
            if name.exists():
                continue
            if arm == "split01":
                predictor, events = splitfit(alt, fitset, 0.1, avg)
            elif arm == "adaptive10":
                m, info, log = r.train(
                    compact, fitset, arm, context[:3], time.monotonic() + 600
                )
                predictor = lambda data, training: m(*data[:2])
                events = [
                    dict(
                        step=i,
                        clients=c,
                        share=a,
                        sa=sa,
                        sb=sb,
                        sh=sh,
                        rho=rho,
                        blocks=math.ceil(sum(p.numel() for p in m.parameters()) / 4096),
                        max_error=info["max_error"],
                    )
                    for i, c, a, sa, sb, sh, rho in log
                ]
            else:
                predictor, events = fit(
                    alt if arm == "matched" else compact, fitset, context
                )
            row = score(args, seed, fold, arm, sets, predictor, events)
            with t.no_grad():
                logits = predictor(test, False)
                permuted = predictor(
                    (test[0].roll(1, 0), test[1].roll(1, 0), test[2]), False
                )
                if movie:
                    prev = cal[2].mean(0).expand_as(cal[2])
                    _, th = max(
                        (r.st.scores(prev >= j / 100, cal[2])["micro"], j / 100)
                        for j in range(10, 51, 5)
                    )
                    const = prev[:1].expand_as(test[2]) >= th
                    pred = logits.sigmoid() >= row["threshold"]
                    shifted = permuted.sigmoid() >= row["threshold"]

                    def utility(v):
                        return r.st.scores(v, test[2])["micro"]
                else:
                    th = ""
                    const = t.full_like(test[2], t.bincount(cal[2]).argmax().item())
                    pred = logits.argmax(1)
                    shifted = permuted.argmax(1)

                    def utility(v):
                        return 100 * int((v == test[2]).sum()) / len(v)

                assert abs(utility(pred) - row["primary"]) < 1e-8
                kinds, counts = t.unique(pred, dim=0, return_counts=True)
                row.update(
                    distinct=len(kinds),
                    mode=int(counts.max()),
                    constant=utility(const),
                    constant_threshold=th,
                    shifted=utility(shifted),
                    changed=int((shifted != pred).reshape(len(pred), -1).any(1).sum()),
                )
            for path, rows in [
                (name.with_name("events-" + name.name), events),
                (name, [row]),
            ]:
                with path.open("x") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)
            print("saved", name.name, flush=True)
    context[2].send(None)
    context[3].join(10)
    assert context[3].exitcode == 0


if __name__ == "__main__":
    main()
