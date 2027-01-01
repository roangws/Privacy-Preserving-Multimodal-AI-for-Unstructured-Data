"""Train fixed comparisons from the same FEMA runner. No model or example is exported."""
import argparse, copy, json, math, os, sys, time
from pathlib import Path
from design import RULES, CASES, key, scales, next_share, jobs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fema-stress"))
from run_stress import r, matched, t, nn, require, score, threshold


def projection(cache, external, job, reference):
    # Refit the identical calibration-only projections. Apply them to new rows.
    with r.np.load(cache, allow_pickle=False) as z, r.np.load(external, allow_pickle=False) as h:
        require(len(h["y"]) == 548 and len(set(h["source"])) == 548 and
                set(h["source"]).isdisjoint(z["source"]), "external sources")
        fold = job-1
        cal = t.tensor(r.np.flatnonzero(z["folds"] == (fold+1)%5))
        t.manual_seed(91500+fold)
        out = []
        for i, name in enumerate(("audio", "video")):
            x, y = t.from_numpy(z[name]).double(), t.from_numpy(h[name]).double()
            center = x[cal].mean(0)
            local = x[cal]-center
            _, _, v = t.pca_lowrank(local, q=56, center=False, niter=3)
            basis = v[:, :48]
            projected = local @ basis
            sd = projected.std(0).clamp_min(1e-6)
            require(t.allclose(projected/sd, reference[i], rtol=1e-9, atol=1e-10), "projection mismatch")
            out.append(((y-center) @ basis)/sd)
        return (*out, t.from_numpy(h["y"]).long())


def mask_rows(data, mask):
    if mask == "clean":
        return data
    result = list(data)
    i = int(mask[0]=="b")
    result[i] = data[i].clone()
    count = len(data[2])
    result[i][:(count+1)//2 if mask.endswith("50") else count].zero_()
    return tuple(result)


def fit(base, data, spec, server, deadline, coin_seed):
    m, mask, rule = spec
    n = len(data[2])
    model = copy.deepcopy(base)
    opt = t.optim.Adam(model.parameters(), lr=.02)
    coins = r.np.random.default_rng(coin_seed).integers(2, size=24)
    share = {"fixed60":.6,"fixed40":.4}.get(rule,.5)
    events = []
    error = sent = received = 0
    start = time.monotonic()
    for step in range(24):
        require(time.time() < deadline, "deadline")
        parts = r.clipped_blocks(model, data, .25, 10)
        sizes = [block.shape[1] for block in parts]
        require(sizes[:2] == [1568,1568] and .049999 <= share <= .950001, "width or share")
        noise = scales(m, share)
        cost = sum((.5/sigma)**2/2 for sigma in noise)
        require(abs(cost-.5/m**2)<1e-12, "step cost")
        for block, sigma in zip(parts, noise, strict=True):
            block.add_(r.fresh_normal(block.shape), alpha=sigma)
        messages = t.cat(parts,1)/n
        update, up, down = r.sound.aggregate(messages, server)
        dif = (update-messages.sum(0)).abs().max().item()
        require(dif < 1e-5 and up > 0 and down > 0 and t.isfinite(update).all().item(), "sum check")
        error, sent, received = max(error,dif), sent+up, received+down
        energies = [x.square().sum().item() for x in update.split(sizes)[:2]]
        floor = [10*d*(sigma/n)**2 for d,sigma in zip(sizes[:2],noise[:2],strict=True)]
        events.append([share,*noise,cost,*energies,dif])
        share = next_share(rule,energies,floor,coins[step])
        opt.zero_grad(set_to_none=True)
        for p, g in zip(model.parameters(), update.split([p.numel() for p in model.parameters()]), strict=True):
            p.grad = g.view_as(p)
        opt.step()
    require(abs(sum(e[4] for e in events)-12/m**2)<1e-10, "fit cost")
    return model.eval(), dict(events=events, max_error=error, upload=sent, reply=received,
                              seconds=time.monotonic()-start)


@t.no_grad()
def evaluate(pending, cal, test, held, movie):
    def metrics(data, pred):
        return dict(**score(pred, data[2]), distinct=len(pred.unique(dim=0)))
    def constant(data):
        if movie:
            freq = cal[2].mean(0)
            cut = threshold(freq.expand_as(cal[2]),cal[2])
            pred = (freq>=cut).expand_as(data[2])
        else:
            pred = cal[2].bincount().argmax().expand_as(data[2])
        return metrics(data,pred)
    constants = {"internal":constant(test)}
    if held is not None:
        constants["external"] = constant(held)
    rows = {}
    for spec, (model,cut,info) in pending.items():
        m,mask,rule = spec
        logits = model(*test[:2])
        require(t.isfinite(logits).all().item(), "finite score")
        pred = logits.sigmoid()>=cut if movie else logits.argmax(1)
        row = dict(**info, threshold=cut, internal=metrics(test,pred))
        if movie:
            common = pending[m,mask,"equal"][1]
            row["common"] = metrics(test,logits.sigmoid()>=common)
        if held is not None and m==10 and mask=="clean" and rule in RULES:
            z = model(*held[:2])
            require(t.isfinite(z).all().item(), "external logits")
            row["external"] = metrics(held,z.argmax(1))
        rows[key(*spec)] = row
    return rows, constants


def run(args):
    require(__debug__ and (t.__version__.split("+")[0],r.np.__version__,r.ts.__version__) ==
            ("2.16.0","2.6.0","0.3.18"), "environment")
    t.set_num_threads(1)
    r.sanity()
    movie = args.task=="movie"
    _,_,sets = r.prepare(args)
    train,cal,test = sets
    held = None if movie else projection(args.cache,args.external,args.job,cal)
    data = {mask: mask_rows(train,mask) for mask in dict.fromkeys(s[1] for s in CASES)}
    args.out.mkdir(exist_ok=True,parents=True)
    ctx, sk, pipe, proc = matched.start()
    try:
        for seed in args.seeds:
            require((args.task,args.job,seed) in jobs(),"planned unit")
            path = args.out/f"{args.task}-{args.job}-{seed}.json"
            if path.exists():
                continue
            t.manual_seed(seed)
            base = r.st.Fusion()
            if not movie:
                base.head = nn.Linear(32,223)
            r.check_derivatives(base,train)
            pending = {}
            for s in CASES:
                print("fit",path.stem,key(*s),flush=True)
                model,info = fit(base,data[s[1]],s,(ctx,sk,pipe),args.end,10*seed+args.job)
                with t.no_grad():
                    th = threshold(model(*cal[:2]).sigmoid(),cal[2]) if movie else None
                pending[s] = model,th,info
            rows, constants = evaluate(pending,cal,test,held,movie)
            row = dict(task=args.task,fold=args.job,seed=seed,sizes=[len(x[2]) for x in sets],
                       constant=constants,results=rows)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            temp.replace(path)
            print("done",path.stem,flush=True)
        pipe.send(None)
        proc.join(10)
        require(proc.exitcode==0,"worker")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("movie","sound"))
    parser.add_argument("job",type=int)
    parser.add_argument("out",type=Path)
    parser.add_argument("seeds",type=int,nargs="+")
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--external",type=Path)
    parser.add_argument("--end",type=int,default=int(time.time())+10800)
    run(parser.parse_args())
