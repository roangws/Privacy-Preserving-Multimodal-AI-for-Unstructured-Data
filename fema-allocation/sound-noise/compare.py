"""Follow-up on the original sound rotations. Export only aggregate counts and diagnostics."""
import argparse, copy, json, math, sys, time
from pathlib import Path
from statistics import mean, median

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_grid import t, r, nn, projection, matched, require, scales, next_share

ARMS = ('encrypted_zero','clipped','central','pooled10','direct4','direct10')


def train(base, data, arm, server, deadline):
    if arm in ('clipped','central','pooled10'):
        model, info, events = r.train(base,data,arm,server,deadline)
        require(info['encrypted_steps']==0 and info['steps']==24,'control')
        require(len(events)==(24 if arm=='pooled10' else 0),'draw count')
        return model, {}
    model=copy.deepcopy(base)
    opt=t.optim.Adam(model.parameters(),lr=.02)
    n=len(data[2])
    share=.5
    errors, ratios, angles=[],[],[]
    for step in range(24):
        require(time.monotonic()<deadline,'timeout')
        parts=r.clipped_blocks(model,data,.25,10)
        sizes=[p.shape[1] for p in parts]
        require(sizes==[1568,1568,7359],'same architecture')
        clean=(t.cat(parts,1)/n).sum(0)
        if arm=='encrypted_zero':
            update,up,down=r.sound.aggregate(t.cat(parts,1)/n,server)
            err=(update-clean).abs().max().item()
            require(err<1e-5 and up>0 and down>0,'sum')
            errors.append(err)
        else:
            m={'direct4':4,'direct10':10}[arm]
            sd=scales(m,share)
            require(abs(sum(.125/s**2 for s in sd)-.5/m**2)<1e-12,'step cost')
            for layer,s in zip(parts,sd,strict=True):
                layer.add_(r.fresh_normal(layer.shape),alpha=s)
            update=(t.cat(parts,1)/n).sum(0)
            energy=[x.square().sum().item() for x in update.split(sizes)[:2]]
            share=next_share('adaptive',energy,[0.,0.],0)
            rms=math.sqrt(10*sum(d*s**2 for d,s in zip(sizes,sd,strict=True)))/n
            ratios.append(rms/clean.norm().item())
            angles.append(t.nn.functional.cosine_similarity(clean,update,dim=0).item())
        require(t.isfinite(update).all().item(),'update')
        opt.zero_grad(set_to_none=True)
        for p,g in zip(model.parameters(),update.split([p.numel() for p in model.parameters()]),strict=True):
            p.grad=g.view_as(p)
        opt.step()
    if errors:
        return model.eval(),dict(sums=len(errors),max_error=max(errors))
    return model.eval(),dict(median_noise_to_signal=median(ratios),mean_cosine=mean(angles))


@t.no_grad()
def count(model,data):
    logits=model(*data[:2])
    require(logits.shape==(len(data[2]),223) and t.isfinite(logits).all().item(),'predictions')
    return int((logits.argmax(1)==data[2]).sum())


def main(args):
    require(__debug__ and (t.__version__.split('+')[0],r.np.__version__,r.ts.__version__)==
            ('2.16.0','2.6.0','0.3.18'),'environment')
    args.task='sound'
    t.set_num_threads(1)
    r.sanity()
    _,_,sets=r.prepare(args)
    fit,cal,internal=sets
    external=projection(args.cache,args.external,args.job,cal)
    require(len(external[2])==548 and len(set(external[2].tolist()))==202,'test subset')
    require(int((external[2]==cal[2].bincount().argmax()).sum())==9,'constant')
    args.out.mkdir(exist_ok=True,parents=True)
    ctx,sk,pipe,proc=matched.start()
    try:
        for seed in args.seeds:
            require(106001<=seed<=106020,'seed')
            path=args.out/f'{args.job}-{seed}.json'
            if path.exists():continue
            t.manual_seed(seed)
            base=r.st.Fusion()
            base.head=nn.Linear(32,223)
            r.check_derivatives(base,fit)
            results={}
            for arm in ARMS:
                model,extra=train(base,fit,arm,(ctx,sk,pipe),time.monotonic()+180)
                results[arm]=dict(fit=count(model,fit),internal=count(model,internal),
                                  external=count(model,external),**extra)
            record=dict(fold=args.job,seed=seed,sizes=[len(x[2]) for x in (fit,cal,internal,external)],results=results)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(record,allow_nan=False)+'\n')
            tmp.replace(path)
            print('complete',path.stem,flush=True)
        pipe.send(None)
        proc.join(10)
        require(proc.exitcode==0,'aggregation worker')
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('external',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('job',type=int,choices=range(1,6))
    ap.add_argument('seeds',type=int,nargs='+')
    main(ap.parse_args())
