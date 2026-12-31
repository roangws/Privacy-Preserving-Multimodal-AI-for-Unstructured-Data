"""Hardware pilot. No DP, secure aggregation, end-to-end encoder training, or test scoring."""
from pathlib import Path
import json,time,platform,hashlib,copy
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

TRAIN=15552
CLIENTS=10
EPOCHS=10
BATCH=128
SEEDS=[41,42,43]

def score(pred,y):
    tp=(pred & y).sum(dim=0).double()
    denom=pred.sum(dim=0)+y.sum(dim=0)
    return {'micro_f1':(2*tp.sum()/denom.sum().clamp_min(1)).item(),
            'macro_f1':(2*tp/denom.clamp_min(1)).mean().item()}

def compare(data):
    torch.set_num_threads(min(6,torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    manifest={k:{'shape':list(v.shape),'sha256':hashlib.sha256(v).hexdigest()} for k,v in data.items()}
    x=torch.cat([normalize(torch.from_numpy(data[k]),dim=1)*10 for k in ['features','vgg_features']],dim=1)
    y=torch.from_numpy(data['genres']).float()
    assert x.shape==(18160,4396) and y.shape==(18160,23) and torch.isfinite(x).all()
    truth=y[TRAIN:].bool()
    assert truth.any(dim=0).all()
    report=dict(purpose='New, non-private MM-IMDb hardware and workflow pilot. Not a replication.',
        torch=torch.__version__,system=platform.platform(),cpu_threads=torch.get_num_threads(),
        data=manifest,split='official train and dev, untouched test',training_movies=TRAIN,
        development_movies=len(truth),model='two separately L2-normalized feature vectors scaled by 10, concatenated, linear 4396-to-23 classifier with bias',
        settings=dict(seeds=SEEDS,epochs=EPOCHS,batch=BATCH,lr=.5,positive_class_weight=4,threshold=.5,
            federated='ten random, disjoint, nearly equal clients per seed, all participate each round, one local epoch, sample-weighted FedAvg'),
        runs=[])
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.full((23,),4.0))
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial=nn.Linear(x.shape[1],23)
        clients=torch.tensor_split(torch.randperm(TRAIN),CLIENTS)
        assert torch.equal(torch.cat(clients).sort().values,torch.arange(TRAIN))
        for name,parts in [('centralized',[torch.arange(TRAIN)]),('federated',clients)]:
            model=copy.deepcopy(initial)
            local=copy.deepcopy(initial)
            rng=torch.Generator().manual_seed(seed+200)
            opt=torch.optim.SGD(local.parameters(),lr=.5,foreach=False)
            t0=time.perf_counter()
            for _ in range(EPOCHS):
                aggregate=[torch.zeros_like(p) for p in model.parameters()]
                for ids in parts:
                    local.load_state_dict(model.state_dict())
                    for batch in ids[torch.randperm(len(ids),generator=rng)].split(BATCH):
                        opt.zero_grad(set_to_none=True)
                        loss=lossfn(local(x.index_select(0,batch)),y.index_select(0,batch))
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        for ps,p in zip(aggregate,local.parameters()):
                            ps.add_(p,alpha=len(ids)/TRAIN)
                with torch.no_grad():
                    for p,ps in zip(model.parameters(),aggregate):
                        p.copy_(ps)
            duration=time.perf_counter()-t0
            with torch.no_grad():
                logits=model(x[TRAIN:])
                assert torch.isfinite(logits).all()
                results=score(logits>=0,truth)
            row=dict(method=name,seed=seed,training_seconds=round(duration,3),**results)
            report['runs'].append(row)
            print(row,flush=True)
    for name in ['centralized','federated']:
        vals=[v for v in report['runs'] if v['method']==name]
        report[name]={k:{'mean':float(np.mean([v[k] for v in vals])),'sample_sd':float(np.std([v[k] for v in vals],ddof=1))} for k in ['micro_f1','macro_f1','training_seconds']}
    Path(__file__).with_name('dev-results.json').write_text(json.dumps(report,indent=2)+'\n')
