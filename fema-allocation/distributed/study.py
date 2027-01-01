"""One clipped query, ten simulated clients, no calibration and no retraining."""
import argparse
import json
import math
from pathlib import Path
import sys

from noise import CAP, CLIENTS, LOCAL, PAIR, SCALE, covariance_check, generate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'head-only'))
import run_head as head
from run_head import t, r, require, DIM, NUM

GRAD = .24
GATE = .07
N = 2820


def inputs(cache, external, encoded):
    with r.np.load(cache,allow_pickle=False) as raw, r.np.load(encoded,allow_pickle=False) as text:
        require(r.np.array_equal(raw['names'],text['names']), 'vocabulary order')
        vectors = t.from_numpy(text['text']).double()
        require(vectors.shape==(223,768) and (vectors.norm(dim=1)-1).abs().max()<1e-10, 'vectors')
        folds = raw['folds']
        current = r.np.flatnonzero(r.np.isin(folds,[0,1]))
        prior = r.np.flatnonzero((folds!=0)&(folds!=1))
        source = raw['source']
        require(len(set(source))==7049 and len(current)==N and len(prior)==4229 and
                set(source[current]).isdisjoint(source[prior]), 'disjoint slots')
        idx = current[t.randperm(N,generator=t.Generator().manual_seed(91234)).numpy()]
        x = head.features(*(t.from_numpy(raw[name][idx]) for name in ('audio','video')))
        y = t.from_numpy(raw['y'][idx]).long()
        require(y.min()>=0 and y.max()<NUM, 'labels')
    return x,y,vectors,head.test_inputs(cache,external)


def logits(x,vectors):
    return tuple(math.sqrt(2)*(z @ vectors.T) for z in x.split(DIM,dim=1))


def clipped(x,y,vectors):
    a,v = logits(x,vectors)
    gate = ((a.argmax(1)==y).double()-(v.argmax(1)==y).double())*GATE
    e = t.nn.functional.one_hot(y,NUM).double() - 1/NUM
    norms = e.norm(dim=1)*x.norm(dim=1)
    scale = GRAD / norms.clamp_min(GRAD)
    require(((scale*norms).square()+gate.square()<=CAP**2+1e-14).all(),'joint clipping')
    rows = []
    chunks = [z.tensor_split(CLIENTS) for z in (e*scale[:,None],x,gate)]
    for d,s,g in zip(*chunks,strict=True):
        rows.append(t.cat([(d.T@s).flatten(),g.sum().reshape(1)]))
    return t.stack(rows)


def aggregate(values):
    ctx, sk, pipe, proc = head.matched.start()
    try:
        out, up, down = r.sound.aggregate(values, (ctx,sk,pipe))
        require(min(up,down)>0 and (out-values.sum(0)).abs().max()<1e-5, 'encrypted sum')
        pipe.send(None)
        proc.join(15)
        require(proc.exitcode==0, 'coordinator')
        return out
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


def evaluate(update, vectors, test, noise):
    x,y = test
    a,v = logits(x,vectors)
    def metric(z):
        require(z.shape==(len(y), NUM) and t.isfinite(z).all(), 'logits')
        p = z.argmax(1)
        return dict(correct=int((p==y).sum()), distinct=int(p.unique().numel()))
    equal = (a+v)/2
    def readout(z):
        w = float(t.sigmoid(10*z[-1]))
        fused = w*a+(1-w)*v
        matrix = z[:-1].reshape(NUM, 2*DIM)
        same = equal.argmax(1)==y
        correct = fused.argmax(1)==y
        return dict(audio_weight=w, fusion=metric(fused), linear=metric(x@matrix.T),
                    gains=int((correct & ~same).sum()),losses=int((same & ~correct).sum()))
    sd = math.sqrt(CLIENTS*(SCALE**2-LOCAL**2))/N
    return dict(audio=metric(a), video=metric(v), equal=metric(equal), distributed=readout(update),
                simulated_independent=[readout(update + sd*noise(update.shape)) for _ in range(20)])


def simulate():
    t.manual_seed(919)
    x = head.features(t.randn(30,DIM), t.randn(30,DIM))
    vectors = t.nn.functional.normalize(t.randn(NUM,DIM))
    y = t.arange(len(x))
    y[:2] = logits(x[:2],vectors)[0].argmax(1)
    u = clipped(x,y,vectors)
    reference = []
    a,v = logits(x,vectors)
    for j in range(len(x)):
        m = t.zeros(NUM,2*DIM,requires_grad=True)
        loss = t.nn.functional.cross_entropy(x[j:j+1]@m.T,y[j:j+1])
        g = -t.autograd.grad(loss,m)[0].flatten()
        vote = int(a[j].argmax()==y[j])-int(v[j].argmax()==y[j])
        reference.append(t.cat((g*(GRAD/g.norm().clamp_min(GRAD)),t.tensor([vote*GATE]))))
    ref = t.stack(reference)
    require(ref.norm(dim=1).max()<=CAP+1e-12 and (ref.reshape(10,3,-1).sum(1)-u).abs().max()<1e-12,
            'sample reference')
    changed = x.clone()
    changed[2] *= -1
    labels = y.clone()
    labels[2] = 51
    delta = clipped(changed,labels,vectors)-u
    require((delta.norm(dim=1)>0).sum()==1 and delta.norm()<=2*CAP+1e-12,'replacement')
    z = aggregate((u+generate(u.shape[1],r.fresh_normal))/N)
    require(len(evaluate(z,vectors,(x,y),r.fresh_normal)['simulated_independent'])==20,'controls')
    print('PASS synthetic gradient, gate, adjacency, encryption and readouts')


def run(args):
    x,y,vectors,test = inputs(args.cache,args.external,args.encoded)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'started').touch(exist_ok=False)
    u = clipped(x,y,vectors)
    perturbation = generate(u.shape[1],r.fresh_normal)
    z = aggregate((u+perturbation)/N)
    del x,y,u,perturbation
    summary = evaluate(z,vectors,test,r.fresh_normal)
    obj = dict(fit=N, previous_fit=4229, source_overlap=0, test=548, clients=CLIENTS, steps=1,
               head_clip=GRAD, gate_clip=GATE, independent_sd=LOCAL, pair_sd=PAIR,
               checked_sum=True, scores=summary)
    temp = args.out/'counts.tmp'
    temp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    temp.replace(args.out/'counts.json')
    print('Completed one private query.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    cmd = parser.add_subparsers(dest='action',required=True)
    cmd.add_parser('test')
    job = cmd.add_parser('fit')
    for field in ('cache','external','encoded','out'):
        job.add_argument(field,type=Path)
    args = parser.parse_args()
    require(__debug__ and (t.__version__.split('+')[0],r.np.__version__,r.ts.__version__)==
            ('2.16.0','2.6.0','0.3.18') and t.get_default_dtype()==t.float64,'environment')
    t.set_num_threads(1)
    r.sanity()
    covariance_check()
    if args.action=='test':
        simulate()
    else:
        run(args)
