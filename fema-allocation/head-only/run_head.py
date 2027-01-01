"""A single private last-layer fit, or an independent synthetic self-test."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'fema-stress'))
from run_stress import matched, r, t, require

C, RHO, NUM, DIM, CLIENTS = .25, .12, 223, 768, 10
SIGMA = 2*C / math.sqrt(2*RHO)


def features(audio, video):
    require(audio.shape == video.shape and audio.shape[1] == DIM, 'feature shape')
    x = t.cat([t.nn.functional.normalize(z.double(), dim=1) for z in (audio, video)], dim=1)
    x = x / math.sqrt(2)
    require(t.isfinite(x).all() and x.norm(dim=1).max() <= 1+1e-12, 'row norm')
    return x


def train_inputs(cache):
    with r.np.load(cache, allow_pickle=False) as z:
        folds = z['folds']
        require(len(folds) == len(set(z['source'])) == 7049 and len(z['names']) == NUM, 'cache')
        idx = t.tensor(r.np.flatnonzero((folds != 0) & (folds != 1)))
        idx = idx[t.randperm(len(idx), generator=t.Generator().manual_seed(91000))].numpy()
        require(len(set(idx)) == 4229 and set(folds[idx]) == {2, 3, 4}, 'fitting slots')
        x = features(*(t.from_numpy(z[name][idx]) for name in ('audio','video')))
        labels = t.from_numpy(z['y'][idx]).long()
        require(labels.min() >= 0 and labels.max() < NUM, 'labels')
        return x, labels


def test_inputs(cache, external):
    with r.np.load(cache, allow_pickle=False) as z, r.np.load(external, allow_pickle=False) as h:
        require(len(h['source']) == len(set(h['source'])) == len(h['y']) == 548 and
                set(z['source']).isdisjoint(h['source']) and len(set(h['y'])) == 202, 'test')
        return features(*(t.from_numpy(h[name]) for name in ('audio','video'))), t.from_numpy(h['y']).long()


def updates(x, y):
    # Negative gradient of softmax cross-entropy at the all-zero head.
    e = t.nn.functional.one_hot(y, NUM).double() - 1/NUM
    norms = e.norm(dim=1)*x.norm(dim=1)
    scale = C / norms.clamp_min(C)
    require((scale*norms <= C+1e-12).all(), 'clipping')
    return t.stack([(a.T @ b).flatten() for a,b in
                    zip((e*scale[:,None]).tensor_split(CLIENTS), x.tensor_split(CLIENTS), strict=True)])


def aggregate(messages):
    ctx, sk, pipe, proc = matched.start()
    try:
        result, upload, reply = r.sound.aggregate(messages, (ctx, sk, pipe))
        require((result - messages.sum(0)).abs().max() < 1e-5 and min(upload,reply) > 0, 'addition')
        pipe.send(None)
        proc.join(15)
        require(proc.exitcode == 0, 'coordinator')
        return result.reshape(NUM, 2*DIM)
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        pipe.close()


def compact_basis():
    z = t.randn(2*DIM,32,generator=t.Generator().manual_seed(106001))
    q = t.linalg.qr(z, mode='reduced').Q
    require((q.T@q-t.eye(32)).abs().max() < 1e-12, 'projection')
    return q


def evaluate(w,x,y):
    q = compact_basis()
    variants = {'joint':(w,x), 'audio':(w[:,:DIM],x[:,:DIM]), 'video':(w[:,DIM:],x[:,DIM:]),
                'compact32':(w@q, x@q)}
    scores = {}
    for arm,(a,b) in variants.items():
        logits = b@a.T
        require(logits.shape==(len(y),NUM) and t.isfinite(logits).all(), 'scores')
        pred = logits.argmax(1)
        scores[arm] = dict(correct=int((pred==y).sum()), distinct=int(pred.unique().numel()))
    return scores


def self_test():
    t.manual_seed(105)
    x = features(t.randn(14,DIM),t.randn(14,DIM))
    y = t.arange(len(x))
    x[0] *= .01
    x[3] *= 0
    messages = updates(x,y)
    ref = []
    for i in range(len(y)):
        w = t.zeros(NUM, 2*DIM, requires_grad=True)
        loss = t.nn.functional.cross_entropy(x[i:i+1]@w.T, y[i:i+1])
        g = -t.autograd.grad(loss,w)[0]
        ref.append((g*C/g.norm().clamp_min(C)).flatten())
    exact = t.stack([block.sum(0) for block in t.stack(ref).tensor_split(CLIENTS)])
    require((messages-exact).abs().max() < 1e-12, 'autograd reference')
    xx, yy = x.clone(), y.clone()
    xx[2] *= -1
    yy[2] = 17
    diff = updates(xx,yy)-messages
    require((diff.norm(dim=1)>0).sum()==1 and diff.norm()<=2*C+1e-12, 'neighbor')
    require(abs(.5*(2*C/SIGMA)**2 - 24/(2*10**2))<1e-14, 'budget')
    w = aggregate((messages+SIGMA*r.fresh_normal(messages.shape))/len(y))
    require(len(evaluate(w,x,y))==4, 'outputs')
    print('PASS synthetic gradients, clipping, replacement, budget, encrypted sum and scoring')


def run(args):
    x,y = train_inputs(args.cache)
    test_inputs(args.cache,args.external)  # Validate the fixed test split before consuming the one draw.
    messages = updates(x,y)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'started').touch(exist_ok=False)
    messages.add_(r.fresh_normal(messages.shape),alpha=SIGMA)
    w = aggregate(messages/len(y))
    del messages,x,y
    scores = evaluate(w,*test_inputs(args.cache,args.external))
    result = dict(rotation=1, fit=4229, test=548, classes=NUM, clients=CLIENTS, steps=1, cap=C,
                  sigma=SIGMA, checked_sum=True, scores=scores)
    tmp = args.out/'counts.tmp'
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(args.out/'counts.json')
    print('Completed one full-batch update and four readouts.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    cmd = parser.add_subparsers(dest='action',required=True)
    cmd.add_parser('test')
    job = cmd.add_parser('fit')
    for field in ('cache','external','out'):
        job.add_argument(field,type=Path)
    args = parser.parse_args()
    require(__debug__ and (t.__version__.split('+')[0],r.np.__version__,r.ts.__version__)==
            ('2.16.0','2.6.0','0.3.18') and t.get_default_dtype()==t.float64, 'versions')
    t.set_num_threads(1)
    r.sanity()
    if args.action=='test':
        self_test()
    else:
        run(args)
