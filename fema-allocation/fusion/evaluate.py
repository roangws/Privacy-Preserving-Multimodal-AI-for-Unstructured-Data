"""Score three fixed fusion rules on the already selected test sources. No fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import tenseal as ts

from check_sum import verify
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from holdout import vector

DIGEST = 'd4276518a13fa4041a25e27482794a9fe0754fe647b1ab5db2a5ec1d4ce42fc9'


def check(ok,message):
    if not ok:
        raise ValueError(message)


def load(test,text,samples):
    with np.load(test,allow_pickle=False) as z, np.load(text,allow_pickle=False) as t:
        y,keys,a,v = (z[name] for name in ('y','source','audio','video'))
        names,labels = t['names'],t['text']
    check(len(set(keys))==len(keys)==len(y)==548 and len(set(y))==202,'test coverage')
    check(len(set(names))==223 and labels.shape==(223,768) and y.min()>=0 and y.max()<223,'vocabulary')
    check(a.shape==v.shape==(548,768) and np.isfinite(labels).all(),'shape')
    check(np.allclose(np.linalg.norm(labels,axis=1),1,rtol=0,atol=1e-10),'text')
    data = samples.read_bytes()
    check(hashlib.sha256(data).hexdigest()==DIGEST,'pinned source')
    wanted = set(keys)
    clips = {}
    for r in json.loads(data)['samples']:
        if r['split']!='test' or r['youtube_id'] not in wanted:
            continue
        k = r['youtube_id']
        if k not in clips or r['start_sec'] < clips[k]['start_sec']:
            clips[k]=r
    check(set(clips)==wanted,'source alignment')
    joint = []
    for i,k in enumerate(keys):
        r = clips[k]
        check(names[y[i]]==r['ground_truth']['label'],'label alignment')
        for stored,field in ((a,'eg2_audio'),(v,'eg2_video')):
            check(np.array_equal(stored[i],vector(r,field)),'clip alignment')
        joint.append(vector(r,'eg2_av'))
    def cosine(x):
        x = np.array(x,dtype=np.float64)
        z = (x/np.linalg.norm(x,axis=1,keepdims=True)) @ labels.T
        check(z.shape==(548,223) and np.isfinite(z).all(),'scores')
        return z
    return y,cosine(a),cosine(v),cosine(joint)


def rules(a,v,weight):
    top = np.partition(v,-2,axis=1)[:,-2:]
    uncertain = top[:,1]-top[:,0] <= .01
    wa = weight*uncertain[:,None]
    return uncertain,{'confidence':(wa*a,(1-wa)*v),'dominant':(.10*a,.90*v)}


def evaluate(args):
    check((np.__version__,ts.__version__)==('2.6.0','0.3.18'),'environment')
    prior = json.loads((HERE.parent/'distributed/counts.json').read_text())['scores']
    weight = prior['distributed']['audio_weight']
    y,a,v,joint = load(args.test,args.text,args.samples)
    uncertain,parts = rules(a,v,weight)
    logits = dict(video=v, audio=a, equal=(a+v)/2, private=weight*a+(1-weight)*v, joint=joint)
    logits.update({k:x+z for k,(x,z) in parts.items()})
    pred = {k:z.argmax(axis=1) for k,z in logits.items()}
    scores = {}
    for k,p in pred.items():
        hits = p==y
        counts = dict(correct=int(hits.sum()),distinct=int(len(set(p))))
        if k in ('audio','video','equal','private'):
            ref = prior['distributed']['fusion'] if k=='private' else prior[k]
            check(counts==ref,'prior score '+k)
        scores[k] = dict(**counts,macro_recall_pct=float(100*np.mean(
            [hits[y==label].mean() for label in np.unique(y)])))
    check(np.array_equal(pred['confidence'][~uncertain],pred['video'][~uncertain]),'gate closed')
    check(np.array_equal(pred['confidence'][uncertain],pred['private'][uncertain]),'gate open')
    pairs = {}
    for base in ('video','private'):
        pairs[base]={}
        for k in ('confidence','dominant','joint'):
            ref,now = pred[base]==y,pred[k]==y
            pairs[base][k] = dict(gains=int((now & ~ref).sum()),losses=int((ref & ~now).sum()),
                                  changed=int((pred[base]!=pred[k]).sum()))
    result = dict(test=548,outputs=223,represented=202,gate_open=int(uncertain.sum()),
                  scores=scores,pairs=pairs)
    args.out.mkdir(parents=True,exist_ok=False)
    for file,record in [('counts.json',result),('encrypted.json',verify(parts))]:
        (args.out/file).write_text(json.dumps(record,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print('Verified all 548 test clips, 4 earlier scores, 3 new readouts and 2 encrypted additions per clip.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for field in ('test','text','samples','out'):
        p.add_argument(field,type=Path)
    evaluate(p.parse_args())
