"""Evaluation-only reproduction from public text vectors and the released private weight.

The video comparison and class-balanced summaries are post hoc. No new search or fit.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np


def check(x, why):
    if not x:
        raise ValueError(why)


def main(test, text):
    saved = json.loads(Path(__file__).with_name('counts.json').read_text())['scores']
    with np.load(text, allow_pickle=False) as t, np.load(test, allow_pickle=False) as z:
        y = z['y'].astype(int)
        check(len(y)==len(set(z['source']))==548 and len(set(y))==202, 'test coverage')
        def cosine(name):
            x = z[name].astype(np.float64)
            return (x/np.linalg.norm(x,axis=1,keepdims=True)) @ t['text'].T
        a,v = cosine('audio'), cosine('video')
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['readout','correct','distinct','macro_recall_pct','fusion_gains','fusion_losses',
                     'two_sided_exact_p'])
    def blend(s):
        w = s['audio_weight']
        return (w*a+(1-w)*v).argmax(axis=1)
    fit = saved['distributed']
    pred = blend(fit)
    ok = pred==y
    for name,p,record in [('fusion',pred,fit['fusion']),('equal',(a+v).argmax(axis=1),saved['equal']),
                          ('audio',a.argmax(axis=1),saved['audio']),('video',v.argmax(axis=1),saved['video'])]:
        right = p==y
        hits = int(right.sum())
        num = len(set(p))
        check(record==dict(correct=hits,distinct=num), 'score')
        gains,losses = int((ok & ~right).sum()), int((~ok & right).sum())
        if name=='equal':
            check((gains,losses)==(fit['gains'],fit['losses']), 'paired')
        n = gains+losses
        pval = min(1,2*sum(math.comb(n,i) for i in range(min(gains,losses)+1))/2**n)
        recall = np.mean([right[y==label].mean() for label in np.unique(y)])
        writer.writerow([name,hits,num,'%.6f'%(100*recall),gains,losses,'%.10g'%pval])
    for control in saved['simulated_independent']:
        p = blend(control)
        check(control['fusion']==dict(correct=int((p==y).sum()),distinct=len(set(p))), 'simulation')
        check(control['gains']==int(((p==y)&((a+v).argmax(axis=1)!=y)).sum()), 'gain')
        check(control['losses']==int(((p!=y)&((a+v).argmax(axis=1)==y)).sum()), 'loss')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('test',type=Path)
    p.add_argument('text',type=Path)
    main(**vars(p.parse_args()))
