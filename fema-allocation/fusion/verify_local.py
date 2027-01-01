"""Secondary check with sorted margins, repeated fresh contexts and local wall times."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from evaluate import HERE, check, load
from check_sum import verify


def main(args):
    y,a,v,joint=load(args.test,args.text,args.samples)
    result=json.loads((HERE/'counts.json').read_text())
    weight=json.loads((HERE.parent/'distributed/counts.json').read_text())['scores']['distributed']['audio_weight']
    gap=-np.diff(np.sort(v,axis=1)[:,-2:]).flatten()
    use=gap>=-.01
    check(int(use.sum())==result['gate_open'],'gate')
    private=v+weight*(a-v)
    logits={'confidence':np.where(use[:,None],private,v),'dominant':v+.1*(a-v),
            'joint':joint,'video':v,'private':private}
    right={name:x.argmax(1)==y for name,x in logits.items()}
    for name,hits in right.items():
        check(int(hits.sum())==result['scores'][name]['correct'],'score')
    for ref,arms in result['pairs'].items():
        for name,record in arms.items():
            delta=right[name].astype(int)-right[ref].astype(int)
            check((int((delta==1).sum()),int((delta==-1).sum()))==
                  (record['gains'],record['losses']),'paired counts')
    parts={'confidence':(np.where(use[:,None],weight*a,0),np.where(use[:,None],(1-weight)*v,v)),
           'dominant':(.1*a,.9*v)}
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['iteration','method','clear_seconds','encrypted_seconds','bytes','max_error','changes'])
    for repeat in range(5):
        times={}
        for name,(left,right) in parts.items():
            measurements=[]
            for _ in range(101):
                start=perf_counter()
                total=left+right
                measurements.append(perf_counter()-start)
            check(np.allclose(total,logits[name],atol=1e-12,rtol=0),'sum')
            times[name]=median(measurements)
        for name,metrics in verify(parts).items():
            writer.writerow([repeat+1,name,'%.9f'%times[name],'%.9f'%metrics['seconds'],
                             metrics['upload_bytes']+metrics['reply_bytes'],
                             '%.9g'%metrics['max_error'],metrics['changes']])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('test','text','samples'):
        p.add_argument(field,type=Path)
    main(p.parse_args())
