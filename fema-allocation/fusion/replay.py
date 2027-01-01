"""Arithmetic checks on aggregate test results. No model, examples or training required."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'distributed'
ARMS = ('confidence','dominant','joint')
N = 548


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def exact(g,l):
    n = g+l
    return min(1.,2*sum(math.comb(n,i) for i in range(min(g,l)+1))/2**n)


def holm(probs):
    ordered = sorted(probs,key=probs.get)
    corrected = {}
    running = 0
    for j,k in enumerate(ordered):
        running = max(running,min(1.,probs[k]*(len(probs)-j)))
        corrected[k]=running
    return corrected


def table(rows):
    stream=io.StringIO()
    csv.writer(stream,lineterminator='\n').writerows(rows)
    return stream.getvalue()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def analyze(data,encrypted):
    check(set(data)=={'test','outputs','represented','gate_open','scores','pairs'},'fields')
    check((data['test'], data['outputs'], data['represented'])==(N,223,202),'sample')
    check(type(data['gate_open']) is int and 0<=data['gate_open']<=N,'gate')
    scores = data['scores']
    check(set(scores)==set(ARMS)|{'audio','video','private','equal'},'arms')
    for v in scores.values():
        check(set(v)=={'correct','distinct','macro_recall_pct'} and
              type(v['correct']) is type(v['distinct']) is int and 0<=v['correct']<=N
              and 1<=v['distinct']<=223 and 0<=v['macro_recall_pct']<=100,'counts')
    for line in read(PRIOR/'paired.csv'):
        name=line['readout']
        ref=scores['private' if name=='fusion' else name]
        check(ref['correct']==int(line['correct']) and ref['distinct']==int(line['distinct'])
              and abs(ref['macro_recall_pct']-float(line['macro_recall_pct']))<1e-6,'prior')
    check(set(encrypted)=={'confidence','dominant'},'encryption coverage')
    for rec in encrypted.values():
        check(set(rec)=={'changes','chunks','max_error','reply_bytes','upload_bytes','seconds'}
              and rec['chunks']==math.ceil(N*223/4096) and 0<=rec['changes']<=N
              and 0<=rec['max_error']<1e-5 and math.isfinite(rec['seconds'])
              and min(rec['seconds'],rec['upload_bytes'],rec['reply_bytes'])>0,'sum validation')
    tests=[['method','reference','correct','accuracy_pct','difference_pp','macro_recall_pct',
            'distinct','changed','gains','losses','p_exact','p_holm','positive_after_correction']]
    pairs=data['pairs']
    check(set(pairs)=={'video','private'},'reference')
    for ref in ('video','private'):
        check(set(pairs[ref])==set(ARMS),'coverage')
        pvals={}
        for k in ARMS:
            pair=pairs[ref][k]
            g,l,c=pair['gains'],pair['losses'],pair['changed']
            n=scores[ref]['correct']
            check(set(pair)=={'gains','losses','changed'} and all(type(x) is int for x in pair.values())
                  and 0<=g<=N-n and 0<=l<=n and n+g-l==scores[k]['correct']
                  and g+l<=c<=N-n+l,'pairs')
            if k=='confidence':
                limit=data['gate_open'] if ref=='video' else N-data['gate_open']
                check(c<=limit,'gate changes')
            pvals[k]=exact(g,l)
        adjusted=holm(pvals)
        for k in ARMS:
            score=scores[k]
            pair=pairs[ref][k]
            diff=score['correct']-scores[ref]['correct']
            tests.append([k,ref,score['correct'],'%.6f'%(100*score['correct']/N),
                          '%.6f'%(100*diff/N),'%.6f'%score['macro_recall_pct'],score['distinct'],
                          pair['changed'],pair['gains'],pair['losses'],'%.10g'%pvals[k],
                          '%.10g'%adjusted[k],int(adjusted[k]<.05 and diff>0)])
    history=[['series','readout','previous_accuracy_pct',*[k+'_minus_previous_pp' for k in ARMS]]]
    for row in read(PRIOR/'comparisons.csv'):
        value=float(row['accuracy_pct'])
        history.append([row['series'],row['readout'],row['accuracy_pct'],
                       *['%.6f'%(100*scores[k]['correct']/N-value) for k in ARMS]])
    check(len(history)==28,'history')
    prior=next(float(r['rho']) for r in read(PRIOR/'accounting.csv')
               if r['scope']=='two_recent_fits' and r['term']=='parallel_max')
    check(prior==.12,'conditional cost')
    return {'paired.csv':table(tests),'previous.csv':table(history)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    reports=analyze(*[json.loads((HERE/name).read_text()) for name in ('counts.json','encrypted.json')])
    for name,body in reports.items():
        if args.export:
            with (HERE/name).open('x') as stream:
                stream.write(body)
        check((HERE/name).read_text()==body,name)
    print('PASS baseline counts, six paired contrasts, two Holm families and encryption summaries.')
