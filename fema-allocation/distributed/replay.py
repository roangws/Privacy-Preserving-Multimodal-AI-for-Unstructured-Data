"""Validate public aggregates and conditional costs without reading features."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np
from noise import CAP, CLIENTS, LOCAL, PAIR, RHO, SCALE, covariance_check

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
N = 548


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(data):
    s = io.StringIO()
    csv.writer(s,lineterminator='\n').writerows(data)
    return s.getvalue()


def validate(result):
    design = dict(fit=2820, previous_fit=4229, source_overlap=0, test=N, clients=10, steps=1,
                  head_clip=.24, gate_clip=.07, independent_sd=LOCAL, pair_sd=PAIR, checked_sum=True)
    check(set(result)==set(design)|{'scores'},'fields')
    for key,expected in design.items():
        check(type(result[key])==type(expected) and result[key]==expected,key)
    check(abs(math.hypot(result['head_clip'],result['gate_clip'])-CAP)<1e-14,'radius')
    scores = result['scores']
    check(set(scores)=={'audio','video','equal','distributed','simulated_independent'},'scores')
    def metric(m):
        check(set(m)=={'correct','distinct'} and all(type(v) is int for v in m.values())
              and 0<=m['correct']<=N and 1<=m['distinct']<=223,'counts')
    for name in ('equal','audio','video'):
        metric(scores[name])
    ref = scores['equal']['correct']
    sims = scores['simulated_independent']
    check(len(sims)==20,'simulations')
    for out in [scores['distributed'],*sims]:
        check(set(out)=={'gains','losses','linear','fusion','audio_weight'}
              and 0<out['audio_weight']<1,'readout')
        for m in ('fusion','linear'):
            metric(out[m])
        g,l = out['gains'],out['losses']
        check(type(g) is type(l) is int and 0<=g<=N-ref and 0<=l<=ref
              and out['fusion']['correct']==ref+g-l,'discordant pairs')
    return scores


def summarize(scores):
    arms = {name:scores[name] for name in ('audio','video','equal')}
    dist = scores['distributed']
    arms.update({key:dist[key] for key in ('fusion','linear')})
    paired = rows(HERE/'paired.csv')
    check([row['readout'] for row in paired]==['fusion','equal','audio','video'],'paired rows')
    for row in paired:
        label = row['readout']
        g,l = int(row['fusion_gains']),int(row['fusion_losses'])
        count = arms[label]['correct']
        check(int(row['correct'])==count and int(row['distinct'])==arms[label]['distinct']
              and 0<=float(row['macro_recall_pct'])<=100 and 0<=g<=N-count and 0<=l<=count
              and count+g-l==arms['fusion']['correct'],'paired accuracy')
        if label=='equal':
            check((g,l)==(dist['gains'],dist['losses']),'paired table')
        n = g+l
        p = min(1.,2*sum(math.comb(n,k) for k in range(min(g,l)+1))/2**n)
        check(math.isclose(float(row['two_sided_exact_p']),p,rel_tol=1e-8),'McNemar')
    current = arms['fusion']['correct']*100/N
    out=[['series','readout','accuracy_pct','distributed_fusion_minus_row_pp']]
    def add(group,name,value):
        out.append([group,name,'%.6f'%value,'%.6f'%(current-value)])
    for name,a in arms.items():
        add('current',name,100*a['correct']/N)
    for name in ('fusion','linear'):
        add('independent_marginal_simulation',name,
            mean(100*s[name]['correct']/N for s in scores['simulated_independent']))
    prior=json.loads((BASE/'head-only/counts.json').read_text())
    check(prior['fit']==4229 and prior['test']==N,'prior counts')
    for name,item in prior['scores'].items():
        add('prior_head_only',name,100*item['correct']/N)
    for row in rows(BASE/'head-only/comparisons.csv'):
        add(row['archive']+'_five_rotations',row['method'],float(row['five_rotation_pct']))
    return table(out)


def account():
    cov = covariance_check()
    # Independently whiten all possible one-slot changes using a Cholesky factor.
    effects = np.linalg.solve(np.linalg.cholesky(cov),np.eye(CLIENTS)*2*CAP)
    check(np.allclose((effects**2).sum(0)/2,RHO,rtol=0,atol=1e-12),'whitened shifts')
    check(abs(cov.sum()/(10*SCALE**2)-.125)<1e-12,'aggregate variance')
    old=json.loads((BASE/'head-only/counts.json').read_text())
    past=.5*(2*old['cap']/old['sigma'])**2*old['steps']
    check(abs(past-RHO)<1e-12,'old budget')
    attempts=rows(HERE/'attempts.csv')
    check(len(attempts)==10 and {(r['multiplier'],int(r['rotation'])) for r in attempts}
          =={(m,j) for m in ('0.25','1') for j in range(1,6)},'attempts')
    out=[['scope','term','rotation','rho']]
    def add(scope,label,i,x):
        out.append([scope,label,i,'%.9f'%x])
    add('two_recent_fits','prior_head_only','indices_2_3_4',past)
    add('two_recent_fits','distributed','indices_0_1',RHO)
    add('two_recent_fits','parallel_max','disjoint_slots',max(past,RHO))
    base=rows(BASE.parent/'fema-secondary/composition.csv')
    additional=rows(BASE/'results/accounting.csv')
    check(len(additional)==4,'allocation series')
    for i in range(1,6):
        fixed = next(float(x['combined_nominal_rho']) for x in base
                     if x['task']=='sound' and int(x['rotation'])==i)
        allocation=sum(int(x['fits_per_job'])*20*12/float(x['multiplier'])**2 for x in additional)
        diagnostic=20*(12/4**2+2*12/10**2)
        ladder=0.
        for row in attempts:
            if int(row['rotation'])!=i:
                continue
            n=int(row['charged_fits'])
            check(n==int(row['completed_fits_logged'])+int(row['in_flight_upper']),'attempt cost')
            ladder+=n*12/float(row['multiplier'])**2
        vals=[fixed,allocation,diagnostic,ladder]
        for term,value in zip(('through_secondary','allocation','noise_diagnostic','ladder_upper'),vals):
            add('historical_fixed_role',term,i,value)
        add('historical_fixed_role','subtotal_upper',i,sum(vals))
    return table(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--export',action='store_true')
    args=p.parse_args()
    data=validate(json.loads((HERE/'counts.json').read_text()))
    for file,body in [('comparisons.csv',summarize(data)),('accounting.csv',account())]:
        path=HERE/file
        if args.export:
            with path.open('x') as f:
                f.write(body)
        check(path.read_text()==body,file)
    print('PASS readouts, paired tests, historical summaries and joint covariance')
    print('Two recent disjoint fits only. rho',RHO,'epsilon upper bound',RHO+2*math.sqrt(RHO*math.log(1e6)))


if __name__=='__main__':
    main()
