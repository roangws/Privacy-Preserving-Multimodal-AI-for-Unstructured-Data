"""Recompute aggregate scores, prior comparisons and one-fit cost. No training."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
N = 548


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(row):
    fixed = dict(rotation=1, fit=4229, test=N, classes=223, clients=10, steps=1, cap=.25, checked_sum=True)
    check(set(row)==set(fixed) | {'sigma','scores'}, 'fields')
    for k,v in fixed.items():
        check(type(row[k]) is type(v) and row[k]==v,k)
    check(type(row['sigma']) is float and row['sigma']>0,'sigma')
    rho = .5*(2*row['cap']/row['sigma'])**2
    check(abs(rho-24/(2*10**2)) < 1e-12, 'privacy cost')
    check(set(row['scores']) == {'joint','audio','video','compact32'}, 'arms')
    for a in row['scores'].values():
        check(set(a)=={'correct','distinct'} and all(type(x) is int for x in a.values()), 'counts')
        check(0<=a['correct']<=N and 1<=a['distinct']<=223, 'range')
    return rho


def records(path):
    with gzip.open(HERE.parent/path) as f:
        rows = [x for x in map(json.loads, f) if x.get('task','sound')=='sound']
    check(len(rows)==100 and {(r['fold'],r['seed']) for r in rows}==
          {(f,s) for f in range(1,6) for s in range(106001,106021)},'archive grid')
    check(all(r['sizes'][:3]==[4229,1410,1410] for r in rows if r['fold']==1),'matched split')
    return rows


def comparisons(current):
    previous = records('results/records.jsonl.gz')
    diagnostic = records('sound-noise/results/records.jsonl.gz')
    ladder = records('sound-ladder/results/zero.jsonl.gz')
    stream = io.StringIO()
    writer = csv.writer(stream,lineterminator='\n')
    writer.writerow(['archive','method','rotation1_mean_correct','rotation1_pct',
                     'joint_minus_rotation1_pp','five_rotation_pct','rotation1_min_correct','rotation1_max_correct'])
    def add(source,arm,rows,read):
        fold = [read(r) for r in rows if r['fold']==1]
        allrows = [read(r) for r in rows]
        check(len(fold)==20 and all(type(v) is int and 0<=v<=N for v in allrows),'reference')
        values = (mean(fold),mean(fold)*100/N,(current-mean(fold))*100/N,mean(allrows)*100/N)
        writer.writerow([source,arm,*['%.6f'%x for x in values],min(fold),max(fold)])
    for rule in ('adaptive','equal','corrected'):
        add('allocation',rule,previous,lambda r:r['results']['10-clean-'+rule]['external']['correct'])
    add('allocation','constant',previous,lambda r:r['constant']['external']['correct'])
    for arm in sorted(diagnostic[0]['results']):
        add('sound-noise',arm,diagnostic,lambda r:r['results'][arm]['external'])
    for arm in sorted(ladder[0]['results']):
        add('sound-ladder',arm,ladder,lambda r:r['results'][arm]['scores']['external'][0])
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    args = parser.parse_args()
    row = json.loads((HERE/'counts.json').read_text())
    rho = verify(row)
    body = comparisons(row['scores']['joint']['correct'])
    path = HERE/'comparisons.csv'
    if args.export:
        with path.open('x') as f:
            f.write(body)
    check(path.read_text()==body,'comparison table')
    print('rho %.6f, epsilon %.9f at delta 1e-6' % (rho,rho+2*math.sqrt(rho*math.log(1e6))))
    for arm,x in row['scores'].items():
        print('%s %.6f%%, %d distinct classes' % (arm,100*x['correct']/N,x['distinct']))
    print('PASS archived contrasts and released count arithmetic')


if __name__=='__main__':
    main()
