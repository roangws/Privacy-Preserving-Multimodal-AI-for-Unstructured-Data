"""Audit full levels, recreate paired estimates and index earlier sound evaluations."""
import argparse
import csv
import gzip
import io
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEVELS = ('zero', '0.25', '1', '2', '4', '6', '8', '10')
SEEDS = range(106001, 106021)
FOLDS = range(1, 6)
KEYS = [(f, s) for f in FOLDS for s in SEEDS]
VIEWS = {'fit': 0, 'internal': 2, 'external': 3}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_gz(path):
    with gzip.open(path) as f:
        return list(map(json.loads, f))


def csv_text(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator='\n').writerows(rows)
    return buf.getvalue()


def audit(row, level, key, sizes):
    check(set(row) == {'seed','fold','level','results','sizes'}, 'record fields')
    check(row['level'] == level and (row['fold'], row['seed']) == key and
          all(type(row[x]) is int for x in ('fold','seed')), 'job id')
    check(row['sizes'] == sizes and all(type(n) is int for n in row['sizes']), 'splits')
    m = 0 if level == 'zero' else float(level)
    rules = ('equal','adaptive') if m else ('central','zero')
    names = {v+'_'+r for v in ('wide','plus') for r in rules}
    if not m:
        names.update(['constant','ridge'])
    check(set(row['results']) == names, 'arm coverage')
    for a, rec in row['results'].items():
        check(set(rec) == {'scores','events'} and set(rec['scores']) == set(VIEWS), 'fields')
        for view, i in VIEWS.items():
            score = rec['scores'][view]
            check(isinstance(score,list) and len(score)==2 and all(type(x) is int for x in score)
                  and 0 <= score[0] <= sizes[i] and 1 <= score[1] <= 223, 'counts')
        if a == 'constant':
            check(rec['scores']['external'] == [9,1], 'frequency reference')
        encrypted = a.endswith(('_equal','_adaptive','_zero'))
        check(isinstance(rec['events'],list) and len(rec['events']) == 24*encrypted, 'steps')
        share = .5
        for event in rec['events']:
            check(len(event)==7 and all(type(x) in (int,float) and math.isfinite(x) for x in event), 'event')
            w, x, y, z, ea, eb, err = event
            check(abs(w-share)<1e-12 and .35 <= w <= .65 and min(ea,eb)>=0 and 0<=err<1e-5, 'update')
            for sigma, weight in zip((x,y,z), (w,1-w,.5)):
                check(abs(sigma - .5*m*math.sqrt(1.5/weight)) < 1e-12, 'scale')
            if m:
                check(abs(sum(.125/v**2 for v in (x,y,z))-.5/m**2)<1e-10, 'cost')
            else:
                check(ea==eb==0, 'zero-noise redaction')
            if a.endswith('_adaptive'):
                u, v = math.sqrt(ea), math.sqrt(eb)
                share = .5+.15*(u-v)/(u+v+1e-12)


def earlier():
    history = {}
    def add(file, view, arm, value):
        check(0 <= float(value) <= 100, 'historical accuracy')
        history[file,view,arm] = float(value)
    for file, field in [('fema-checks/sound/summary.csv','top1'),
                        ('fema-checks/rebuild/summary.csv','primary'),
                        ('fema-checks/rebuild/start-fits.csv','primary'),
                        ('fema-comparison/fits.csv','primary'),
                        ('fema-comparison/repeat.csv','primary'),
                        ('fema-followup/extension/curve.csv','utility')]:
        values = defaultdict(list)
        with open(ROOT/file) as f:
            for row in csv.DictReader(f):
                if row.get('task','sound')=='sound':
                    arm = row['arm'] + ('_'+row['m'] if 'm' in row else '')
                    values[arm].append(float(row[field]))
        for a, scores in values.items():
            add(file, 'internal', a, mean(scores))
    for file, left, right in [('fema-stress/results/summary.csv','mean_left','mean_right'),
                              ('fema-secondary/results/contrasts.csv','left_mean','right_mean')]:
        with open(ROOT/file) as f:
            for row in csv.DictReader(f):
                if row['task']=='sound':
                    for side,field in [('left',left),('right',right)]:
                        if not row[side].endswith(('.bytes','.coords','_loss','.auc')):
                            add(file,'internal',row[side],row[field])
    file = 'fema-allocation/results/records.jsonl.gz'
    prior = [r for r in read_gz(ROOT/file) if r['task']=='sound']
    check(len(prior)==100, 'allocation reference')
    for a in prior[0]['results']:
        for view in ('internal','external'):
            if view in prior[0]['results'][a]:
                add(file,view,a,mean(r['results'][a][view]['value'] for r in prior))
    file = 'fema-allocation/sound-noise/results/accuracy.csv'
    with open(ROOT/file) as f:
        for row in csv.DictReader(f):
            add(file,row['view'],row['arm'],row['mean_accuracy_pct'])
    return csv_text([['archive','view','arm','accuracy_pct']] +
                    [[*k,'%.6f'%v] for k,v in sorted(history.items())])


def tables(levels, grid, old):
    scores = [['level','arm','view','accuracy_pct','average_distinct_predictions']]
    contrasts = [['level','view','left','right','gap_pp','low95_pp','high95_pp','wins','ties','losses']]
    budgets = [['level','rho_per_fit','epsilon_at_delta_1e-6','fits','rho_all_fits_fixed_roles_upper']]
    for level in levels:
        if level != 'zero':
            rho = 12/float(level)**2
            budgets.append([level,'%.10f'%rho,'%.10f'%(rho+2*math.sqrt(rho*math.log(1e6))),400,'%.10f'%(400*rho)])
        for view, i in VIEWS.items():
            def by_start(fn):
                return [mean(Fraction(100*fn((f,s)),old[f,s]['sizes'][i]) for f in FOLDS) for s in SEEDS]
            arms = {}
            for a in sorted(grid[level,1,106001]['results']):
                def score(k):
                    return grid[(level,*k)]['results'][a]['scores'][view]
                arms[a] = by_start(lambda k: score(k)[0])
                scores.append([level,a,view,'%.6f'%mean(arms[a]),'%.3f'%mean(score(k)[1] for k in KEYS)])
            pairs = []
            if level == 'zero':
                for a in ('central','encrypted_zero'):
                    arms['old_'+a] = by_start(lambda k: old[k]['results'][a][view])
                for v in ('wide','plus'):
                    pairs += [(v+'_central','old_central'),(v+'_zero','old_encrypted_zero'),
                              (v+'_zero',v+'_central'),(v+'_zero','ridge'),(v+'_central','ridge')]
            else:
                for a in ('ridge','constant','wide_zero','plus_zero'):
                    arms[a] = by_start(lambda k: grid[('zero',*k)]['results'][a]['scores'][view][0])
                for v in ('wide','plus'):
                    pairs.append((v+'_adaptive',v+'_equal'))
                    for rule in ('adaptive','equal'):
                        pairs += [(v+'_'+rule,b) for b in ('ridge','constant',v+'_zero')]
                if level=='10' and view!='fit':
                    for rule in ('adaptive','equal'):
                        arms['old_'+rule] = by_start(lambda k: old[k]['archived'][rule][view]['correct'])
                        pairs += [(v+'_'+rule,'old_'+rule) for v in ('wide','plus')]
            for a,b in pairs:
                dif = [x-y for x,y in zip(arms[a],arms[b])]
                center = float(mean(dif))
                half = 2.093024054408263*stdev(dif)/math.sqrt(20)
                contrasts.append([level,view,a,b,*['%.6f'%x for x in (center,center-half,center+half)],
                                  sum(x>0 for x in dif),dif.count(0),sum(x<0 for x in dif)])
    return {'accuracy.csv':csv_text(scores),'contrasts.csv':csv_text(contrasts),
            'accounting.csv':csv_text(budgets),'history.csv':earlier()}


def main(args):
    out = args.output
    old = {(r['fold'],r['seed']):r for r in read_gz(HERE.parent/'sound-noise/results/records.jsonl.gz')}
    for r in read_gz(HERE.parent/'results/records.jsonl.gz'):
        if r['task']=='sound':
            key = r['fold'], r['seed']
            check(old[key]['sizes'][:3]==r['sizes'], 'archive splits')
            old[key]['archived'] = {a:r['results']['10-clean-'+a] for a in ('equal','adaptive')}
    levels = LEVELS[:LEVELS.index(args.through)+1]
    grid = {}
    for lv in levels:
        if args.export_from:
            rows = [json.loads((args.export_from/f'{lv}-{f}-{s}.json').read_text()) for f,s in KEYS]
        else:
            rows = read_gz(out/f'{lv}.jsonl.gz')
        check(len(rows)==100, 'coverage')
        for row, k in zip(rows,KEYS):
            audit(row,lv,k,old[k]['sizes'])
            if lv=='zero':
                for a in ('ridge','constant'):
                    check(row['results'][a]==rows[(k[0]-1)*20]['results'][a], 'fixed reference')
            grid[(lv,*k)] = row
    reports = tables(levels,grid,old)
    if args.export_from:
        out.mkdir(exist_ok=False,parents=True)
        for lv in levels:
            data = ''.join(json.dumps(grid[(lv,*k)],allow_nan=False,sort_keys=True,
                                      separators=(',',':'))+'\n' for k in KEYS)
            (out/f'{lv}.jsonl.gz').write_bytes(gzip.compress(data.encode(),mtime=0))
        for name, body in reports.items():
            (out/name).write_text(body)
    for name, body in reports.items():
        check((out/name).read_text()==body, name)
    print('Verified',len(grid),'matched jobs and',4*len(grid),'trained conditions through',levels[-1])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path, nargs='?', default=HERE/'results')
    p.add_argument('--through', choices=LEVELS, default='10')
    p.add_argument('--export-from',type=Path)
    main(p.parse_args())
