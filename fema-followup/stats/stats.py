"""Rebuild conditional analyses from archived aggregate fits. Python >= 3.8."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean, stdev

out = Path(__file__).resolve().parent
records = Path(sys.argv[1]) if len(sys.argv) == 2 else out.parent / "records"
# Two-sided Student t, 0.975 quantile indexed by number of runs (df = n - 1).
critical = {3: 4.302652729749464, 5: 2.776445105197799}

def read(name):
    with (records / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def verify(test, msg):
    if not test:
        raise ValueError(msg)

def check(x, y):
    verify(abs(float(x) - float(y)) < 1e-7, (x, y))

def estimate(values):
    n = len(values)
    avg, sd = mean(values), stdev(values)
    margin = critical[n] * sd / math.sqrt(n)
    return dict(n_seeds=n, mean=avg, seed_sd=sd, lower95=avg-margin, upper95=avg+margin)

data, counts = {}, {}
for study, source, n in [('primary','privacy',180), ('start','start',100), ('primary','crema',105)]:
    rows = read(source + '-fits')
    verify(len(rows) == n, source)
    expected_arms = {
        'privacy':'central clipped pooled10 clear10 uniform10 fixed10 adaptive10 uniform4 adaptive4',
        'start':'initial central pooled10 uniform10 adaptive10',
        'crema':'central clipped clear10 uniform10 adaptive10 audio_only video_only'
    }[source].split()
    verify({r['arm'] for r in rows} == set(expected_arms), source)
    for r in rows:
        task = r.get('task','emotion')
        fold, seed = int(r['fold']), int(r['seed'])
        unit = (fold,seed)
        if task == 'emotion':
            verify(int(r['n']) == [1535,1454,1457,1461,1453][fold], r)
            metrics = {'utility': float(r['macro'])}
        else:
            fit, cal, ev = map(int,[r['fit'],r['calibration'],r['evaluation']])
            expected_counts = {'movie':[(11000,2000,2519)],
                               'sound':[(4229,1410,1410)]*3+[(4230,1409,1410),(4230,1410,1409)]}
            verify((fit,cal,ev) == expected_counts[task][fold-1],r)
            k = (study,task,fold)
            verify(counts.setdefault(k,(fit,cal,ev)) == (fit,cal,ev), k)
            if task == 'movie':
                tp, fp, fn = map(int,[r['tp'],r['fp'],r['fn']])
                score = 200*tp/(2*tp+fp+fn)
            else:
                score = 100*int(r['correct'])/ev
            auc = 50*int(r['rank2'])/(fit*ev)
            check(score,r['primary'])
            check(auc,r['auc'])
            metrics = {'utility':score,'auc':auc}
        for metric, value in metrics.items():
            arms = data.setdefault((study,task,metric),{})
            arm = arms.setdefault(r['arm'],{})
            verify(unit not in arm and 0 <= value <= 100, r)
            arm[unit] = value

def group(d, index):
    return {key:mean(v for k,v in d.items() if k[index]==key)
            for key in sorted({k[index] for k in d})}

summaries, units, tests, lookup = [], [], [], {}
for (study,task,metric), arms in data.items():
    ref = arms['central']
    seeds, folds = group(ref,1), group(ref,0)
    expected = dict(movie=range(92001,92006),sound=range(93001,93004),emotion=range(94121,94124))
    verify(set(seeds)==set(expected[task]),seeds)
    verify(list(folds)==dict(movie=[1],sound=[1,2,3,4,5],emotion=[0,1,2,3,4])[task],folds)
    for arm in arms.values():
        verify(set(arm)=={(f,s) for f in folds for s in seeds}, (study,task))
    contrasts = [(a,'') for a in arms]
    if study=='start':
        contrasts += [(a,'initial') for a in arms if a!='initial'] + [('adaptive10','uniform10')]
    else:
        contrasts += [('adaptive10',a) for a in arms if a!='adaptive10']
        if 'adaptive4' in arms:
            contrasts += [('adaptive4','central'),('adaptive4','uniform4')]
    if metric=='auc':
        contrasts += [(a,'chance') for a in arms]
    for left,right in contrasts:
        meta = dict(study=study,task=task,metric=metric,left=left,right=right)
        x = arms[left]
        y = arms[right] if right in arms else {k:50 if right=='chance' else 0 for k in x}
        d = {k:x[k]-y[k] for k in x}
        by_seed, by_fold = group(d,1),group(d,0)
        summary = dict(**meta, **estimate(list(by_seed.values())),
                       n_folds=len(folds),fold_sd=stdev(by_fold.values()) if len(folds)>1 else '',
                       retained_pct='',fold_retained_sd='')
        ratio = metric=='utility' and right=='central'
        if ratio:
            summary['retained_pct'] = 100*mean(x.values())/mean(y.values())
            if len(folds)>1:
                summary['fold_retained_sd'] = stdev(100*v/group(y,0)[f] for f,v in group(x,0).items())
        summaries.append(summary)
        lookup[study,task,metric,left,right] = (summary,list((by_seed if task=='movie' else by_fold).values()))
        for axis, index, vals in [('seed',1,by_seed),('fold',0,by_fold)]:
            gx,gy = group(x,index),group(y,index)
            for i,v in vals.items():
                units.append(dict(**meta,axis=axis,id=i,left_mean=gx[i],right_mean=gy[i] if right else '',
                                  estimate=v,retained_pct=100*gx[i]/gy[i] if ratio else ''))
        if (study,metric,left,right)==('primary','utility','adaptive10','uniform10'):
            pos = sum(v>0 for v in by_seed.values())
            neg = sum(v<0 for v in by_seed.values())
            n = pos+neg
            p = min(1., 2*sum(math.comb(n,j) for j in range(min(pos,neg)+1))/2**n)
            tests.append(dict(**meta,positive=pos,negative=neg,ties=len(seeds)-n,p_sign=p))
verify(len(tests)==3,tests)
last = 0
for i,t in enumerate(sorted(tests,key=lambda row:row['p_sign'])):
    last = min(1.,max(last,(len(tests)-i)*t['p_sign']))
    t['p_holm'] = last

ranks, crema = read('rank-pairs'), read('crema-summary')
verify(len({tuple(r[k] for k in ('study','task','metric','left','right')) for r in ranks})
       == len(ranks) == 38,'rank-pairs')
verify(len({r['arm'] for r in crema}) == len(crema) == 7,'crema-summary')
for r in ranks:
    s, values = lookup[tuple(r[k] for k in ('study','task','metric','left','right'))]
    check(s['mean'],r['difference'])
    check(stdev(values),r['sd'])
    for j,v in enumerate(values,1):
        check(v,r['unit'+str(j)])
for r in crema:
    a = r['arm']
    check(lookup['primary','emotion','utility',a,''][0]['mean'],r['macro'])
    if a!='adaptive10':
        s, values = lookup['primary','emotion','utility','adaptive10',a]
        check(s['mean'],r['adaptive_minus_arm'])
        check(s['fold_sd'],r['paired_sd'])
        for j,v in enumerate(values,1):
            check(v,r['diff'+str(j)])
write('estimates',summaries)
write('units',units)
write('sign-tests',tests)
write('membership-counts',[dict(study=study,task=task,fold=fold,members=m,excluded_calibration=c,
           nonmembers=n,member_to_nonmember=m/n) for (study,task,fold),(m,c,n) in sorted(counts.items())])
print('Verified 385 fit records, paired contrasts and emotion summary.')

def result(task,metric,right):
    return lookup['primary',task,metric,'adaptive10',right][0]

def ci(s):
    return '$[{:.2f}, {:.2f}]$'.format(s['lower95'],s['upper95'])

lines = []
for task, label in [('movie','Movies'),('sound','Sound'),('emotion','Emotion')]:
    retained = result(task,'utility','central')['retained_pct']
    score = result(task,'utility','uniform10')
    au = ci(result(task,'auc','uniform10')) if task!='emotion' else '---'
    ac = ci(result(task,'auc','central')) if task!='emotion' else '---'
    lines.append(' & '.join([label, f'{retained:.2f}', ci(score), au, ac])+r' \\')
insert = r"""\subsection*{Variation across training runs}\addcontentsline{toc}{subsection}{Variation across training runs}

We examined training variability post hoc on the fixed cohorts and splits. We paired conditions by initialization and averaged each paired difference over rotations before comparing initializations. This yielded five movie differences and three each for sound and emotion. The pointwise 95\% Student $t$ intervals in Table~\ref{tab:seedci} assume independent, approximately normal run differences. The small samples limit checks of this assumption. These intervals include variation from fresh noise draws and exclude uncertainty from sampling new records. Overlapping rotations and the many pairs in each AUC calculation do not increase the number of independent runs.

\begin{table}[!htbp]\centering\singlespacing
\caption{\textbf{Utility retained and conditional 95\% confidence intervals at $m=10$.} Retention is 100 times mean adaptive utility divided by mean centralized utility. Intervals give mean differences in points for adaptive minus uniform (A--U) and adaptive minus centralized (A--C) training. We did not assess membership for emotion.}\label{tab:seedci}
\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrr}
\hline
Task & Retained (\%) & Utility A--U & AUC A--U & AUC A--C \\
\hline
""" + '\n'.join(lines) + r"""
\hline
\end{tabular}\end{table}

At $m=10$, adaptive utility exceeded uniform utility in @WINS@ paired runs for movies, sound and emotion, respectively. Exact two-sided sign tests of equal win probabilities gave $p=@P@$ in that order (all $p=1$ after Holm adjustment across the three tasks). Even unanimous signs would give $p\geq 0.0625$ with five runs and $p\geq 0.25$ with three. These comparisons cannot establish equivalence.
"""
by_task = {t['task']:t for t in tests}
ordered = [by_task[k] for k in ['movie','sound','emotion']]
def series(strings):
    return ', '.join(strings[:-1])+' and '+strings[-1]
wins = series(['{} of {}'.format(t['positive'],t['positive']+t['negative']) for t in ordered])
verify(all(t['p_holm']==1 and t['ties']==0 for t in tests), tests)
insert = insert.replace('@WINS@',wins).replace('@P@',', '.join(f"{t['p_sign']:.3f}" for t in ordered))
(out / 'insert.tex').write_text(insert,encoding='utf8')
