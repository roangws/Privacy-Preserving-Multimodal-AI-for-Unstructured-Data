"""Rebuild the aggregate timing table without importing the training code."""
from pathlib import Path
import csv, sys, math, json, statistics
from statistics import median
D=Path(sys.argv[1]) if len(sys.argv)>1 else Path("measured")
layouts={"movie":(11000,23),"sound":(4229,223),"emotion":(4371,6)}
with (D/"pairs.csv").open() as f:
    rows=list(csv.DictReader(f))
assert __debug__ and len(rows)==21
summary=[]
for i,(task,(n,k)) in enumerate(layouts.items()):
    chosen=[row for row in rows if row["layout"]==task]
    assert [int(r["repeat"]) for r in chosen]==list(range(7))
    d=3136+33*k
    for rep,r in enumerate(chosen):
        assert int(r['seed'])==45321+i*100+rep and int(r['rows'])==n
        assert int(r['coordinates'])==d and int(r['blocks'])==math.ceil(d/4096)
        assert r['first']==('ckks' if rep%2 else 'clear')
        for key,val in r.items():
            if key not in ('first','layout'):
                assert math.isfinite(float(val)) and float(val)>=0
            if key.endswith('_s'): assert float(val)>0
            if key.endswith('_error'): assert float(val)<(1e-12 if key.startswith('clear') else 1e-5)
        assert int(r['clear_replay_upload'])==10*8*d*24
        assert int(r['clear_replay_reply'])==8*d*24
        for path in ('fit','ckks_replay'):
            assert all(int(r[path+'_'+tag])>0 for tag in ('upload','reply'))
    runs=chosen[1:]
    report=dict(layout=task,rows=n,coordinates=d,pairs=len(runs))
    for stage in ('fit','replay'):
        a=[float(r['clear_'+stage+'_s']) for r in runs]
        b=[float(r['ckks_'+stage+'_s']) for r in runs]
        ratios=[y/x for x,y in zip(a,b)]
        results=dict(clear_s=median(a),ckks_s=median(b),
                     added_s=median(y-x for x,y in zip(a,b)),
                     ratio=median(ratios),ratio_min=min(ratios),ratio_max=max(ratios))
        report.update({stage+'_'+k:v for k,v in results.items()})
    for prefix in ('clear_replay','ckks_replay','fit'):
        totals=[]
        for direction in ('upload','reply'):
            vals=[int(r[prefix+'_'+direction])/1e6 for r in runs]
            report[prefix+'_'+direction+'_mb']=median(vals)
            totals.append(vals)
        report[prefix+'_total_mb']=median(map(sum,zip(*totals)))
        report[prefix+'_error_max']=max(float(r[prefix+'_error']) for r in runs)
    report['payload_ratio']=report['ckks_replay_total_mb']/report['clear_replay_total_mb']
    summary.append(report)
w=csv.DictWriter(sys.stdout,fieldnames=list(summary[0]),lineterminator='\n')
w.writeheader()
for row in summary:
    w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in row.items()})
