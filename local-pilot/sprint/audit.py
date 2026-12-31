"""Check immutable pilot evidence and export machine-readable, score-level data."""
import csv, hashlib, io, json, sys, statistics
from pathlib import Path
from verify import D,read,require,verify,generate,seeds,modes,fingerprint

def csv_text(rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()

def exports(rows):
    metrics=[]
    series=[]
    totals=[]
    for m in modes+['encrypted']:
        sample=[rows[m,s] for s in seeds]
        for row in sample:
            metrics.append(dict(condition=m,seed=row['seed'],micro_f1=row['micro'],macro_f1=row['macro'],seconds=row['seconds']))
            if m not in ('adaptive','uniform','encrypted'):continue
            for i in range(10):
                a=row.get('steps',row.get('encrypted_checks')) or []
                detail=a[i] if a else {}
                share=detail['text_share'] if m=='encrypted' else row['shares'][i]
                series.append(dict(condition=m,seed=row['seed'],round=i+1,text_precision_share=share,
                    poster_precision_share=1-share,encrypted_use=('model_update' if m=='encrypted' else 'shadow' if detail else 'none'),
                    upload_bytes=detail.get('upload',detail.get('client_bytes','')),
                    aggregate_bytes=detail.get('download',detail.get('aggregate_bytes','')),
                    encrypted_seconds=detail.get('seconds',''),max_sum_error=detail.get('error',detail.get('max_abs_error',''))))
        total=dict(condition=m,n=len(sample))
        for k in ('micro','macro','seconds'):
            values=[r[k] for r in sample]
            total[k+'_mean']=round(statistics.mean(values),12)
            total[k+'_sd']=round(statistics.stdev(values),12)
        totals.append(total)
    require(len(metrics)==40 and len(series)==150 and sum(r['encrypted_use']!='none' for r in series)==60,'Record counts changed')
    return {'fits.csv':csv_text(metrics),'rounds.csv':csv_text(series),'summary.csv':csv_text(totals),'RESULTS.md':generate(rows,False)}

def artifacts():
    paths=[D/x for x in ['run.py','encrypted.py','protocol.md','requirements.txt','run.sh','encrypted.sh','status.json','encrypted-status.json','RESULTS.md','fits.csv','rounds.csv','summary.csv']]
    paths.extend(D.parent/x for x in ['input-checks.json','dev-results.json','timings.json','benchmark.py','mmimdb.py','train_local.py'])
    for folder in ('runs','encrypted-runs'):paths.extend((D/folder).rglob('*.json'))
    return {p.relative_to(D.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def check(local=False,create=False):
    target=D/'evidence-sha256.json'
    if create:require(not target.exists(),'Existing evidence already frozen')
    else:require(read(target)==artifacts(),'Archived files differ from the recorded snapshot')
    rows=verify(local)
    for name,content in exports(rows).items():
        path=D/name
        if create:path.write_text(content)
        else:require(path.read_text()==content,'Recomputed metrics disagree with '+name)
    if create:target.write_text(json.dumps(artifacts(),indent=2,sort_keys=True)+'\n')
    return len(rows)
if __name__=='__main__':
    n=check('--local' in sys.argv,'--freeze' in sys.argv)
    print(f'PASS · {n} records, 150 allocation rows, 60 encrypted sums, summaries and checksums')
