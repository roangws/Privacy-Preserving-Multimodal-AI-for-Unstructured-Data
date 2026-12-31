"""Archive or verify one completed supervised repeat. No predictions or raw data."""
import json,sys,os,hashlib,statistics
from pathlib import Path
from audit import exports
from verify import D,read,require,fingerprint,validate,verify,seeds,modes
dest=D/'repeat'
def save(folder):
    require((folder/'PASS').exists(),'Incomplete supervised repeat')
    require(not dest.exists(),'Repeat already archived')
    dest.mkdir()
    spec=read(folder/'status.json')
    second=read(folder/'encrypted-status.json')
    require(second['state']==spec['state']=='complete','Worker exit status')
    record={'primary_status':spec,'encrypted_status':second,'primary':read(folder/spec['report']),
            'encrypted':[read(folder/second['folder']/f'{s}.json') for s in seeds]}
    (dest/'record.json').write_text(json.dumps(record,indent=2)+'\n')
    items=[]
    for line in (folder/'events.jsonl').read_text().splitlines():
        evt=json.loads(line)
        if evt.get('command'):evt['command'][0]=os.path.basename(evt['command'][0])
        items.append(json.dumps(evt))
    (dest/'events.jsonl').write_text('\n'.join(items)+'\n')

def run(create=False):
    first=verify(False)
    snap=read(dest/'record.json')
    events=[json.loads(l) for l in (dest/'events.jsonl').read_text().splitlines()]
    require(events[0]['event']=='new' and events[-1]['event']=='verified','Incomplete lifecycle')
    require(snap['primary']['version']==fingerprint() and snap['encrypted_status']['folder']=='encrypted-runs/'+fingerprint(True)[:12],'Different implementation')
    rows={}
    for r in snap['primary']['runs']+snap['encrypted']:
        m,seed=r.get('mode','encrypted'),r['seed']
        validate(r,m,seed)
        require((m,seed) not in rows,'Duplicate fit')
        rows[m,seed]=r
        if m in modes[:5]:
            require(all(first[m,seed][k]==r[k] for k in ['micro','macro']),'Control changed')
    require(rows.keys()==first.keys(),'Repeat incomplete')
    require(snap['primary']['accounting']==read(D/read(D/'status.json')['report'])['accounting'],'Different accounting')
    derived=exports(rows)
    derived['RESULTS.md']=derived['RESULTS.md'].replace('# MM-IMDb · Local development results','# MM-IMDb · Supervised repeat').replace('](protocol.md)','](../protocol.md)').replace('](verify.py)','](../verify.py)').replace('](status.json)','](record.json)').replace('](encrypted-status.json)','](events.jsonl)')
    derived['RESULTS.md']=derived['RESULTS.md'].split('Run `python3 verify.py`')[0]+'Run `python3 repeat.py` from the parent directory to check the repeat against its archive.\n'
    for name,body in derived.items():
        if create:(dest/name).write_text(body)
        else:require((dest/name).read_text()==body,'Unexpected derived result in '+name)
    hashes={n:hashlib.sha256((dest/n).read_bytes()).hexdigest() for n in [*derived,'record.json','events.jsonl']}
    if create:(dest/'checksums.json').write_text(json.dumps(hashes,indent=2)+'\n')
    else:require(read(dest/'checksums.json')==hashes,'Repeat file changed')
    print('PASS · second 40-fit run, five deterministic conditions matched for all seeds')
if __name__=='__main__':
    create=len(sys.argv)==3 and sys.argv[1]=='--archive'
    if create:save(Path(sys.argv[2]))
    run(create)
