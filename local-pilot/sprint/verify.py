"""Independent output checks. No tensor backend, network or model access required."""
import hashlib,json,math,statistics as st
from pathlib import Path
from datetime import datetime, timezone
from zipfile import ZipFile
import ast
D=Path(__file__).resolve().parent
seeds=list(range(41,46))
modes=['plot','poster','central','federated','clipped','uniform','adaptive']
def read(p):
    return json.loads(p.read_text())
def require(cond,msg):
    if not cond:raise ValueError(msg)
def fingerprint(extra=False):
    names=['run.py','protocol.md','requirements.txt','../input-checks.json']
    if extra:names=['encrypted.py','run.py','requirements.txt','protocol.md','../input-checks.json']
    return hashlib.sha256(b''.join((D/p).read_bytes() for p in names)).hexdigest()
def inputs():
    expected=read(D.parent/'input-checks.json')
    with ZipFile(D.parent/'.cache/mmimdb-train-dev.npz') as z:
        for k,spec in expected.items():
            with z.open(k+'.npy') as f:
                header=f.read(8)
                require(header[:6]==b'\x93NUMPY','Unknown array type')
                n=2 if header[6]==1 else 4
                length=int.from_bytes(f.read(n),'little')
                meta=ast.literal_eval(f.read(length).decode('latin1'))
                require(list(meta['shape'])==spec['shape'] and not meta['fortran_order'],'Shape or order changed')
                h=hashlib.sha256()
                while block:=f.read(1048576):h.update(block)
                require(h.hexdigest()==spec['sha256'],'Unexpected content for '+k)
def phase(status):
    if status['state'] in ('complete','failed'):return status['state']
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(status['heartbeat'])).total_seconds()
    return 'stale' if age>120 else 'active'
def validate(r,mode,seed):
    require(r['seed']==seed and r.get('mode','encrypted')==mode,'Wrong run identity')
    require(0<r['seconds']<86400 and all(0<=r[k]<=1 for k in ['micro','macro']),'Invalid time or F1')
    if mode=='encrypted':
        require([a['step'] for a in r['steps']]==list(range(1,11)),'Incomplete round list')
        require(all(0<=a['error']<1e-5 and a['upload']>0 and a['download']>0 and 0<a['seconds']<86400 for a in r['steps']),'Encrypted sum, timing or payload failed')
        shares=[a['text_share'] for a in r['steps']]
    else:
        shares=r['shares']
        he=r['encrypted_checks']
        require(len(he)==(10 if mode=='adaptive' and seed==41 else 0),'Missing or unexpected shadow check')
        require(all(0<=a['max_abs_error']<1e-5 for a in he),'Shadow aggregation mismatch')
    if mode in ('adaptive','encrypted'):
        require(len(shares)==10 and shares[0]==.5 and any(s!=.5 for s in shares) and all(.25<=s<=.75 for s in shares),'Allocation outside protocol')
    else:require(shares==([.5]*10 if mode=='uniform' else []),'Fixed allocation changed')

def verify(check_inputs=True):
    if check_inputs:inputs()
    primary=read(D/'status.json')
    extra=read(D/'encrypted-status.json')
    for state,n in [(primary,35),(extra,5)]:
        require(phase(state)=='complete' and state['done']==state['planned']==n,'Incomplete or stalled job')
    a=D/'runs'/fingerprint()[:12]
    b=D/'encrypted-runs'/fingerprint(True)[:12]
    require(D/primary['report']==a/'report.json' and D/extra['folder']==b,'Source code or settings changed')
    report=read(a/'report.json')
    require(report['version']==fingerprint() and len(report['runs'])==35,'Invalid primary manifest')
    acc=report['accounting']
    require(acc['rounds']==10 and acc['noise_multiplier']==12 and acc['delta']==1e-5 and acc['adjacency']=='replace one movie' and abs(acc['epsilon']-2.29608917737)<1e-8,'Accounting regression')
    rows={}
    for seed in seeds:
        for name in modes+['encrypted']:
            row=read(b/f'{seed}.json') if name=='encrypted' else read(a/f'{seed}-{name}.json')
            validate(row,name,seed)
            if name!='encrypted':require(report['runs'].count(row)==1,'Individual result differs from report')
            rows[name,seed]=row
        for metric in ['micro','macro']:
            require(rows['central',seed][metric]==rows['federated',seed][metric],'Full gradient equivalence failed')
    return rows
def generate(rows,write_report=True):
    def metrics(name,metric):
        return [100*rows[name,seed][metric] for seed in seeds]
    def fmt(numbers):return f'{st.mean(numbers):.3f} ± {st.stdev(numbers):.3f}'
    out=['# MM-IMDb · Local development results','',
      '**Engineering checks passed.** 35 comparison fits, 5 additional encrypted fits, 50 encrypted update rounds and 10 separate shadow checks. No official test labels were scored. The manuscript was not edited.','',
      'Each row uses five seeds on one development split. Values are means ± sample standard deviations on a 0–100 F1 scale. They are not percentages of baseline accuracy.','',
      '| Condition | Micro-F1 | Macro-F1 |','|---|---:|---:|']
    names=['Plot only','Poster only','Centralized fusion','Federated fusion','Clipping only','Equal noise allocation','Adaptive allocation','Adaptive with encrypted sums, fresh noise']
    for name,label in zip(modes+['encrypted'],names):
        out.append(f"| {label} | {fmt(metrics(name,'micro'))} | {fmt(metrics(name,'macro'))} |")
    deltas=[v-w for v,w in zip(metrics('adaptive','micro'),metrics('uniform','micro'))]
    blocks=[step for seed in seeds for step in rows['encrypted',seed]['steps']]
    out+=['','## Interpretation','',
      f"Adaptive minus fixed noise allocation averaged {st.mean(deltas):+.3f} micro-F1 points. The adaptive rule scored higher for {sum(d>0 for d in deltas)} of 5 seeds. Paired differences were "+', '.join(f'{d:+.3f}' for d in deltas)+'. This exploratory comparison alone cannot establish an adaptive advantage.',
      '', 'The identical centralized and federated scores are a control. This experiment uses synchronized full gradients with all clients at the same model. The earlier pilot used local mini-batch steps, so its scores answer a different question.',
      '',f"The encrypted extension used fresh noise. Its decrypted aggregates drove the model. The largest absolute error against a direct sum of the same numbers was {max(a['error'] for a in blocks):.3g}. Mean time for encryption, serialization, addition and decryption was {st.mean(a['seconds'] for a in blocks):.3f} s per round. Mean serialized client uploads totaled {st.mean(a['upload'] for a in blocks)/1e6:.2f} MB per round. No real network transfer was measured.",
      '', 'The theoretical accountant estimate is ε ≈ 2.296 at δ = 0.00001 for one ideal noisy trajectory under the stated replacement model. It covers neither the whole sweep nor any raw diagnostic output. This machine simulated all roles and held the key. No deployed privacy, end-to-end security, or patient-level guarantee has been established.',
      '', '## Scope and reruns','',
      'See the [protocol](protocol.md), [run manifest](status.json), [encrypted progress](encrypted-status.json) and [verifier](verify.py). The encrypted extension followed the original comparison with five additional fits. All clients supplied independent noise contributions. Only the summed encrypted vector was decrypted by the simulated key holder. The code also computed clear reference sums locally to test correctness. The encrypted and clear scores use different noise draws, so their difference does not measure numerical encryption error.',
      '', 'The source and configuration identify each run directory. Random noise is freshly generated and its seeds are not saved. Do not expect bit-identical new private fits. Read saved outcomes for exact prior scores. Keep the cached input arrays private and excluded from Git.','',
      'Run `python3 verify.py` from this directory for a local integrity check. It verifies cached input hashes, the 40 run records, source fingerprints, metric ranges, the accounting regression, aggregation tolerances and the control comparison. It does not independently reproduce each F1 from predictions or certify the method.']
    if not write_report:return '\n'.join(out)+'\n'
    temp=D/'RESULTS.partial'
    temp.write_text('\n'.join(out)+'\n')
    temp.replace(D/'RESULTS.md')
if __name__=='__main__':
    import sys
    generate(verify('--archive-only' not in sys.argv))
    print('PASS: 40 fits, 50 encrypted rounds and 10 shadow checks.')
